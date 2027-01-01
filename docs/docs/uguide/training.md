# Training

:book: This page describes the `xainam.tasks`, `xainam.training`, `xainam.penalties` and
`xainam.metrics` packages.

## Training with fit

A model holds its [task](#tasks), which gives the loss. `fit` trains an additive model with Adam.
The training objective is the mean loss of the task plus the penalties. The validation loss does not
include the penalties. Metrics are passed by name, for example `metrics={"rmse": rmse}`, and
returned as `val_rmse`. Without `metrics`, `fit` computes those of the task, `task.metrics()`, and
`metrics={}` computes none.

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.data.synthetic import make_additive_data
>>> from xainam.metrics import rmse
>>> from xainam.models import NAM
>>> from xainam.penalties import OutputPenalty
>>> from xainam.training import fit
>>> from xainam.tasks import Regression
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(schema=Schema.numeric(5), task=Regression(), hidden_sizes=(8,))
>>> history = fit(
...     model,
...     data.features,
...     data.target,
...     val_features=data.features,
...     val_target=data.target,
...     penalties=[OutputPenalty(weight=0.001)],
...     metrics={"rmse": rmse},
...     max_epochs=3,
...     patience=2,
... )
>>> sorted(history[-1])
['train_loss', 'train_objective', 'val_loss', 'val_rmse']

```

`model.predict(features)` then predicts a dataset in batches, in evaluation mode and without
gradients, whatever the mode of the model, which is restored: a call of `model(features)` on a model
in training mode keeps its dropout. The predictions are those of the task, the mean of the target
in its own units, for example probabilities for a classification. `model.compute_outputs` gives the
outputs on the link scale, for example logits:

```pycon
>>> model.predict(data.features).shape
torch.Size([64, 1])
>>> model.compute_outputs(data.features).shape
torch.Size([64, 1])

```

The features are in their raw units. A model that is not `initialized` is
[initialized](models.md#fitting-a-model-to-the-data) on the training data first, with the
`generator` of `fit`. Its intercept then starts at the value that the task computes from the
targets, such as their mean, unless `bias` does not require a gradient. Calling `fit` again keeps the
scaling and the intercept.

It returns the values of each epoch, and `callback(epoch, values)` is called after each of them. With
validation data, the model ends with the weights of the best epoch, and `patience` stops the training
early. Each batch is moved to the device and floating dtype of the model, so call `model.to("cuda")`
to train on a GPU. `initialize`, `fit_ridge` and `sample_contributions` follow the same rule.
`fit` does not do distributed or mixed precision training, and does not write checkpoints: save
`model.state_dict()` with `torch.save`.

The arguments are checked before the model is initialized or trained: `fit` also raises for
validation features that do not have the number of features of the model, and a `TypeError` for a
model with no trainable parameter, such as a `PurifiedModel`. `train_gaminet` checks its arguments
before the first call of `fit`.

A training that diverges, for example with a learning rate that is too large, raises a
`RuntimeError` that names the epoch: the objective of each batch is checked before the optimizer
step, and the validation loss and the parameters after each epoch. The model then gets back the
weights that it had before the call.

### Bad data

Features are floating point: a model and the tools that read features raise a `TypeError` for
another dtype, such as integers. The tools that read data, such as `fit`, check the values once,
before they use them, and raise a `ValueError` for:

- a NaN feature that is not marked as missing (see below), or an infinite feature;
- a target that the task cannot use: NaN or infinite for every task, outside `[0, 1]` for
  `Binary`, not a class index for `Multiclass` and `EvidentialClassification`, not strictly positive
  for `InverseGamma`, and an event or case flag other than `0` and `1` for the survival tasks.

A model only checks the shape and the dtype of its input in `forward`, not the values, and
`task.loss` only checks shapes, so call `task.validate_target` in your own loop if you need these
checks.

### Missing values

Missing values are marked with `missing` and `val_missing`, `bool` masks of the shape of
`features` and `val_features`. `features` is NaN exactly where the mask is `True`, as in a
[`TabularData`](data.md#from-a-dataframe-to-tensors). The masks are split into the same batches as
the features, and the model must handle missing values.

`prune_terms` and `train_gaminet` take the same `missing` and `val_missing` masks. The
`fit(model, penalties)` function of `train_gaminet` gives the masks to the training itself.
The interaction screening, `interaction_strength`, takes `missing` too: the strength of a pair only
uses the rows where both of its features are observed, and is zero if there is none.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.training import fit
>>> from xainam.tasks import Regression
>>> features = torch.tensor([[0.1, float("nan")], [0.5, 0.2], [float("nan"), 0.3]])
>>> missing = torch.isnan(features)
>>> model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,), missing_values=True)
>>> history = fit(model, features, torch.ones(3, 1), missing=missing, max_epochs=1)

```

### Batches

The task chooses the rows of each batch with `split_batches`. By default it splits the rows,
shuffled at each epoch unless `shuffle=False`. `CoxTime` shuffles whole risk-set groups instead and
never splits one, so a `TimeNAM` is trained like any other model. A batch then holds as many groups
as fit in `batch_size` rows, and at least one.

```pycon
>>> import torch
>>> from xainam.data import sample_risk_sets
>>> from xainam.models import TimeNAM
>>> from xainam.tasks import CoxTime
>>> from xainam.training import fit
>>> features = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> times, events = torch.arange(1.0, 21.0) / 20, torch.ones(20)
>>> rows, target, _ = sample_risk_sets(features, times, events, num_controls=3)
>>> task = CoxTime(num_controls=3)
>>> [len(batch) for batch in task.split_batches(target, batch_size=30)]
[28, 28, 24]
>>> history = fit(
...     TimeNAM(schema=Schema.numeric(4), task=task, hidden_sizes=(8,)), rows, target, max_epochs=1
... )

```

## Distributional regression (NAMLSS)

A distributional task fits all the parameters of a distribution, not only its mean
([Thielmann et al., 2024](https://arxiv.org/pdf/2301.11862)). The model has one output per
parameter, so each feature has a shape function for each of them.

| Task           | Parameters                  | Targets           |
| -------------- | --------------------------- | ----------------- |
| `Gaussian`     | mean, variance              | any real value    |
| `InverseGamma` | shape `alpha`, scale `beta` | strictly positive |

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Gaussian
>>> model = NAM(schema=Schema.numeric(3), task=Gaussian()).eval()
>>> features = torch.zeros(5, 3)
>>> outputs = model(features).outputs
>>> model.task.loss(outputs, torch.zeros(5, 1)).shape
torch.Size([5])
>>> model.predict(features).shape  # the mean
torch.Size([5, 1])
>>> model.task.uncertainty(outputs)["aleatoric"].shape  # the standard deviation
torch.Size([5, 1])

```

The contributions are on the unconstrained scale: the task applies its transforms to the sum of the
terms.

To add a distribution, derive from `Task` and implement `loss` and `predict`.

## Training with your own loop

The models, tasks and penalties are regular `torch` modules, so they work in any loop. A
penalty takes the model and its contributions, and `proximal_step` is called after each optimizer
step.

```pycon
>>> import torch
>>> from xainam.data.synthetic import make_additive_data
>>> from xainam.models import NAM
>>> from xainam.penalties import OutputPenalty
>>> from xainam.tasks import Regression
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(schema=Schema.numeric(5), task=Regression(), hidden_sizes=(8,))
>>> penalty = OutputPenalty(weight=0.001)
>>> optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
>>> for _ in range(5):
...     optimizer.zero_grad()
...     output = model(data.features)
...     objective = model.task.loss(output.outputs, data.target).mean()
...     objective = objective + penalty(model, output.contributions)
...     objective.backward()
...     optimizer.step()
...     penalty.proximal_step(model, step_size=0.01)

```

## Tasks

A task says what a model predicts and how it is trained. It gives the number of outputs, the loss of
each row, the value at which the intercept starts, the predictions, the default metrics and, for
some of them, the uncertainty.

| Task                                    | Use                                                  |
| --------------------------------------- | ---------------------------------------------------- |
| `Regression(num_targets)`               | regression                                           |
| `Binary(num_labels)`                    | binary and multilabel classification                 |
| `Multiclass(num_classes)`               | multiclass classification (see below)                |
| `Gaussian`, `InverseGamma`              | distributional regression (see above)                |
| `EvidentialRegression`                  | [evidential](models.md#evidential-models) regression |
| `EvidentialClassification(num_classes)` | [evidential](models.md#evidential-models) classes    |
| `Cox`, `CoxTime`, `DiscreteTime`        | [survival analysis](models.md#survival-analysis)     |

A custom task derives from `Task` and implements `loss`, one value per row, and `predict`. It can
override `validate_target`, `initialize`, `activate`, `activate_intercept`, `metrics`, `residuals`,
`curvature`, `uncertainty` and `split_batches`.

`train_gaminet` screens the residuals of the model, `task.residuals`, so it supports all the tasks of
the table except the survival tasks, which have none.

### Multiclass classification

`Multiclass` fits classes of which a row has one. The model has one output per class, and the target
holds the indices of the classes, of shape `(num_rows, 1)`. `predict` gives the probabilities, and
`accuracy` the fraction of the rows with the right class.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Multiclass
>>> from xainam.training import fit
>>> features = torch.rand(30, 2, generator=torch.Generator().manual_seed(0))
>>> target = (3 * features[:, :1]).floor()
>>> model = NAM(schema=Schema.numeric(2), task=Multiclass(3), hidden_sizes=(8,))
>>> history = fit(model, features, target, val_features=features, val_target=target, max_epochs=2)
>>> sorted(history[-1])
['train_loss', 'train_objective', 'val_accuracy', 'val_loss']
>>> model.predict(features).shape
torch.Size([30, 3])

```

## Penalties

| Penalty                  | Effect                                                                    | Models                              |
| ------------------------ | ------------------------------------------------------------------------- | ----------------------------------- |
| `ConcurvityPenalty`      | correlation between the terms: removes concurvity (see below)             | all                                 |
| `MonotonicityPenalty`    | non-monotonic main effects of chosen features (see below)                 | with main effects, except `DNAMite` |
| `OutputPenalty`          | mean squared contribution: pushes the terms that do not help towards zero | all                                 |
| `WeightDecayPenalty`     | half the sum of the squared weights, divided by the terms (see below)     | all                                 |
| `GroupLassoPenalty`      | norm of the parameters of each term: switches whole terms off (see below) | with weights per term               |
| `GaussianPriorPenalty`   | Gaussian prior on the parameters of each term, with its own precision     | with weights per term               |
| `MarginalClarityPenalty` | non-orthogonality of each pair with the main effects of its features      | models with pairs                   |
| `GateSelectionPenalty`   | sum of the gates: switches terms off                                      | `GrandSlamin`                       |
| `GateEntropyPenalty`     | entropy of the gates: pushes each of them to 0 or 1                       | `GrandSlamin`                       |
| `SmoothnessPenalty`      | integral of the squared second derivative of the functions                | `SplineNAM`                         |
| `KLDivergencePenalty`    | divergence of the weights from their prior                                | `BayesNAM`                          |

A parameter is a _weight_ if its value zero switches a term off. The others are _structural_
parameters: the intercepts, the knots of the splines, the locations and scales of `ExU` layers,
variational layers and tensor products, the splits and attention of `NODEGAM`, the gates of
`GrandSlamin`, the `[cls]` token of `NATT` and the parameters of the batch and layer
normalizations. No penalty on the parameters acts on them: `WeightDecayPenalty` skips them, and
`weights` does not list them. A custom module declares its own with a
`structural_parameters` method (see `xainam.utils.parameters`).

A penalty reads the model through `weights()`, `roughness()`, `kl()` and `gates()`, which every
model has. A quantity that a model does not have gives a penalty of zero: `GroupLassoPenalty` and
`GaussianPriorPenalty` on `SPAM`, `HONAM`, `NATT` and `NODEGAM`, whose weights are shared between
terms, `SmoothnessPenalty` without splines and `KLDivergencePenalty` without variational layers. The
gate penalties raise a `TypeError` on a model without gates.

```pycon
>>> from xainam.models import NAM, SPAM
>>> from xainam.tasks import Regression
>>> len(NAM(schema=Schema.numeric(3), task=Regression()).weights()) > 0
True
>>> SPAM(schema=Schema.numeric(3), task=Regression()).weights()
[]

```

Each penalty has a `weight` argument. `GateSelectionPenalty` also has `alpha` (at least 1), the
relative strength of the selection of the pairs. `GroupLassoPenalty` also has `method`,
`"subgradient"` (the default) or `"proximal"`, and `GaussianPriorPenalty` has `precision`. A custom
penalty derives from `BasePenalty` and implements `compute_penalty`.

## GAMI-Net: staged training with pairs

`train_gaminet` follows the three stages of GAMI-Net: it trains and prunes the main effects, selects
pairs with FAST under a heredity constraint and trains them while the main effects are frozen, then
fine-tunes all the active terms. The marginal clarity penalty keeps each pair close to orthogonal to
the main effects of its features. You give the training loop as a `fit(model, penalties)` function,
for example with `fit`:

```python
from xainam.models import NAM
from xainam.tasks import Regression
from xainam.training import fit, train_gaminet


def fit_stage(model, penalties):
    fit(
        model,
        x_train,
        y_train,
        val_features=x_val,
        val_target=y_val,
        penalties=penalties,
        max_epochs=50,
    )


def build(pairs):
    return NAM(
        schema=Schema.numeric(10), task=Regression(), pairs=pairs, hidden_sizes=(40, 40, 40, 40, 40)
    )


model = train_gaminet(build, x_train, y_train, x_val, y_val, fit=fit_stage)
```

`build` is called with no pair for the first stage, then with the selected pairs. The second model
receives the main effects with `copy_terms`, so any model with pairs works, for example
`lambda pairs: NBM(Schema.numeric(10), Regression(), pairs=pairs)`.

The models stay on the device and in the dtype that `build` gives them, so call `.to("cuda")` in
`build` to train on a GPU. The features are converted to the dtype of the model. While the pairs are
trained, the main effects are frozen; `requires_grad` of each parameter is then restored, so a
parameter frozen by `build` stays frozen.

Pruning is also available alone as `prune_terms`. A pruned term stays in `model.terms` with a constant
contribution (see [Switching terms off](models.md#switching-terms-off)). It
ranks the terms on the training features and keeps the fewest candidates whose validation loss is
within `tolerance` of the best one.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.training import prune_terms
>>> from xainam.tasks import Regression
>>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
>>> with torch.no_grad():  # no term helps to predict the target
...     mean = model(x).contributions.mean(dim=0).sum(dim=0)
...     target = (model.intercept + mean).expand(20, 1)
>>> prune_terms(model, x, x, target)
()

```

## Sparse NAM: feature selection

`GroupLassoPenalty` penalizes the norm of the parameters of each term, so useless terms are switched
off. With a `NAM`, it is the Sparse Neural Additive Model. `method="proximal"` sets whole terms to
exactly zero; `fit` applies it after each optimizer step. In your own loop, call
`penalty.proximal_step(model, step_size)` after `optimizer.step()`. With Adam, the weight of the
proximal method usually has to be large (around 1); tune it on a validation set.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.penalties import GroupLassoPenalty
>>> from xainam.training import fit
>>> from xainam.tasks import Regression
>>> x = torch.rand(32, 10, generator=torch.Generator().manual_seed(0))
>>> history = fit(
...     NAM(schema=Schema.numeric(10), task=Regression()),
...     x,
...     x[:, :1],
...     penalties=[GroupLassoPenalty(weight=1.0, method="proximal")],
...     max_epochs=1,
... )

```

## Concurvity

Concurvity is the nonlinear version of multicollinearity: correlated shape functions can grow in
opposite directions and cancel each other. `ConcurvityPenalty` is the regularizer of
[Siems et al.](https://arxiv.org/pdf/2305.11475): the mean absolute correlation between the
contributions of two terms. Pass it in `penalties`, and tune its `weight`: a large one lowers the
accuracy. The `concurvity` metric measures the same quantity on some data.

```pycon
>>> import torch
>>> from xainam.metrics import concurvity
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> data = torch.rand(50, 3, generator=torch.Generator().manual_seed(0))
>>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,))
>>> bool(0 <= concurvity(model(data).contributions) <= 1)
True

```

## Monotonicity

Some applications require that a feature only increases (or only decreases) the prediction.
`MonotonicityPenalty` is the penalty of the [Monotonic NAM](https://arxiv.org/pdf/2209.10070): it
penalizes the derivative of the main effect of a feature when it has the wrong sign, on a grid over
`bounds`, in the units of the features scaled by the model (`[-1, 1]` by default, the range of the
training data). `directions` gives `1` (not
decreasing) or `-1` (not increasing) for each constrained feature.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.penalties import MonotonicityPenalty
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,))
>>> penalty = MonotonicityPenalty({0: 1, 2: -1}, weight=10.0)
>>> bool(penalty(model, model(torch.zeros(4, 3)).contributions) >= 0)
True

```

It is a soft constraint. Check the shape curves, and increase `weight` if a curve is still not
monotonic. Only the main effects are constrained, not the interactions.

## Metrics

A metric raises a `ValueError` for a NaN value.

```pycon
>>> import torch
>>> from xainam.metrics import auroc, rmse
>>> rmse(torch.tensor([1.0, 5.0]), torch.tensor([1.0, 1.0]))
tensor(2.8284)
>>> auroc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1]))
tensor(0.7500)

```

## Ensembles

The paper averages NAMs trained with different random seeds. `Ensemble` averages models that have
the same features, outputs and terms. The members are trained separately (`fit` raises a `TypeError`
for an ensemble), and the ensemble is itself
an `AdditiveModel`: it can be explained, pruned with `prune_terms`, and its terms penalized like
those of any model.

```pycon
>>> import torch
>>> from xainam.models import NAM, Ensemble
>>> from xainam.tasks import Regression
>>> ensemble = Ensemble([NAM(schema=Schema.numeric(3), task=Regression()) for _ in range(5)])
>>> ensemble(torch.zeros(4, 3)).outputs.shape
torch.Size([4, 1])
>>> ensemble.member_contributions(torch.zeros(4, 3)).shape
torch.Size([5, 4, 3, 1])

```

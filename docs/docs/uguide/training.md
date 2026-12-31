# Training

:book: This page describes the `xainam.training`, `xainam.losses`, `xainam.penalties` and
`xainam.metrics` packages.

## Training with fit

`fit` trains an additive model with Adam. The training objective is the loss plus the penalties. The
validation loss does not include the penalties. Metrics are passed by name, for example
`metrics={"rmse": rmse}`, and returned as `val_rmse`.

```pycon
>>> import torch
>>> from xainam.data.synthetic import make_additive_data
>>> from xainam.losses import MSELoss
>>> from xainam.metrics import rmse
>>> from xainam.models import NAM
>>> from xainam.penalties import OutputPenalty
>>> from xainam.training import fit
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=5, hidden_sizes=(8,))
>>> history = fit(
...     model,
...     data.features,
...     data.target,
...     loss=MSELoss(),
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
in training mode keeps its dropout. The predictions are on the link scale, for example logits, and
`loss.compute_mean` gives the means:

```pycon
>>> mean = MSELoss().compute_mean(model.predict(data.features))
>>> mean.shape
torch.Size([64, 1])

```

The features are in their raw units. A model that is not `initialized` is
[initialized](models.md#fitting-a-model-to-the-data) on the training features first, with the
`generator` of `fit`; calling `fit` again keeps the scaling.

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
- a target that the loss cannot use: NaN or infinite for every loss, outside `[0, 1]` for
  `BCEWithLogitsLoss` and `EvidentialClassificationLoss`, not probabilities that sum to one in each
  row for `CrossEntropyLoss`, not strictly positive for
  `InverseGammaNLLLoss`, and an event or case flag other than `0` and `1` for the survival losses.

A model only checks the shape and the dtype of its input in `forward`, not the values, and a loss does not call `validate_target` there, so
call them in your own loop if you need these checks.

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
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> from xainam.training import fit
>>> features = torch.tensor([[0.1, float("nan")], [0.5, 0.2], [float("nan"), 0.3]])
>>> missing = torch.isnan(features)
>>> model = NAM(num_features=2, hidden_sizes=(4,), missing_values=True)
>>> history = fit(
...     model, features, torch.ones(3, 1), missing=missing, loss=MSELoss(), max_epochs=1
... )

```

### Batches

The loss chooses the rows of each batch with `split_batches`. By default it splits the rows, shuffled
at each epoch unless `shuffle=False`. `CoxTimeLoss` shuffles whole risk-set groups instead and never
splits one, so a `TimeNAM` is trained like any other model. A batch then holds as many groups as fit
in `batch_size` rows, and at least one.

```pycon
>>> import torch
>>> from xainam.data import sample_risk_sets
>>> from xainam.losses import CoxTimeLoss
>>> from xainam.models import TimeNAM
>>> from xainam.training import fit
>>> features = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> times, events = torch.arange(1.0, 21.0) / 20, torch.ones(20)
>>> rows, target, _ = sample_risk_sets(features, times, events, num_controls=3)
>>> loss = CoxTimeLoss(num_controls=3)
>>> [len(batch) for batch in loss.split_batches(target, batch_size=30)]
[28, 28, 24]
>>> history = fit(TimeNAM(num_features=4, hidden_sizes=(8,)), rows, target, loss=loss, max_epochs=1)

```

## Distributional regression (NAMLSS)

A distributional loss fits all the parameters of a distribution, not only its mean
([Thielmann et al., 2024](https://arxiv.org/pdf/2301.11862)). The model has one output per
parameter, so each feature has a shape function for each of them.

| Loss                  | Parameters                  | Targets           |
| --------------------- | --------------------------- | ----------------- |
| `NormalNLLLoss`       | mean, variance              | any real value    |
| `InverseGammaNLLLoss` | shape `alpha`, scale `beta` | strictly positive |

```pycon
>>> import torch
>>> from xainam.losses import NormalNLLLoss
>>> from xainam.models import NAM
>>> loss = NormalNLLLoss()
>>> model = NAM(num_features=3, num_outputs=loss.num_parameters).eval()
>>> features = torch.zeros(5, 3)
>>> output = model(features)
>>> loss(output.prediction, torch.zeros(5, 1)).shape
torch.Size([])
>>> mean, variance = loss.compute_parameters(output.prediction)
>>> lower = loss.distribution(output.prediction).icdf(torch.tensor(0.025))
>>> mean.shape, variance.shape, lower.shape
(torch.Size([5, 1]), torch.Size([5, 1]), torch.Size([5, 1]))

```

The contributions are on the unconstrained scale: `compute_parameters` applies the transforms to
the sum of the terms. Metrics receive the raw outputs of the model, so a metric has to select the
mean, for example `lambda p, t: rmse(loss.compute_mean(p), t)`.

To add a distribution, derive from `BaseDistributionalLoss`, set `num_parameters` and implement
`compute_parameters`, `distribution` and `compute_mean`.

## Training with your own loop

The models, losses and penalties are regular `torch` modules, so they work in any loop. A
penalty takes the model and its contributions, and `proximal_step` is called after each optimizer
step.

```pycon
>>> import torch
>>> from xainam.data.synthetic import make_additive_data
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> from xainam.penalties import OutputPenalty
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=5, hidden_sizes=(8,))
>>> loss, penalty = MSELoss(), OutputPenalty(weight=0.001)
>>> optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
>>> for _ in range(5):
...     optimizer.zero_grad()
...     output = model(data.features)
...     objective = loss(output.prediction, data.target)
...     objective = objective + penalty(model, output.contributions)
...     objective.backward()
...     optimizer.step()
...     penalty.proximal_step(model, step_size=0.01)

```

## Losses

| Loss                                      | Use                                                         |
| ----------------------------------------- | ----------------------------------------------------------- |
| `MSELoss`                                 | regression                                                  |
| `BCEWithLogitsLoss`                       | binary classification, the predictions being logits         |
| `CrossEntropyLoss`                        | multiclass classification (see below)                       |
| `NormalNLLLoss`, `InverseGammaNLLLoss`    | distributional regression (see above)                       |
| `EvidentialRegressionLoss`                | evidential regression with [`EviNAM`](models.md#evinam)     |
| `EvidentialClassificationLoss`            | evidential classification with [`EviNAM`](models.md#evinam) |
| `CoxLoss`, `CoxTimeLoss`, `IPCWBrierLoss` | [survival analysis](models.md#survival-analysis)            |

For `MSELoss`, `BCEWithLogitsLoss` and `CrossEntropyLoss`, the predictions and the targets must
have the same shape;
the other losses document their shapes. A custom loss derives from `BaseLoss` and implements
`compute_loss`, `validate_shapes` if the shapes differ and `split_batches` if it compares rows with
each other. `num_outputs` is the number of outputs
that the model needs, or `None` for one output per target column. `fit` raises a `ValueError` for a
model with another number of outputs.
A loss that cannot use every finite target also overrides `validate_target`.

Every likelihood loss has `compute_mean(prediction)`, the mean of the target that the predictions
describe: the prediction for `MSELoss`, the probabilities for `BCEWithLogitsLoss`,
`CrossEntropyLoss` and `EvidentialClassificationLoss`, `gamma` for `EvidentialRegressionLoss` and the mean of the
distribution for the distributional losses. `train_gaminet` needs it, so it supports all the losses
of the table except the survival losses, which have no mean. Its `build` function chooses the model,
with the number of outputs of the loss, and an `EviNAM` for the evidential losses.

### Multiclass classification

`CrossEntropyLoss` fits classes of which a row has one. The model has one output per class, and the
target has the shape of the predictions: one-hot labels, or probabilities. `compute_mean` gives the
probabilities, and `accuracy` the fraction of the rows with the right class.

```pycon
>>> import torch
>>> from xainam.losses import CrossEntropyLoss
>>> from xainam.metrics import accuracy
>>> from xainam.models import NAM
>>> from xainam.training import fit
>>> features = torch.rand(30, 2, generator=torch.Generator().manual_seed(0))
>>> target = torch.nn.functional.one_hot((3 * features[:, 0]).long(), num_classes=3).float()
>>> model = NAM(num_features=2, num_outputs=3, hidden_sizes=(8,))
>>> history = fit(
...     model,
...     features,
...     target,
...     loss=CrossEntropyLoss(),
...     val_features=features,
...     val_target=target,
...     metrics={"accuracy": accuracy},
...     max_epochs=2,
... )
>>> sorted(history[-1])
['train_loss', 'train_objective', 'val_accuracy', 'val_loss']
>>> CrossEntropyLoss().compute_mean(model.predict(features)).shape
torch.Size([30, 3])

```

## Penalties

| Penalty                  | Effect                                                                    | Models                              |
| ------------------------ | ------------------------------------------------------------------------- | ----------------------------------- |
| `ConcurvityPenalty`      | correlation between the terms: removes concurvity (see below)             | all                                 |
| `MonotonicityPenalty`    | non-monotonic main effects of chosen features (see below)                 | with main effects, except `DNAMite` |
| `OutputPenalty`          | mean squared contribution: pushes the terms that do not help towards zero | all                                 |
| `WeightDecayPenalty`     | half the sum of the squared weights, divided by the terms (see below)     | all                                 |
| `GroupLassoPenalty`      | norm of the parameters of each term: switches whole terms off (see below) | with parameters per term            |
| `GaussianPriorPenalty`   | Gaussian prior on the parameters of each term, with its own precision     | with parameters per term            |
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
`term_parameters` does not list them. A custom module declares its own with a
`structural_parameters` method (see `xainam.utils.parameters`).

The models with parameters per term are those that implement `term_parameters`: all the models of
the library except `SPAM`, `HONAM`, `NATT` and `NODEGAM`.

A tool either works on a model or raises a `TypeError` that names the model and the missing
capability. The capabilities are the protocols of `xainam.utils.capabilities`:

```pycon
>>> from xainam.models import NAM, SPAM
>>> from xainam.utils.capabilities import HasTermParameters, has_capability
>>> has_capability(NAM(num_features=3), HasTermParameters)
True
>>> has_capability(SPAM(num_features=3), HasTermParameters)
False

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
from xainam.losses import MSELoss
from xainam.models import NAM
from xainam.training import fit, train_gaminet


def fit_stage(model, penalties):
    fit(
        model,
        x_train,
        y_train,
        loss=MSELoss(),
        val_features=x_val,
        val_target=y_val,
        penalties=penalties,
        max_epochs=50,
    )


def build(pairs):
    return NAM(num_features=10, pairs=pairs, hidden_sizes=(40, 40, 40, 40, 40))


model = train_gaminet(build, x_train, y_train, x_val, y_val, fit=fit_stage, loss=MSELoss())
```

`build` is called with no pair for the first stage, then with the selected pairs. The second model
receives the main effects with `copy_terms`, so any model with pairs works, for example
`lambda pairs: NBM(10, pairs=pairs)`.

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
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> from xainam.training import prune_terms
>>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=3, hidden_sizes=(4,))
>>> with torch.no_grad():  # no term helps to predict the target
...     mean = model(x).contributions.mean(dim=0).sum(dim=0)
...     target = (model.intercept + mean).expand(20, 1)
>>> prune_terms(model, x, x, target, loss=MSELoss())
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
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> from xainam.penalties import GroupLassoPenalty
>>> from xainam.training import fit
>>> x = torch.rand(32, 10, generator=torch.Generator().manual_seed(0))
>>> history = fit(
...     NAM(num_features=10),
...     x,
...     x[:, :1],
...     loss=MSELoss(),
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
>>> data = torch.rand(50, 3, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=3, hidden_sizes=(8,))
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
>>> model = NAM(num_features=3, hidden_sizes=(8,))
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
>>> ensemble = Ensemble([NAM(num_features=3) for _ in range(5)])
>>> ensemble(torch.zeros(4, 3)).prediction.shape
torch.Size([4, 1])
>>> ensemble.member_contributions(torch.zeros(4, 3)).shape
torch.Size([5, 4, 3, 1])

```

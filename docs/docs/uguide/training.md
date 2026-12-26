# Training

:book: This page describes the `xainam.training`, `xainam.losses`, `xainam.penalties` and
`xainam.metrics` packages.

## Training with fit

`fit` trains an additive model with Adam. It only needs `torch`.

```pycon
>>> import torch
>>> from xainam.data import make_additive_data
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
...     data.targets,
...     loss=MSELoss(),
...     val_features=data.features,
...     val_target=data.targets,
...     penalties=[OutputPenalty(weight=0.001)],
...     metrics={"rmse": rmse},
...     max_epochs=3,
...     patience=2,
... )
>>> sorted(history[-1])
['train_loss', 'train_objective', 'val_loss', 'val_rmse']

```

It returns the values of each epoch, and `callback(epoch, values)` is called after each of them. With
validation data, the model ends with the weights of the best epoch, and `patience` stops the training
early. Each batch is moved to the device of the model, so call `model.to("cuda")` to train on a GPU.
`fit` does not do distributed or mixed precision training, and does not write checkpoints: save
`model.state_dict()` with `torch.save`.

## Training with lightning

`AdditiveLightningModule` trains an additive model with Adam. It needs the `lightning` extra.

```pycon
>>> import lightning
>>> import torch
>>> from torch.utils.data import DataLoader, TensorDataset
>>> from xainam.data import make_additive_data
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> from xainam.penalties import OutputPenalty
>>> from xainam.training.lightning import AdditiveLightningModule
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=5, hidden_sizes=(8,))
>>> module = AdditiveLightningModule(
...     model, loss=MSELoss(), penalties=[OutputPenalty(weight=0.001)], learning_rate=0.02
... )
>>> loader = DataLoader(TensorDataset(data.features, data.targets), batch_size=32)
>>> trainer = lightning.Trainer(
...     fast_dev_run=True,
...     accelerator="cpu",
...     logger=False,
...     enable_progress_bar=False,
...     enable_model_summary=False,
... )
>>> trainer.fit(module, loader)

```

The training objective is the loss plus the penalties. The validation and test losses do not include
the penalties, so `val_loss` can be used for early stopping. Metrics are passed by name, for example
`metrics={"rmse": rmse}`, and logged as `val_rmse` and `test_rmse`. The other logged values are
`train_loss`, `train_objective`, `val_loss` and `test_loss`.

| Argument        | Meaning                                                   | Default  |
| --------------- | --------------------------------------------------------- | -------- |
| `model`         | the additive model                                        | required |
| `loss`          | the loss of the predictions                               | required |
| `penalties`     | penalties added to the training objective                 | `()`     |
| `metrics`       | functions `(prediction, target) -> scalar`, by name       | `None`   |
| `learning_rate` | learning rate of Adam                                     | `1e-3`   |
| `lr_decay`      | factor that multiplies the learning rate after each epoch | `1.0`    |

`trainer.predict` returns an `AdditiveOutput` for each batch.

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
>>> from xainam.data import make_additive_data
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
...     objective = loss(output.prediction, data.targets)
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
| `NormalNLLLoss`, `InverseGammaNLLLoss`    | distributional regression (see above)                       |
| `EvidentialRegressionLoss`                | evidential regression with [`EviNAM`](models.md#evinam)     |
| `EvidentialClassificationLoss`            | evidential classification with [`EviNAM`](models.md#evinam) |
| `CoxLoss`, `CoxTimeLoss`, `IPCWBrierLoss` | [survival analysis](models.md#survival-analysis)            |

For `MSELoss` and `BCEWithLogitsLoss`, the predictions and the targets must have the same shape;
the other losses document their shapes. A custom loss derives from `BaseLoss` and implements
`compute_loss`, and `validate_shapes` if the shapes differ. `num_outputs` is the number of outputs
that the model needs, or `None` for one output per target column.

`train_gaminet` needs a loss with a `compute_residuals` method, which returns what the predictions do
not explain, so it supports all the losses of the table except the survival losses, which have no
residuals. Its `build` function chooses the model, with the number of outputs of the loss, and an
`EviNAM` for the evidential losses.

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
variational layers and tensor products, the splits and attention of `NODEGAM` and the gates of
`GrandSlamin`. No penalty on the parameters acts on them: `WeightDecayPenalty` skips them, and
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
exactly zero; `fit` and `AdditiveLightningModule` apply it after each optimizer step. In your own loop, call
`penalty.proximal_step(model, step_size)` after `optimizer.step()`. With Adam, the weight of the
proximal method usually has to be large (around 1); tune it on a validation set.

```pycon
>>> from xainam.models import NAM
>>> from xainam.penalties import GroupLassoPenalty
>>> from xainam.training.lightning import AdditiveLightningModule
>>> from xainam.losses import MSELoss
>>> module = AdditiveLightningModule(
...     NAM(num_features=10),
...     loss=MSELoss(),
...     penalties=[GroupLassoPenalty(weight=1.0, method="proximal")],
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
`bounds` (`[-1, 1]` by default, the range of scaled features). `directions` gives `1` (not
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
the same features, outputs and terms. The members are trained separately, and the ensemble is itself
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

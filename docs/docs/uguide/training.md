# Training

:book: This page describes the `xainam.training`, `xainam.losses`, `xainam.penalties` and
`xainam.metrics` packages.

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
>>> from xainam.training import AdditiveLightningModule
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
>>> model.center(data.features)

```

The training objective is the loss plus the penalties. The validation and test losses do not include
the penalties, so `val_loss` can be used for early stopping. Metrics are passed by name, for example
`metrics={"rmse": rmse}`, and logged as `val_rmse` and `test_rmse`.

## Losses

| Loss                | Use                                                 |
| ------------------- | --------------------------------------------------- |
| `MSELoss`           | regression                                          |
| `BCEWithLogitsLoss` | binary classification, the predictions being logits |

The predictions and the targets must have the same shape.

## Penalties

| Penalty              | Effect                                                                       |
| -------------------- | ---------------------------------------------------------------------------- |
| `OutputPenalty`      | mean squared contribution: pushes the terms that do not help towards zero    |
| `WeightDecayPenalty` | half the sum of the squared parameters (bias excluded), divided by the terms |

## Metrics

```pycon
>>> import torch
>>> from xainam.metrics import auroc, rmse
>>> rmse(torch.tensor([1.0, 5.0]), torch.tensor([1.0, 1.0]))
tensor(2.8284)
>>> auroc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1]))
tensor(0.7500, dtype=torch.float64)

```

## Ensembles

The paper averages NAMs trained with different random seeds. `Ensemble` averages models that have
the same features, outputs and terms. The members are trained separately, and the average is itself
an additive model that can be explained.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.training import Ensemble
>>> ensemble = Ensemble([NAM(num_features=3) for _ in range(5)])
>>> ensemble(torch.zeros(4, 3)).prediction.shape
torch.Size([4, 1])
>>> ensemble.member_contributions(torch.zeros(4, 3)).shape
torch.Size([5, 4, 3, 1])

```

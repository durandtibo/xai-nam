# Models

:book: This page describes the `xainam.models` package.

## The output of a model

The models take a batch of features of shape `(batch_size, num_features)` and return an
`AdditiveOutput`:

- `prediction`, of shape `(batch_size, num_outputs)`: the bias plus the sum of the contributions.
  It is on the scale of the link function (a logit for a binary classification).
- `contributions`, of shape `(batch_size, num_terms, num_outputs)`: the value of each term.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> model = NAM(num_features=3, hidden_sizes=(16, 8)).eval()
>>> output = model(torch.ones(4, 3))
>>> torch.allclose(output.prediction, model.bias + output.contributions.sum(dim=1))
True

```

## NAM

`NAM` has one subnetwork per feature. The inputs are expected to be preprocessed, usually scaled to
`[-1, 1]` (see [Data](data.md)).

| Argument          | Meaning                                                | Default        |
| ----------------- | ------------------------------------------------------ | -------------- |
| `num_features`    | number of input features                               | required       |
| `num_outputs`     | number of outputs                                      | `1`            |
| `hidden_sizes`    | number of units of each hidden layer                   | `(64, 64, 32)` |
| `activation`      | type of the first hidden layer: `"relu"` or `"exu"`    | `"relu"`       |
| `dropout`         | dropout probability inside the subnetworks             | `0.0`          |
| `feature_dropout` | probability to drop a whole subnetwork during training | `0.0`          |

ExU layers let a subnetwork fit jagged functions:

```pycon
>>> from xainam.models import NAM
>>> model = NAM(num_features=8, hidden_sizes=(16, 8), activation="exu")
>>> model.num_terms
8

```

## MultitaskNAM

`MultitaskNAM` predicts several tasks. Each feature has `num_subnets` subnetworks shared by the
tasks, and the shape function of a feature for a task is a weighted sum of their outputs, with
weights specific to the task. `num_subnets` defaults to `num_tasks`.

```pycon
>>> import torch
>>> from xainam.models import MultitaskNAM
>>> model = MultitaskNAM(num_features=4, num_tasks=3, hidden_sizes=(8,))
>>> model(torch.zeros(5, 4)).prediction.shape
torch.Size([5, 3])

```

## Centering

A term and the bias are only defined up to a constant. `center` moves the mean of each term on the
data into the bias. The predictions do not change. The explanation tools require a centered model,
and a model has to be centered again after more training.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> model = NAM(num_features=3).eval()
>>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> before = model(data).prediction
>>> model.center(data)
>>> model.is_centered
True
>>> torch.allclose(model(data).prediction, before, atol=1e-6)
True

```

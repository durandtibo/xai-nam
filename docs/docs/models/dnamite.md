# DNAMite

**Paper:** DNAMite: Interpretable Calibrated Survival Analysis with Discretized Additive Models.
Van Ness, Block and Udell. ML4H 2024.
<https://arxiv.org/pdf/2411.05923>

**Class:** [`xainam.models.DNAMite`][xainam.models.DNAMite]

## Idea

DNAMite cuts the range of each feature into bins. Each bin has a learned vector (an _embedding_),
which is averaged with those of the neighbouring bins before a small network turns it into a
contribution. The model can fit jagged functions, and the averaging controls how smooth they are.

## Prediction

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)

k = bin of x_j
e = sum over d = -K..K of exp(-d^2 / (2 * gamma)) * E_j[k + d]
f_j(x_j) = g_j(e)
```

- `E_j[k]` is the embedding of the bin `k` of the feature `j`. Neighbours outside the bins of the
  feature are skipped.
- `K` is the number of neighbours on each side (`kernel_size`, 3 by default).
- `gamma` is the strength of the smoothing. With `0`, only the bin `k` is used.
- `g_j` is a multilayer perceptron specific to the feature.

A value marked as missing has its own bin, which is not averaged with the others.

## Training

`initialize` places the bins at quantiles of the training data, then the embeddings and networks
are trained by gradient descent.

For survival analysis, as in the paper, give the model one output per evaluation time and train it
with the `DiscreteTime` task. `predict` then gives the probability of an event before each time.

## Differences from the paper

The pairwise interactions, the two-stage training and the feature selection are not implemented.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import DNAMite
>>> from xainam.tasks import Regression
>>> model = DNAMite(schema=Schema.numeric(3), task=Regression(), num_bins=16, embedding_dim=8)
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> data[0, 0] = float("nan")
>>> missing = torch.isnan(data)
>>> model.initialize(data, missing=missing)
>>> model(data, missing=missing).contributions.shape
torch.Size([100, 3, 1])

```

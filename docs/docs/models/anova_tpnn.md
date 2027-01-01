# ANOVATPNN

**Paper:** Tensor Product Neural Networks for Functional ANOVA Model.
Park, Kong, Choi, Park and Kim. ICML 2025.
<https://arxiv.org/pdf/2502.15215>

**Class:** [`xainam.models.ANOVATPNN`][xainam.models.ANOVATPNN]

## Idea

With interactions, the split between a pair and its features is usually not unique: an effect can
move from one to the other without changing the prediction. The ANOVA Tensor Product Neural Network
builds functions that have a zero mean by construction, which makes the split unique.

## Prediction

```text
prediction = bias + f_1(x_1) + ... + f_n(x_n) + sum over the pairs (i, j) of f_ij(x_i, x_j)
```

All the pairs are used by default. The functions are made of basis functions of one variable:

```text
phi(x) = 1 - sigmoid((x - b) / s) / eta        eta = mean of sigmoid((r - b) / s)
                                                     over reference values r

f_j(x_j)       = sum over k of a_jk  * phi_jk(x_j)
f_ij(x_i, x_j) = sum over k of a_ijk * phi_ijk1(x_i) * phi_ijk2(x_j)
```

`b`, `s > 0` and the coefficients `a` are learned, with `num_bases` basis functions per term.
Because `eta` is a mean, `phi` averages to zero on the reference values. So a main effect has a zero
mean, and a pair has a zero mean along each of its two features.

## Training

`initialize` sets the reference values to quantiles of the training data; call it before training.
The paper recommends mapping each feature to its quantiles first, so that outliers do not give large
basis functions.

## Differences from the paper

Interactions of three features or more, the shared-basis variant and the monotonicity constraint are
not implemented.

## Example

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.models import ANOVATPNN
>>> from xainam.tasks import Regression
>>> model = ANOVATPNN(
...     schema=Schema.numeric(3), task=Regression(), num_bases=10, num_reference=200
... ).eval()
>>> data = torch.rand(200, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> bool((model(data).contributions[:, :3].mean(dim=0).abs() < 1e-5).all())
True

```

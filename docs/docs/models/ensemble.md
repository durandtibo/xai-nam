# Ensemble

**Paper:** Neural Additive Models: Interpretable Machine Learning with Neural Nets.
Agarwal, Melnick, Frosst, Zhang, Lengerich, Caruana and Hinton. NeurIPS 2021.
<https://arxiv.org/pdf/2004.13912>

**Class:** [`xainam.models.Ensemble`][xainam.models.Ensemble]

## Idea

Two neural networks trained with different random seeds can learn different shapes. The paper
averages several NAMs. The average of additive models is still an additive model, so it is explained
like a single one. `Ensemble` works with any additive models that have the same terms and read their
outputs in the same way: their tasks have the same class, arguments and state.

## Prediction

With `M` members, where the member `m` has the intercept `bias^m` and the functions `f_j^m`:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)

bias     = (bias^1 + ... + bias^M) / M
f_j(x_j) = (f_j^1(x_j) + ... + f_j^M(x_j)) / M
```

The sum shows the main effects. If the members have interactions, their terms are averaged the same
way. The ensemble also has its own `bias` parameter, which is zero and does not require a gradient: read
the intercept with `ensemble.intercept`.

## Training

The members are trained separately, usually from different seeds, then averaged: `fit` raises a
`TypeError` for an ensemble. The spread of
`member_contributions` shows where the members disagree, so where a shape is less reliable. Pass it
as `samples=` to `shape_curves`, `shape_surfaces` or the plots to get the
[uncertainty of the shapes](../uguide/explain.md#uncertainty-of-the-shapes).

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NAM, Ensemble
>>> from xainam.tasks import Regression
>>> ensemble = Ensemble(
...     [NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,)) for _ in range(5)]
... )
>>> ensemble(torch.zeros(4, 3)).outputs.shape
torch.Size([4, 1])
>>> ensemble.member_contributions(torch.zeros(4, 3)).shape
torch.Size([5, 4, 3, 1])

```

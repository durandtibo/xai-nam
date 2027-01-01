# HONAM

**Paper:** Higher-order Neural Additive Models: An Interpretable Machine Learning Model with Feature
Interactions. Kim, Choi and Kim. 2022.
<https://arxiv.org/pdf/2209.15409>

**Class:** [`xainam.models.HONAM`][xainam.models.HONAM]

## Idea

The Higher-Order NAM models interactions of any number of features without one network per
interaction. A network turns each feature into a vector, and the interaction of several features is
the elementwise product of their vectors.

## Prediction

With `order=2` (the default):

```text
prediction = bias + f_1(x_1) + ... + f_n(x_n) + sum over i < j of f_ij(x_i, x_j)
```

A larger `order` adds the terms of three features `f_ijk`, and so on. For a set `S` of distinct
features:

```text
h_j = g_j(x_j)                                  a vector of size embedding_dim
f_S(x_S) = < v_|S| , product over j in S of h_j >
```

- `g_j` is the network of the feature `j`.
- The product is elementwise, so no feature interacts with itself.
- `v_|S|` is a learned linear layer, one per number of features in the set.

The number of terms grows as `n^order`, while the number of parameters only grows linearly with `n`
and `order`.

## Training

By gradient descent. Keep `order` small with many features.

## Differences from the paper

The ExpDive units are not implemented: the networks are those of the [NAM](nam.md). The paper
computes the sum of each order recursively; this model computes each term, with the same total.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import HONAM
>>> from xainam.tasks import Regression
>>> model = HONAM(
...     schema=Schema.numeric(3), task=Regression(), order=3, embedding_dim=8, hidden_sizes=(16,)
... )
>>> model.terms
((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
>>> model(torch.zeros(5, 3)).contributions.shape
torch.Size([5, 7, 1])

```

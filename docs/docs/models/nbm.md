# NBM

**Paper:** Neural Basis Models for Interpretability.
Radenovic, Dubey and Mahajan. NeurIPS 2022.
<https://arxiv.org/pdf/2205.14120>

**Class:** [`xainam.models.NBM`][xainam.models.NBM]

## Idea

A [NAM](nam.md) has one network per feature, which is expensive with many features. A Neural Basis
Model learns a small set of basis functions shared by all the features with one network. The shape
of a feature is a weighted sum of these basis functions.

## Prediction

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)

f_j(x_j) = a_j1 * h_1(x_j) + a_j2 * h_2(x_j) + ... + a_jB * h_B(x_j)
```

`h_1, ..., h_B` are the outputs of the same network applied to one value at a time (`num_bases`,
100 by default). Only the coefficients `a` are specific to a feature, so a new feature costs `B`
parameters. With several outputs, `f_j` is multiplied by a weight specific to the feature and the
output.

Pairwise interactions (`pairs`) use a second basis, made by a network of two variables:

```text
f_ij(x_i, x_j) = a_ij1 * u_1(x_i, x_j) + ... + a_ijB * u_B(x_i, x_j)
```

## Training

By gradient descent. `basis_dropout` drops basis values and `term_dropout` drops whole terms.
With `batch_norm` (the default), the basis network uses batch normalization.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NBM
>>> from xainam.tasks import Regression
>>> model = NBM(schema=Schema.numeric(20), task=Regression(), num_bases=10, hidden_sizes=(16,)).eval()
>>> model(torch.zeros(5, 20)).contributions.shape
torch.Size([5, 20, 1])

```

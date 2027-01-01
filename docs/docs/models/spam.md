# SPAM

**Paper:** Scalable Interpretability via Polynomials.
Dubey, Radenovic and Mahajan. NeurIPS 2022.
<https://arxiv.org/pdf/2205.14108>

**Class:** [`xainam.models.SPAM`][xainam.models.SPAM]

## Idea

A Scalable Polynomial Additive Model has no neural network: it is a polynomial of degree 2. A full
polynomial has one coefficient per pair of features. SPAM writes the matrix of these coefficients as
a sum of a few rank-one matrices, so the number of parameters grows linearly with the number of
features.

## Prediction

In vector form, with `R` directions `u_r` (`rank`) and their weights `lambda_r`:

```text
prediction = bias + <w, x> + lambda_1 * <u_1, z>^2 + ... + lambda_R * <u_R, z>^2
```

where `z_i = sign(x_i) * sqrt(|x_i|)` (with `geometric_rescaling=True`, the default) or `z_i = x_i`.

Expanding the squares gives an additive model with one term per feature and per pair:

```text
prediction = bias + f_1(x_1) + ... + f_n(x_n) + sum over i < j of f_ij(x_i, x_j)

f_i(x_i)        = w_i * x_i + z_i^2 * sum over r of lambda_r * u_ri^2
f_ij(x_i, x_j)  = 2 * z_i * z_j * sum over r of lambda_r * u_ri * u_rj
```

## Training

By gradient descent. `basis_dropout` drops whole directions. The model scales the features to
`[-1, 1]` itself.

## Differences from the paper

The polynomials of degree 3 or more and the neural variant are not implemented.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import SPAM
>>> from xainam.tasks import Regression
>>> model = SPAM(schema=Schema.numeric(4), task=Regression(), rank=2).eval()
>>> model(torch.ones(5, 4)).contributions.shape  # 4 features and 6 pairs
torch.Size([5, 10, 1])

```

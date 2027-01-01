# GPNAM

**Paper:** Gaussian Process Neural Additive Models.
Zhang, Barr and Paisley. AAAI 2024.
<https://arxiv.org/pdf/2402.12518>

**Class:** [`xainam.models.GPNAM`][xainam.models.GPNAM]

## Idea

The function of each feature is a Gaussian process with an RBF kernel, approximated with random
Fourier features: a fixed set of cosine waves. Only the weight of each wave is learned, so the model
is linear in its parameters and its training is convex.

## Prediction

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)

f_j(x_j) = sum over s = 1..S of w_js * sqrt(2 / S) * cos(z_s * x_j / b_j + c_s)
```

- `S` is the number of waves (`num_frequencies`, 100 by default).
- The frequencies `z_s` and phases `c_s` are fixed and shared by the features.
- `b_j` is the kernel width (`kernel_width`): a smaller value gives a more wiggly function.
- Only the weights `w_js` and `bias` are learned.

## Training

For a regression, [`fit_ridge`][xainam.training.fit_ridge] computes the best weights in closed form. Otherwise the model is
trained by gradient descent.

## Differences from the paper

The pairwise variant (GP-NA2M) is not implemented. `fit_ridge` does not regularize the intercept,
unlike equation 8 of the paper, so that the fit does not depend on the origin of the target.

## Example

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.models import GPNAM
>>> from xainam.training import fit_ridge
>>> from xainam.tasks import Regression
>>> model = GPNAM(schema=Schema.numeric(3), task=Regression(), num_frequencies=20, kernel_width=0.5)
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> fit_ridge(model, TableData(model.schema, data, data.sum(dim=1, keepdim=True)))
>>> model(data).outputs.shape
torch.Size([100, 1])

```

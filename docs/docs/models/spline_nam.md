# SplineNAM

**Paper:** Structural Neural Additive Models: Enhanced Interpretable Machine Learning.
Luber, Thielmann and Säfken. 2023.
<https://arxiv.org/pdf/2302.09275>

**Class:** [`xainam.models.SplineNAM`][xainam.models.SplineNAM]

## Idea

SplineNAM replaces the network of each feature with a cubic regression spline: a smooth curve made
of cubic pieces that join at points called _knots_. The positions of the knots are learned. It has
far fewer parameters than a [NAM](nam.md). The paper calls it SNAM.

## Prediction

```text
prediction = bias + s_1(x_1) + s_2(x_2) + ... + s_n(x_n)
```

Each `s_j` is a natural cubic spline, described by its values `v_1, ..., v_K` at `K` knots
`k_1 < ... < k_K` (`num_knots`, 10 by default). For `x` between the knots `k_m` and `k_m+1`, with
`h = k_m+1 - k_m`, `a = k_m+1 - x` and `b = x - k_m`:

```text
s(x) = (a / h) * v_m + (b / h) * v_m+1
       + (a^3 / h - h * a) / 6 * c_m + (b^3 / h - h * b) / 6 * c_m+1
```

The `c_m` are the second derivatives at the knots. They follow from the knots and the values, and
are zero at the first and last knot. Outside the knots, the spline is extended by a straight line.

## Training

The values, and the knot positions when `learnable_knots=True`, are trained by gradient descent.
`SmoothnessPenalty` penalizes `integral of s''(x)^2` to control the wiggliness. `initialize` places
the knots at quantiles of the training data.

## Differences from the paper

The paper also fits the splines with iteratively reweighted least squares, chooses one smoothing
weight per feature and uses a tensor-product spline for a spatial interaction. This model is trained
with one weight and has no interaction.

## Example

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.models import SplineNAM
>>> from xainam.tasks import Regression
>>> model = SplineNAM(schema=Schema.numeric(3), task=Regression(), num_knots=8)
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> model(data).contributions.shape
torch.Size([100, 3, 1])

```

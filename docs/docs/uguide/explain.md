# Explanations

:book: This page describes the `xainam.explain` and `xainam.plot` packages.

All the tools below require a [centered model](models.md#centering). They also accept an
[`Ensemble`](training.md#ensembles), whose `member_contributions` shows the spread of its members.

## Shape curves

`shape_curves` evaluates the learned function of each feature on a regular grid, from the minimum to
the maximum of the feature in the data. It returns one curve per main effect: interaction terms are
skipped. The values of `x` are in the space of the model inputs, so
scaled if the data were scaled.

```pycon
>>> import torch
>>> from xainam.explain import shape_curves
>>> from xainam.models import NAM
>>> data = torch.rand(50, 3, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=3)
>>> model.center(data)
>>> curves = shape_curves(model, data, num_points=5)
>>> len(curves), curves[0].x.shape, curves[0].y.shape
(3, torch.Size([5]), torch.Size([5, 1]))

```

## Feature importance

The importance of a term is the mean absolute value of its centered contribution on the data.

```pycon
>>> from xainam.explain import feature_importance
>>> feature_importance(model, data).shape  # (num_terms, num_outputs)
torch.Size([3, 1])

```

## Plots

`plot_shape_curves` draws one panel per feature over the density of the data, as in the paper. It
needs the `matplotlib` extra. A curve in a region with a light shading is supported by few samples. Each output of the model has
its own line. `num_points` sets the resolution of the curves and `num_bins` of the density.
Interaction terms are not plotted.

```python
from xainam.plot import plot_shape_curves

figure = plot_shape_curves(model, data, feature_names=["age", "income", "rooms"])
figure.savefig("shape_curves.png")
```

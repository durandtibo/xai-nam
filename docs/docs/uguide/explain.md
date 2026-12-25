# Explanations

:book: This page describes the `xainam.explain` and `xainam.plot` packages.

All the tools below, except `purify`, require a [centered model](models.md#centering). They also accept an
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

## Group importance

With correlated features, the importance of each feature can be misleading: their shape functions can
share a signal, or cancel each other. `group_importance` measures the importance of a
[group of features](https://arxiv.org/pdf/2506.19937): the mean absolute value of the *sum* of their
contributions. It includes the interactions whose features are all in the group. You choose the
groups, for example from domain knowledge or from the correlations of the features.

```pycon
>>> from xainam.explain import group_importance
>>> group_importance(model, data, groups=[[0, 1], [2]]).shape  # (num_groups, num_outputs)
torch.Size([2, 1])

```

## Purification of the interactions

The split of the predictions between a pair and the main effects of its features is not unique, so
the curves of a model with pairs, such as `NA2M`, can be misleading. `purify` applies the functional
ANOVA of [Lengerich et al.](https://arxiv.org/pdf/1911.04974): it moves into the main effects
everything they can express, so that the mean of each pair is zero in each bin of each of its
features. The predictions do not change. It returns a new, centered `PurifiedModel` that works with
the tools above; the original model is not modified.

```pycon
>>> from xainam.explain import purify
>>> from xainam.models import NA2M
>>> pairwise = NA2M(num_features=3, hidden_sizes=(8,))
>>> purified = purify(pairwise, data, num_bins=8)
>>> bool(torch.allclose(purified(data).prediction, pairwise(data).prediction, atol=1e-5))
True
>>> len(shape_curves(purified, data))
3

```

The means are weighted by the data: empty regions do not count. A feature with at most `num_bins`
distinct values has one bin per value, otherwise the bins are delimited by quantiles, and the means
are zero over a bin, not at each of its values. The main effects of the purified model are not
smooth: they jump at the edges of the bins.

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

## Uncertainty with a Laplace approximation (LA-NAM)

`LaplaceApproximation` gives the posterior variance of each shape function of a trained model
([Bouchiat et al., 2024](https://arxiv.org/pdf/2305.16905)). The posterior of the parameters of
each term is a Gaussian, so the variance of the prediction is the sum of the variances of the terms.

```pycon
>>> import torch
>>> from xainam.data import make_additive_data
>>> from xainam.explain import LaplaceApproximation
>>> from xainam.models import NAM
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=5, hidden_sizes=(8,))
>>> laplace = LaplaceApproximation(model)  # or likelihood="bernoulli"
>>> laplace.fit(data.features, data.targets)
>>> laplace.optimize_hyperparameters()
>>> laplace.contribution_variance(data.features).shape
torch.Size([64, 5, 1])
>>> laplace.variance(data.features).shape
torch.Size([64, 1])

```

`optimize_hyperparameters` maximizes the marginal likelihood over one prior precision per term and
the noise. A large precision means that the data do not support the term.

To train the model as in the paper, alternate training and `fit` then `optimize_hyperparameters`,
and give the precisions to the penalty of the next epochs:

```pycon
>>> from xainam.penalties import GaussianPriorPenalty
>>> penalty = GaussianPriorPenalty(
...     weight=2 * laplace.noise_std**2 / len(data.features),  # for MSELoss
...     precision=laplace.prior_precision,
... )

```

Each term has a full curvature matrix of the size of its number of parameters, so use small
subnetworks: the paper uses one hidden layer of 64 units. The models with parameters shared by
several terms, such as `NBM`, and with several outputs are not supported.


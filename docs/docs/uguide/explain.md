# Explanations

:book: This page describes the `xainam.explain` and `xainam.plot` packages.

The shape curves, the feature and group importance, the local explanations and the plots center each
term on the data they receive: a contribution is shown relative to its mean on these data, so it
always describes the current parameters (see [Centering](models.md#centering)). They, PatternGAM and
`purify` also accept an [`Ensemble`](training.md#ensembles), whose `member_contributions` shows the
spread of its members. `LaplaceApproximation` takes a single model, not an ensemble.

The tools need an additive model, and raise a `TypeError` for another one. The data can stay on
another device than the model, as with `fit`: each batch is moved to the device and floating
dtype of the model, which is never moved, and the results are on the device of the data.

## Shape curves

`shape_curves` evaluates the learned function of each feature on a regular grid, from the minimum to
the maximum of the feature in the data. It returns one curve per main effect: the pairs have
[surfaces](#shape-surfaces). The values of `x` are in the units of the features that the model
receives: the raw units, as a model scales the features itself.

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.explain import shape_curves
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> features = torch.rand(50, 3, generator=torch.Generator().manual_seed(0))
>>> data = TableData(Schema.numeric(3), features)
>>> model = NAM(schema=Schema.numeric(3), task=Regression())
>>> curves = shape_curves(model, data, num_points=5)
>>> len(curves), curves[0].x.shape, curves[0].y.shape
(3, torch.Size([5]), torch.Size([5, 1]))

```

## Shape surfaces

`shape_surfaces` evaluates the function of each pair of features on the combinations of the two
grids. `terms` selects the pairs; by default, all the pairs of the model are computed.

```pycon
>>> from xainam.explain import shape_surfaces
>>> from xainam.tasks import Regression
>>> surfaces = shape_surfaces(
...     NAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)]), data, num_points=5
... )
>>> surfaces[0].features, surfaces[0].z.shape
((0, 2), torch.Size([5, 5, 1]))

```

For a nullable feature, a surface also has `x_missing_effect`, the function along `y` when
the first feature is missing, `y_missing_effect`, along `x` when the second one is missing, and `missing_effect`,
the value when both are missing. They are `None` otherwise, and the plots do not show them.

## Uncertainty of the shapes

With `samples=`, `shape_curves` and `shape_surfaces` also return `std`, the standard deviation of each
shape over some samples of the model. `samples` is a function that returns samples of the
contributions of some rows, of shape `(num_samples, num_rows, num_terms, num_outputs)`:

- `Ensemble.member_contributions`: one sample per member;
- `BayesNAM.sample_contributions`: draws of the weights;
- [`LaplaceApproximation.sample_contributions`](#uncertainty-with-a-laplace-approximation-la-nam):
  draws from the posterior of the weights.

`num_samples` is set with `functools.partial`. Each sample is centered by its own mean over the data,
so samples that differ by a constant in a term agree on its shape. The function is called once per
grid, with the rows of the data followed by those of the grid, so that a random function uses the same
weights for both. The samples of all these rows are held in memory: with a large dataset, pass a
subset as `features`. The effects of the missing values have no `std`.

```pycon
>>> from functools import partial
>>> from xainam.models import BayesNAM, Ensemble
>>> from xainam.tasks import Regression
>>> ensemble = Ensemble([NAM(schema=Schema.numeric(3), task=Regression()) for _ in range(4)])
>>> shape_curves(ensemble, data, num_points=5, samples=ensemble.member_contributions)[0].std.shape
torch.Size([5, 1])
>>> bayes = BayesNAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,))
>>> samples = partial(bayes.sample_contributions, num_samples=20)
>>> shape_curves(bayes, data, num_points=5, samples=samples)[0].std.shape
torch.Size([5, 1])

```

The plots take the same argument: `plot_shape_curves` draws a band of two standard deviations on each
side of each curve, and `plot_shape_surfaces` adds a panel with the standard deviation of each surface.

## Original units

A model scales the features itself, so the functions take the raw features and report the feature
values in their original units.

```pycon
>>> raw = torch.tensor([[0.0, 10.0, 1.0], [50.0, 30.0, 2.0]])
>>> shape_curves(model, TableData(model.schema, raw), num_points=3)[0].x
tensor([ 0., 25., 50.])

```

## Local explanations

`local_contributions` explains given rows with a `LocalExplanation`: the baseline, which is the mean
prediction on the reference data (usually the training data), the contribution of each term centered
on these data, and the prediction of the model. The prediction is the baseline plus the sum of the
contributions.

```pycon
>>> from xainam.explain import local_contributions
>>> rows = TableData(model.schema, data.features[:2])
>>> output = local_contributions(model, rows, data)
>>> output.contributions.shape  # (batch_size, num_terms, num_outputs)
torch.Size([2, 3, 1])
>>> output.baseline.shape  # (num_outputs,)
torch.Size([1])
>>> torch.allclose(output.prediction, output.baseline + output.contributions.sum(dim=1))
True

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
[group of features](https://arxiv.org/pdf/2506.19937): the mean absolute value of the _sum_ of their
contributions. It includes the interactions whose features are all in the group. You choose the
groups, for example from domain knowledge or from the correlations of the features.

```pycon
>>> from xainam.explain import group_importance
>>> group_importance(model, data, groups=[[0, 1], [2]]).shape  # (num_groups, num_outputs)
torch.Size([2, 1])

```

## Purification of the interactions

The split of the predictions between a pair and the main effects of its features is not unique, so
the curves of a model with pairs, such as `NAM(pairs="all")`, can be misleading. `purify` applies
the functional ANOVA of [Lengerich et al.](https://arxiv.org/pdf/1911.04974): it moves into the main
effects everything they can express, so that the mean of each pair is zero in each bin of each of
its features. The predictions do not change. It returns a new `PurifiedModel` that works with the
tools above; the original model is not modified.

```pycon
>>> from xainam.explain import purify
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> pairwise = NAM(schema=Schema.numeric(3), task=Regression(), pairs="all", hidden_sizes=(8,))
>>> purified = purify(pairwise, data, num_bins=8)
>>> bool(torch.allclose(purified(features).outputs, pairwise(features).outputs, atol=1e-5))
True
>>> len(shape_curves(purified, data))
3

```

The means are weighted by the data: empty regions do not count. A feature with at most `num_bins`
distinct values has one bin per value, otherwise the bins are delimited by quantiles, and the means
are zero over a bin, not at each of its values. The main effects of the purified model are not
smooth: they jump at the edges of the bins.

With missing values, nothing is moved to the main effect of a missing feature, so a main effect only
depends on its feature. The predictions do not change either.

## Data with missing values

The functions of this page that read data take NaN for the missing values, in the features that the
schema declares nullable (see [Missing values](data.md#missing-values)). This is the case of
`shape_curves`, `shape_surfaces`, the plots, `feature_importance`, `group_importance`,
`pattern_gam`, `local_contributions`, `purify`, the methods of `LaplaceApproximation`, `switch_off`
and `NATT.categorical_importance`. `purify` computes the corrections of a pair from the rows where
both of its features are observed.

```pycon
>>> import torch
>>> from xainam.explain import feature_importance
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> data = torch.tensor([[0.1, float("nan")], [0.5, 0.2], [float("nan"), 0.3]])
>>> schema = Schema.numeric(2, nullable=True)
>>> model = NAM(schema=schema, task=Regression(), hidden_sizes=(4,))
>>> feature_importance(model, TableData(schema, data)).shape
torch.Size([2, 1])

```

## Effect of a missing value

For a nullable feature, `ShapeCurve.missing_effect` is the centered contribution of a
missing value of the feature, and `None` otherwise. `missing_table` shows it for every feature, and
the plots draw it as a dashed line.

```pycon
>>> from xainam.explain import shape_curves
>>> from xainam.models import NAM
>>> from xainam.report import missing_table
>>> from xainam.tasks import Regression
>>> schema = Schema.numeric(3, nullable=True)
>>> data = TableData(schema, torch.rand(10, 3, generator=torch.Generator().manual_seed(0)))
>>> curves = shape_curves(NAM(schema=schema, task=Regression()), data, num_points=5)
>>> curves[0].missing_effect.shape
torch.Size([1])
>>> missing_table(curves).row_count
3

```

## Plots

`plot_shape_curves` draws one panel per feature over the density of the data, as in the paper. It
needs the `matplotlib` extra. A curve in a region with a light shading is supported by few samples.
Each output of the model has its own line. `num_points` sets the resolution of the curves and
`num_bins` of the density. A dashed line is the effect of a missing value. `plot_shape_surfaces`
draws a heatmap per pair of features and per output.

```python
from xainam.plot import plot_shape_curves

figure = plot_shape_curves(model, data, feature_names=["age", "income", "rooms"])
figure.savefig("shape_curves.png")
```

```python
from xainam.plot import plot_shape_surfaces

figure = plot_shape_surfaces(model, data, feature_names=["age", "income", "rooms"])
```

## Uncertainty with a Laplace approximation (LA-NAM)

`LaplaceApproximation` gives the posterior variance of each shape function of a trained model
([Bouchiat et al., 2024](https://arxiv.org/pdf/2305.16905)). The posterior of the parameters of
each term is a Gaussian, so the variance of the prediction is the sum of the variances of the terms.

The task of the model gives the likelihood: `Regression` or `Binary`.

```pycon
>>> import torch
>>> from xainam.data.synthetic import make_additive_data
>>> from xainam.explain import LaplaceApproximation
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> data = make_additive_data(64, generator=torch.Generator().manual_seed(0))
>>> model = NAM(schema=data.schema, task=Regression(), hidden_sizes=(8,))
>>> laplace = LaplaceApproximation(model)
>>> laplace.fit(data)
>>> laplace.optimize_hyperparameters()
>>> laplace.contribution_variance(data).shape
torch.Size([64, 5, 1])
>>> laplace.variance(data).shape
torch.Size([64, 1])

```

`optimize_hyperparameters` maximizes the marginal likelihood over one prior precision per term and
the noise. A large precision means that the data do not support the term.

The approximation only covers the weights. The structural parameters, such as the intercept or the
knots of a `SplineNAM`, are fixed at their trained values, so the variances do not include their
uncertainty.

`fit` copies the model: further training does not change the variances. Call `fit` again to describe
the new parameters.

To train the model as in the paper, alternate training and `fit` then `optimize_hyperparameters`,
and give the precisions to the penalty of the next epochs:

```pycon
>>> from xainam.penalties import GaussianPriorPenalty
>>> penalty = GaussianPriorPenalty(
...     weight=2 * laplace.noise_std**2 / len(data),  # for a Regression
...     precision=laplace.prior_precision,
... )

```

Each term has a full curvature matrix of the size of its number of parameters, so use small
subnetworks: the paper uses one hidden layer of 64 units. The models with parameters shared by
several terms, such as `NBM`, and with several outputs are not supported.

## Suppressor variables: PatternGAM

A suppressor is a feature without association with the target, which the model uses to cancel the
noise of another feature. Its shape function is not zero, so reading it as an effect of the feature
is wrong. `pattern_gam` measures the association of each term with the target instead
([Clark et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/31888563b194f9bb33ce1aebc7e1551c-Abstract-Conference.html)).
It takes a model whose task is `Regression` or `Binary`, and returns:

- `pattern`: the regression coefficient of each standardized term on the prediction;
- `slope` and `intercept`: a model `slope * f(x) + intercept` of the target fitted on each term alone,
  linear for a regression and logistic for a classification;
- `model_std` and `pattern_std`: the spread of the term in the model, and of its corrected version;
- `importance`: their product, large for the terms both used by the model and associated with the
  target.

Below, the second feature only measures the noise of the first one, and the model `x1 - x2` uses it:

```pycon
>>> import torch
>>> from torch import nn
>>> from xainam.explain import pattern_gam
>>> from xainam.models import AdditiveModel, Block
>>> from xainam.tasks import Regression
>>> class Difference(Block):
...     def __init__(self):
...         super().__init__([(0,), (1,)])
...         self.weight = nn.Parameter(torch.tensor([1.0, -1.0]))
...
...     def forward(self, input):
...         return (input * self.weight).unsqueeze(-1)
>>> generator = torch.Generator().manual_seed(0)
>>> signal, noise = torch.randn(2, 10000, generator=generator).unbind()
>>> features = torch.stack([signal + noise, noise], dim=1)
>>> data = TableData(Schema.numeric(2), features, signal.unsqueeze(1))
>>> model = AdditiveModel(Schema.numeric(2), [Difference()], Regression())
>>> explanation = pattern_gam(model, data)
>>> (explanation.model_std > 0.9).tolist()
[True, True]
>>> (explanation.pattern_std < 0.05).tolist()
[False, True]

```

The paper also averages the contributions over many fits and re-estimates their weights before
computing the patterns, which is not done here: pass an `Ensemble` to average over fits.

## Reports

`xainam.report` turns results into [`rich`](https://rich.readthedocs.io) tables: `model_table`
describes the terms of a model, `importance_table` ranks terms or groups of features, and
`pattern_table` shows a PatternGAM explanation. `log_table` renders a table as plain text and logs it
as one record of the logger `xainam.report`.

`xainam` never prints and never configures `logging`. Records of level `INFO` are not shown unless
the application configures a handler:

```pycon
>>> import logging
>>> import torch
>>> from xainam.explain import feature_importance
>>> from xainam.models import NAM
>>> from xainam.report import importance_table, log_table
>>> from xainam.tasks import Regression
>>> features = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
>>> data = TableData(Schema.numeric(2), features)
>>> model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(8,))
>>> table = importance_table(
...     feature_importance(model, data), model.terms, feature_names=["age", "income"]
... )
>>> table.row_count
2
>>> logging.basicConfig(level=logging.INFO)  # done by the application
>>> log_table(table)

```

## Precision

A tool computes in the dtype of what it receives, promoted to at least `float32`. No tool converts to
`float64` by itself: convert the model and the data with `double()` when you need it, on a device
that supports it (MPS has no `float64`).

`float32` can be inaccurate in these cases:

| Function                                           | `float32` can be inaccurate when                                      |
| -------------------------------------------------- | --------------------------------------------------------------------- |
| `LaplaceApproximation`, `optimize_hyperparameters` | the prior precision is weak (variance off by 2% at 1e-3, 95% at 1e-6) |
| `fit_ridge`                                        | the regularization is very small and the features are collinear       |
| `purify`                                           | the `tolerance` is close to the `float32` resolution (about 1e-7)     |

```pycon
>>> import torch
>>> from xainam.explain import LaplaceApproximation
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> features = torch.rand(20, 2, generator=torch.Generator().manual_seed(0)).double()
>>> laplace = LaplaceApproximation(
...     NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(8,)).double()
... )
>>> data = TableData(Schema.numeric(2), features, features.sum(dim=1, keepdim=True))
>>> laplace.fit(data)
>>> laplace.variance(data).dtype
torch.float64

```

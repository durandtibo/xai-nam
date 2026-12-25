# Architecture

## Additive models

Every model derives from `BaseAdditiveModel`, which computes

```text
prediction = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model implements `compute_contributions`, which
returns the value of each `f_S`. The base class handles the bias, feature dropout, centering, the
switching off of terms and the missing values.
The `intercept` is the `bias` parameter, except for the models that constrain it (`EviNAM`).

The subnetworks of the terms are evaluated in one operation by a shape module
(`xainam.shapes`), built on grouped layers (`xainam.nn`).

## Adding a model

Derive from `BaseAdditiveModel`, give it the terms and implement `compute_contributions`, as described
in [Custom models](../uguide/models.md#custom-models). Also implement `compute_term_parameters` if each term
has its own parameters, so that `GroupLassoPenalty` can switch terms off. Then add a case to
`tests/registry.py`, which runs the contract tests on it, and the module to its
`docs/docs/refs/` page.

## Packages

| Package        | Content                                                                 |
| -------------- | ----------------------------------------------------------------------- |
| `plot`         | plots of the shape curves (needs `matplotlib`)                          |
| `explain`      | shape curves, importance, purification, PatternGAM, Laplace             |
| `testing`      | checks that the loss of a module decreases                              |
| `training`     | `lightning` module (needs `lightning`), ensembles, pruning and GAMI-Net |
| `models`       | the additive models                                                     |
| `interactions` | screening and selection of pairs                                        |
| `losses`       | losses of the predictions                                               |
| `penalties`    | regularization terms                                                    |
| `metrics`      | evaluation metrics                                                      |
| `shapes`       | shape modules                                                           |
| `nn`           | layers that do not know about NAMs                                      |
| `data`         | scaling, missing indicators, survival data, synthetic data              |
| `utils`        | shared helpers                                                          |

## Package layering

A package only imports the packages below it. The contract is in `[tool.importlinter]` of
`pyproject.toml` and is checked with `lint-imports`.

```text
plot
explain
testing, training
models
interactions, losses, penalties
metrics
shapes
nn
data
utils
```

## Optional dependencies

`torch`, `coola` and `rich` are required. `lightning`, `matplotlib` and `scikit-learn` are optional:
importing `xainam` does not import them, and using a feature without its library raises an error
that names it.

# Architecture

## Additive models

Every model derives from `BaseAdditiveModel`, which computes

```text
prediction = bias + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model implements `compute_contributions`, which
returns the value of each `f_S`. The base class handles the bias, feature dropout and centering.

The subnetworks of the terms are evaluated in one operation by a shape module
(`xainam.shapes`), built on grouped layers (`xainam.nn`).

## Package layering

A package only imports the packages below it. The contract is in `[tool.importlinter]` of
`pyproject.toml` and is checked with `lint-imports`.

```text
plot
explain
testing, training
models
interactions, losses, penalties, metrics
shapes
nn
data
utils
```

## Optional dependencies

`torch`, `coola` and `rich` are required. `lightning`, `matplotlib` and `scikit-learn` are optional:
importing `xainam` does not import them, and using a feature without its library raises an error
that names it.

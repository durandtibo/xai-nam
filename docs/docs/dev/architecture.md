# Architecture

The properties that the design keeps, and their tests, are in [Design properties](design.md).

## Additive models

Every model is an `AdditiveModel`, which computes

```text
outputs = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. The model is made of blocks: a `Block` says which
terms it has and computes the value of each `f_S`. `FeatureTerms` applies a shape module to the
features of each term. The model handles the rest: the bias, feature dropout, the switching off of
terms and the missing values. A named model, such as `NAM`, is a constructor that builds its blocks.

## Tasks

A model holds its task, a `Task` of `xainam.tasks`, which is a submodule of the model. It gives the
number of outputs, the per-row loss, the initial intercept, how the outputs are read (`predict`,
`uncertainty`), the default metrics, and what the tools need (`residuals`, `curvature`). `fit`,
`prune_terms`, `train_gaminet` and the explanations read it, so no tool is given a loss.

The task also constrains the values of the model: each contribution goes through `task.activate`,
and the `intercept` is `task.activate_intercept(bias)`. Both are the identity, except for the
evidential tasks. A model whose contributions are already activated, `Ensemble` or `PurifiedModel`,
overrides `activate_contributions`.

The subnetworks of the terms are evaluated in one operation by a shape module
(`xainam.shapes`), built on grouped layers (`xainam.nn`).

```text
AdditiveModel  (scaling, intercept, feature dropout, switched-off terms, missing values, initialize)
      |
list of Block: (batch_size, num_features) -> (batch_size, len(terms), num_outputs)
      |
FeatureTerms (terms and a shape module), or a block of its own (polynomials, trees, ensembles, ...)
```

A model owns the scaling of its features, a `MinMaxScaler` that is the identity until `initialize`
fits it: the blocks receive scaled features, and the callers give raw ones. `forward` calls
`scaler.scale`, which reads no value, so it compiles, and then converts the features to the dtype and
device of the model: a tool moves features without changing their dtype. A model that wraps other models (`Ensemble`,
`PurifiedModel`) keeps the identity.

A model does not store any centering: an explanation centers on the data it receives. What a tool
reads terms takes an `AdditiveModel`. A tool raises a `TypeError` for another object.

Every block has the same contract, with a default for each method but `forward`: `initialize`,
`weights` (the weights of each term), `roughness`, `kl`, `select`,
which builds a block with some of the terms only, and `config`, the arguments that rebuild it. `FeatureTerms` slices the parameters of its shape
module; a block with parameters shared between terms keeps them. The model gives them for all its terms,
with `gates`, which is `None` without gates. The penalties and the Laplace approximation read only
these methods, so no tool probes a model.

`block_to_config` gives the `config` of a block with its type, as JSON types, and `block_from_config`
builds a new block from it, whose parameters and buffers come from a `state_dict`. A custom block is
registered with `register_block`, and a custom shape module with `register_shape_module`. A block that
holds whole models (those of `Ensemble` and `PurifiedModel`) has no configuration.

`model.predict`, `model.compute_contributions` and `model.compute_mean_contributions` evaluate a whole
dataset a batch at a time, and every tool goes through them.

`model.blocks` is the way to the modules of a model: for example `model.blocks[0].shape_module` for
the main effects of a `NAM` and `model.blocks[1].shape_module` for its pairs.

## Adding a model

The contributions have one path: the blocks, then the rule of the missing values, then the activation of the
task, then `transform_contributions`, then the switched-off terms and feature dropout. A model that changes the
values of its terms overrides `transform_contributions`, and nothing else of the pipeline.

Derive from `AdditiveModel` and build its blocks, as described in
[Custom models](../uguide/models.md#custom-models). `weights` has one signature at every
level: pairs of a weight and the index of the term of each of its rows. The base shape module
returns every non-structural parameter with one row per term, `FeatureTerms` forwards them and the
model adds the offsets of the blocks. Implement it in a new block whose terms have their own
parameters, or in a shape module with shared or several rows per term, so that `GroupLassoPenalty`
can switch terms off. List only the weights: a module declares its other parameters (knots, scales,
thresholds, gates, ...) with `structural_parameters`, which `WeightDecayPenalty` does not penalize.
Then add a case to `tests/registry.py`, which runs the contract tests on it, and the module to its
`docs/docs/refs/` page.

## Data

The data are checked once, at the entry of the function that reads them: `validate_features` of
`xainam.utils.missing` for the features, `Task.validate_target` for the targets
and `validate_index` of `xainam.utils.validation` for feature and term indices. A task narrows
`validate_target` to its domain.

## Devices

A function that takes data moves the data to the model with `move_to_module` of
`xainam.utils.device`, a batch at a time, and never moves the model. `fit` moves the penalties to
the model.

## State

A constructor argument that changes what the weights mean, and that no shape of a tensor reveals, is
saved with `save_config` of `xainam.utils.state` in the module that reads the weights: the terms of
an `AdditiveModel` and the class of its task, the numbers of categories of `NATT`. It is the only
check of a `state_dict`: several calls on a module are merged. Loading a `state_dict` saved with
another value raises an error. Arguments that do not change the loaded
function, such as dropout probabilities, are not saved.

## Packages

| Package        | Content                                                         |
| -------------- | --------------------------------------------------------------- |
| `plot`         | plots of the shape curves and surfaces (needs `matplotlib`)     |
| `report`       | `rich` tables of the results, sent through `logging`            |
| `explain`      | curves, surfaces, importance, purification, PatternGAM, Laplace |
| `testing`      | checks that the loss of a module decreases                      |
| `training`     | `fit`, pruning and GAMI-Net                                     |
| `penalties`    | regularization terms                                            |
| `models`       | the additive models, their blocks and the ensemble              |
| `interactions` | screening and selection of pairs                                |
| `tasks`        | target, per-row loss, predictions and uncertainty of a problem  |
| `metrics`      | evaluation metrics                                              |
| `shapes`       | shape modules                                                   |
| `nn`           | layers that do not know about NAMs                              |
| `data`         | schema, table data, scaling, survival, synthetic data           |
| `utils`        | shared helpers                                                  |

## Package layering

A package only imports the packages below it. The contract is in `[tool.importlinter]` of
`pyproject.toml` and is checked with `lint-imports`.

```text
plot, report
explain
testing, training
penalties
models
interactions, tasks
metrics
shapes
nn
data
utils
```

## Optional dependencies

`torch`, `coola` and `rich` are required. `matplotlib` is optional: importing `xainam` does not
import it, and using a feature without it raises an error that names it. The `datasets`
extra installs `polars`, used by `TableData.from_frame` and `Schema.infer`.

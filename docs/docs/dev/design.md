# Design properties

`xainam` is a PyTorch library of Neural Additive Models and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model belongs to the package if it has this form,
is trained in `torch` and returns the contribution of each term.

Each property has a gate: the test or job that fails when it breaks. A change that adds a claim
adds its gate, and a claim without a gate is given one or removed.

## NAM-like models only

Every model is `intercept + sum of learned term functions`, with explicit terms whose contributions
are returned. Non-additive models and generic ML tooling are out of scope.

Gate: `tests/integration/modules/test_additive.py`

## PyTorch

Every model and layer is an `nn.Module`; training and prediction only use `torch`. `torch`, `coola`
and `rich` are the only required dependencies.

Gate: `tests/integration/test_dependencies.py`

## Additive

The prediction is the intercept plus the sum of the contributions, including ensembles and purified
models. A local explanation adds up in the same way, from its baseline.

Gate: `tests/integration/modules/test_additive.py`

## One path

Every public way to get the contributions of a model gives the values of `forward`, including after
`switch_off`.

Gate: `tests/integration/modules/test_additive.py`

## Fixed structure

The terms of a model are set at construction: the constructor checks its blocks, and no two terms
have the same features. A `state_dict` only loads into a module that computes the same function:
same terms, categories and classes, and the same value of the constructor arguments that no shape
reveals, such as `gamma`. Loading a tree of modules is not atomic: a module that was loaded before
the failing one stays loaded.

Gate: `tests/unit/models/test_additive.py` and `tests/integration/modules/test_state.py`

## Predicts in one call

`model.predict(features)` predicts a dataset in evaluation mode, in batches, whatever the current
mode of the model, which is restored. It returns the mean of the target, in its own units, as the
task of the model reads it; `compute_outputs` returns the link scale.

Gate: `tests/integration/modules/test_initialized.py`

## Pure evaluation

Only `forward` and `fit` depend on the mode of a model. Every other method or function that
evaluates a model on data does so without dropout and without gradients, and restores its mode.

Gate: `tests/integration/modules/test_pure_evaluation.py`

## Isolated terms

In evaluation mode, the contribution of a term depends only on the features of the term. It holds
for purified models with missing values.

Gate: `tests/integration/modules/test_additive.py`

## Typed features

Features are floating point. Another dtype raises a `TypeError`, in `forward` and in every function
that reads features. The check reads no value, so it does not stop `torch.compile`.

Gate: `tests/integration/test_bad_data.py` and `tests/integration/modules/test_wrong_inputs.py`

## No silent bad data

A tool reads a `TableData`, which rejects at its construction a NaN in a feature that is not
nullable, an infinite value, a categorical value that is not a code, and a target or weight that is
not finite. The tool checks once, at its entry, that the data have the schema of the model
(`validate_table_data`), so a column is never read as another one, and `validate_target` of the
task checks the targets. Models do not check the values in `forward`, so such a NaN propagates to
the output without a data-dependent branch.

Gate: `tests/integration/test_bad_data.py`, `tests/integration/test_schema_rule.py`

## One device rule

A function that takes data moves the data to the device of the model, and the features keep their
dtype until the model has scaled them. It never moves the model. A result that has one row per input row is on the device of the input.
`move_to_device` (features) and `move_to_module` (targets) of `xainam.utils.device` do it, and
`initialize` uses at least `float32`.
A shape module moves the data of `initialize` to its own buffers.

Gate: `tests/integration/test_device_rule.py`, on the accelerator of the machine that runs it

## Missing values

NaN is the only marker of a missing value, and the schema says which features are nullable. There is
no mask. Every function that takes features accepts NaN in the nullable features.

There is one rule, applied by the engine: a term that reads a missing value of a nullable feature
gets a learned constant of that term, and a term that reads a NaN of another feature gets NaN. The
blocks never read NaN. A parameter is only allocated for the terms with a nullable feature. The rule
has no data-dependent branch.

Gate: `tests/integration/modules/test_additive.py`

## Raw features

A model takes features in their raw units, whatever their offset, up to the precision of the given
tensor. It learns their scaling from the training data, scales them in their own precision, and only
then converts them to its dtype. On a device without `float64` (MPS), `float64` features are scaled
where they are.

Gate: `tests/integration/test_scaling.py`

## One way

There is one implementation per concern: the scaling is `MinMaxScaler`, the check of a `state_dict`
is `save_config`, and the batched evaluation is `compute_contributions` and
`compute_mean_contributions` of a model.

Gate: review.

## One training meaning

A call that trains a model does what the documentation of the model says: `fit` rejects an
`Ensemble`, whose members are trained one by one.

Gate: `tests/integration/training/test_matrix.py`

## Fail before work

A bad argument raises before any training: `fit` checks its arguments before it initializes the
model, and `train_gaminet` before its first call of `fit`.

Gate: `tests/unit/training/test_loop.py` and `tests/unit/training/test_gaminet.py`

## No silent failure

A training that diverges raises, and leaves the model with its weights of before the call. A default
never makes a training useless: the weight of a prior penalty, which depends on the number of
samples, has none.

Gate: `tests/unit/training/test_loop.py`, `tests/integration/training/test_loop.py` and
`tests/unit/penalties`

## Unbiased intercept

A regularization does not shrink the intercept: adding a constant to the target of `fit_ridge` adds
it to the predictions.

Gate: `tests/unit/training/test_ridge.py`

## Trainable

Every model trains with `fit` and each task (regression, binary, multiclass, distributional,
evidential and survival). The exception is `Ensemble`,
which `fit` rejects: its members are trained separately.

Gate: `tests/integration/training/test_matrix.py`

## Fully explainable

Every term of order 1 or 2 of every model can be evaluated, ranked and plotted, including the learned
effect of a missing value. The curves and surfaces have the standard deviation of the samples of the
model, if it has any: the members of an `Ensemble`, or the draws of `BayesNAM` and
`LaplaceApproximation`.

Gate: `tests/integration/modules/test_additive.py`, `tests/unit/explain/test_shape.py` and
`tests/integration/test_laplace.py`

## Zero means no effect

Regularization and pruning only act on weights: parameters whose value zero switches a term off.
Intercepts, knots, locations, scales, thresholds, gates and tokens are structural parameters, which
each module declares with `structural_parameters`; the parameters of the `torch` normalization layers
are structural without a declaration.

Gate: `tests/integration/modules/test_additive.py`

## Original units

An explanation can be expressed in the units of the raw features. Scaling does not have to touch
categorical codes.

Gate: `tests/integration/test_raw_units.py`

## Faithful state

A `state_dict` loads only into a module that computes the same function. Another one raises and is
left unchanged, but a module of the same tree loaded before it stays loaded.

Gate: `tests/integration/modules/test_state.py`

## Caller's model

A tool restores the modes it changes and leaves `requires_grad` as it found it.

Gate: the unit tests of the tools that train or evaluate a model.

## Stated task

A model holds its task, and no model has a default one. A tool reads the task of the model, and a
task that a tool cannot use raises a `TypeError`, for example `Multiclass` for `pattern_gam`.

Gate: `tests/unit/explain/test_pattern.py` and `tests/unit/explain/test_laplace.py`

## No stale state

An explanation is computed from the current parameters and the data it receives. A tool that keeps
results, such as `LaplaceApproximation`, keeps a copy of the model they describe.

Gate: `tests/integration/test_centering.py` and `tests/unit/explain/test_laplace.py`.

## Reproducible per device

Running the same experiment again on the same device, with the same versions and seed, gives the
same result: exactly on CPU, up to the nondeterminism of the kernels on a GPU. Different devices may
give different results.

Gate: `tests/integration/modules/test_reproducibility.py`

## Controlled randomness

All randomness comes from `torch` generators, so `torch.manual_seed` controls it. A function that
draws outside `forward` and construction also takes a `generator`, and passes it on: `fit` gives
its `generator` to `initialize`.

Gate: `tests/integration/modules/test_reproducibility.py` and the unit tests of the generators.

## Any device

Models, tasks, penalties, training and explanations run on any `torch` device, including one
without `float64`. Outputs are on the device of the inputs. A tool accepts data on another device
than the model, as `fit` does.

Gate: `tests/integration/test_devices.py`

## `float32` by default, `float64` on request

Computations are in `float32`. With `float64` inputs (and a `float64` model) they are in `float64`,
on the devices that support it. The docstring of a function says when `float32` can be inaccurate.

Gate: `tests/integration/test_devices.py` and `tests/integration/test_precision.py`.

## Typed

Every function is annotated, the package ships `py.typed`, and `ty` and `pyright` are clean. `Any`
is not used where a protocol can say what is needed.

Gate: `ci-type-checking`

## Documentation up to date

Every public name is in the API reference and has a docstring with a runnable example; the examples
of the docstrings and of the guides run; what the docs claim exists.

Gate: `tests/integration/test_documentation.py` and `ci-doctest`.

## One contract

A tool that reads terms takes an `AdditiveModel`. A tool either works on a model or scaler, or
raises a `TypeError` that says what is missing. A tool that takes a dataset evaluates it `batch_size` rows at a time (bounded memory;
gate: `tests/integration/test_bounded_memory.py`). Training with the survival losses and
`sample_risk_sets` also need memory linear in the number of rows, and one that returns a value per term keeps no
more than one value per term. An input that a tool cannot handle raises, for
example an incomplete group of `CoxTime`. Every block has the whole contract, `weights`, `roughness`
and `kl`, with defaults in `Block`, so no tool probes a model: a penalty of a quantity that a model
does not have is zero, except the gate penalties, which raise on a model without gates. A layer is not
ignored: `kl` sums every module of a block with a `kl_divergence` method.

Gate: `tests/integration/test_block_contract.py`

## One name per concept

The same thing has the same name and signature on every object, for example `num_outputs` and
`initialize(input, *, generator=None)`.

Gate: review.

## Extensible

A new model is a new term block or shape module, with one method per concept. It changes no engine,
task, penalty, explanation or trainer: `train_gaminet` trains any model with pairs.

Gate: `tests/integration/test_extensibility.py` and `tests/unit/training/test_gaminet.py`

## Explicit data fitting

What a model computes from data before training, including the scaling of its features, is computed
by `initialize`. `fit` and `fit_ridge` call it once, for a model that is not initialized: training
further never moves the scaling, the bins or the knots. A second call raises a `RuntimeError`, so a
trained model cannot be refitted by mistake.

Gate: `tests/integration/modules/test_initialized.py`

## Portable

Models compute in their own dtype, round trip through `state_dict` and can be exported.

Gate: `test_state.py` and `test_export.py` of `tests/integration/modules`.

## Compilable

Every layer, shape module and model compiles with `torch.compile` without a graph break, in
training and evaluation modes, and computes what it computes uncompiled, up to rounding. The random
draws of a compiled module in training mode are not the uncompiled ones.

A module that reads a buffer and then updates it in `forward` assigns a new tensor instead of
changing it in place, because the compiled backward can compute a value from the buffer again.

Gate: `tests/integration/modules/test_compile.py`

## Strict arguments

Wrong types, ranges and shapes are rejected with the name of the argument.

Gate: the unit tests.

## Light imports

Importing `xainam` or one of its packages does not import an optional library.

Gate: `tests/integration/test_optional_dependencies.py`

## Layered

A package only imports the packages below it.

Gate: `ci-cyclic-imports`

## Readable reports

Results can be reported as `rich` tables, sent through `logging`. The package never calls `print`
and never configures logging handlers.

Gate: `tests/unit/report` and the `ruff` rule `T20`.

## Not guaranteed

- **Causality.** A shape function describes the model, not the effect of an intervention.
  Correlated features (concurvity) and suppressors can make it misleading; `concurvity`,
  `group_importance` and `pattern_gam` diagnose this, they do not remove it.
- **Unique split between a pair and its main effects** when they are trained jointly. Only
  `ANOVATPNN` (by construction) and `purify` (afterwards, on the bins of the data) give one.
- **Term isolation in training mode**, for `NODEGAM` during the annealing and for batch
  normalization.
- **Equality across devices, `torch` versions or thread counts.** A device has its own generator
  and kernels.
- **Exact repeats on a GPU.** Some kernels are nondeterministic (on MPS, the gradient of the bins
  of `DNAMite` has no deterministic version). The package does not set global flags.
- **Inputs.** A model takes raw features. Before `initialize`, its scaling is the identity, so the
  features of a training loop that does not call it should be about in `[-1, 1]`.

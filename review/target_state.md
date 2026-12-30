# `xainam`: target state and the changes to reach it

This document defines the properties of `xainam`, compares them with `main`, and proposes the state
to reach. The aim is **one rule per concern**: one way to save a configuration, one check of the
data, one device rule and one name per concept.

It was written from the whole of `src/xainam` at `616eea2`. Claims are marked:

- **[verified]**: reproduced by a script on macOS, CPU and MPS, with `torch` 2.16.0.
- **[reading]**: from reading the code only.

It replaces the previous target state. Nothing in `src`, `tests` or `docs` is changed by this
document.

## Constraints

1. **NAM-like models only.** Every model is `g(E[y | x]) = intercept + sum_S f_S(x_S)`, fitted by
   the model itself. No post-hoc explainer of a black box.
2. **Simple and easy to maintain.** One engine, one extension point. No configuration system, no
   factory, no second path.
3. **Breaking changes are fine.** The version is `0.0.1a0` and nothing is published. A change is
   judged by the state it leads to, so renamed or removed names get no alias.
4. **`torch` first.** Required: `torch`, `coola`, `rich`. Optional and imported lazily:
   `matplotlib`, `polars`.

## 1. Properties

These are the properties of the package. They extend
[design.md](../docs/docs/dev/design.md), which describes what holds today. **keep**: holds and has a
gate. **tighten**: holds in part (the finding says where not). **new**: does not hold yet.

### 1.1 Model

| Property             | Statement                                                                                                              | Status       | Enforced by                                          |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------ | ---------------------------------------------------- |
| NAM-like only        | See constraint 1.                                                                                                      | keep         | Every model is an `AdditiveModel` or wraps some.     |
| PyTorch              | Layers, shape modules, models, losses and penalties are `nn.Module` subclasses that work in a user's own loop.         | keep         | `tests/registry.py` and its contract tests.          |
| Additive             | `prediction = intercept + contributions.sum(dim=1)`, `contributions` of shape `(batch_size, num_terms, num_outputs)`. | keep         | Contract tests of every case.                        |
| One path             | One `forward`, in `AdditiveModel`. A model is a list of blocks and at most one `transform_contributions` hook.         | keep         | No subclass overrides `forward`.                     |
| Fixed structure      | The terms are set at construction. Changing them builds a new model.                                                   | keep         | No API mutates the terms.                            |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                                               | keep         | Isolation tests.                                     |
| Fully explainable    | Every term can be evaluated on its own and has an importance. Every learned effect can be read, missing ones too.      | tighten (F6) | Explanation tests over every model.                  |
| Zero means no effect | A term whose penalized parameters are all zero contributes a constant.                                                 | keep         | Contract test over every model with term parameters. |

### 1.2 Data

| Property           | Statement                                                                                                 | Status       | Enforced by                                       |
| ------------------ | --------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------------- |
| Missing values     | The `bool` mask `missing` is the only source of missingness. A masked value is NaN.                       | keep         | Missing value tests, with and without a mask.     |
| Missing everywhere | Whatever a model that handles missing values can do with complete data, it can do with a mask.            | new (F6)     | One test per public function that takes features. |
| No silent bad data | A function that reads data rejects an unmarked NaN, an infinite value and a target its loss cannot use.   | tighten (F2) | One parametrized test over the public functions.  |
| One contract       | Inputs are `(batch_size, num_features)`. What a module cannot handle raises. Tools use `batch_size` rows. | tighten (F7) | Wrong input, capability and bounded memory tests. |
| Original units     | Explanations can be reported in the raw units of the features.                                            | keep         | `tests/integration/test_raw_units.py`.            |

A model does not check its input in `forward`: an unmarked NaN propagates to the output, so
`forward` has no data-dependent branch.

### 1.3 State and execution

| Property              | Statement                                                                                                     | Status           | Enforced by                                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------- | ---------------- | ----------------------------------------------- |
| Faithful state        | A `state_dict` loads only into a module that computes the same function; another one raises and is unchanged. | new (F1)         | Load test over a changed argument of each case. |
| No stale state        | No saved value goes wrong silently when the parameters change.                                                | keep             | Centering is computed by the explanations.      |
| One device rule       | A function that takes data moves the data to the model, never the model to the data.                          | new (F3, F5)     | Device tests of every public function.          |
| Caller's model        | A tool restores the modes it changes and leaves `requires_grad` as it found it.                               | tighten (F4)     | Tests over the tools that train or evaluate.    |
| Controlled randomness | Randomness comes from a `torch.Generator` the caller can give.                                                | keep             | Reproducibility tests.                          |
| Reproducible          | On one device, the same seed gives the same results.                                                          | keep             | Reproducibility tests.                          |
| Any device, precision | CPU, CUDA and MPS; `float32` by default, `float64` on request.                                                | keep             | Device and precision tests.                     |
| Compilable            | `torch.compile` accepts every layer and model, with the same results.                                         | tighten (F13)    | `test_compile.py`.                              |
| Portable              | `state_dict` round trip and `torch.export`.                                                                   | keep             | `test_state.py`, `test_export.py`.              |

### 1.4 Code and documentation

| Property             | Statement                                                                               | Status         | Enforced by                                      |
| -------------------- | --------------------------------------------------------------------------------------- | -------------- | ------------------------------------------------ |
| One name per concept | The same thing has the same name and signature on every object.                         | new (F8, F9)   | Review.                                          |
| Extensible           | A new variant is a subclass of one base class or of one block. No engine or tool edits. | keep           | `tests/integration/test_extensibility.py`.       |
| Explicit data fit    | Bins, knots and reference values are set by `initialize` or given, never in `forward`.  | keep           | Purity tests.                                    |
| Typed and strict     | Type hints everywhere; constructors reject invalid arguments.                           | tighten (F12)  | `ty`, argument tests.                            |
| Light and layered    | No optional library at import; the layers of `[tool.importlinter]`.                     | keep           | `test_optional_dependencies.py`, `lint-imports`. |
| Readable reports     | Results can be printed as `rich` tables.                                                | keep           | `xainam.report` tests.                           |
| Documented           | Public objects have docstrings with runnable examples.                                  | keep           | Doctests, strict documentation build.            |

**Not guaranteed:**

- Causality: contributions show how the model uses its inputs.
- A unique split between pairs and main effects. `purify` picks one, under an independent reference.
- Term isolation in training (annealing of `NODEGAM`, batch normalization).
- Equality across devices, or exact repeats on GPU.
- Atomic loading of a tree of modules: a module that was loaded before the failing one stays loaded.

## 2. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                                                | Status     |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| F1  | **A `state_dict` loads into a module that predicts something else.** Maximal change of the prediction on one batch: `GrandSlamin(hierarchy=)` 0.40, `DNAMite(gamma=)` 0.38, `SPAM(geometric_rescaling=)` 0.085, `DNAMite(kernel_size=)` 0.073, `GrandSlamin(gamma=)` 0.044, `NATT(num_heads=)` 9e-6. `MinMaxScaler(feature_range=)` and `MinMaxScaler(features=)` change the scaled data. | [verified] |
| F2  | **Bad data is silent.** `fit` on an infinite feature or a NaN target returns a NaN `bias` without error; `LaplaceApproximation.fit` and `pattern_gam` return NaN. `BCEWithLogitsLoss` accepts a target of 3 and `CoxLoss` an event of 2. `feature_importance` returns NaN for a feature with an infinite value.                                        | [verified] |
| F3  | **Data-fitting methods do not follow the device of the model.** With a model on MPS and CPU data, `initialize` (`SplineNAM`, `DNAMite`, `ANOVATPNN`, `NODEGAM`), `GPNAM.fit_ridge` and `BayesNAM.sample_contributions` raise a `RuntimeError`, while `fit` moves each batch.                                                                           | [verified] |
| F4  | **`train_gaminet` unfreezes parameters that the caller froze**: after stage 2 it calls `requires_grad_(True)` on the main blocks.                                                                                                                                                                                                                      | [verified] |
| F5  | **`train_gaminet` moves the model to the data** (`model.to(features.device, dtype)`), the opposite of `fit` and `prune_terms`.                                                                                                                                                                                                                         | [reading]  |
| F6  | **Missing values stop short of several tools.** `GPNAM.fit_ridge` has no `missing` and rejects NaN, even with `missing_values=True`. `sample_risk_sets` has no `missing`, so the caller rebuilds the mask from NaN. `ShapeSurface` has no field for the learned effect of a missing feature of a pair, which the model has.                            | [verified] |
| F7  | **`BayesNAM.sample_contributions` has no `batch_size`**: it evaluates all the rows at once, `num_samples` times.                                                                                                                                                                                                                                       | [verified] |
| F8  | **"Compute from data before training" has three names**: `initialize`, `BinnedShapeModule.fit_bins` and `TensorProductShapeModule.fit_reference`. `BaseShapeModule.initialize` takes no `generator`, so the one given to the model is dropped.                                                                                                         | [reading]  |
| F9  | **`MultitaskNAM` calls the number of outputs `num_tasks`**, unlike the engine, the losses and `fit`.                                                                                                                                                                                                                                                   | [reading]  |
| F10 | **A second training path lives on a model class.** `GPNAM.fit_ridge` is the only training outside `xainam.training`, with its own checks.                                                                                                                                                                                                              | [reading]  |
| F11 | **`BayesNAM` has no `pairs`**, though it uses the shape module of `NAM`, which has them.                                                                                                                                                                                                                                                               | [reading]  |
| F12 | **`TransformerBlock.forward` returns `Any`.**                                                                                                                                                                                                                                                                                                          | [reading]  |
| F13 | **One compile test fails**: `test_compile_training_runs[SplineShapeModule-1-inductor]`, on a `UserWarning` of `torch.searchsorted` about a non-contiguous tensor. In the same run, 8346 tests pass and 24 are skipped. CI on `616eea2` had not finished when this was written.                                                                         | [verified] |
| F14 | **The same checks are written several times**: feature and term indices are validated in a loop of their own in several modules, and `NormalNLLLoss` and the evidential losses check the shape of their predictions separately.                                                                                                                          | [reading]  |
| F15 | **The synthetic generators have no namespace of their own**: `xainam.data` re-exports all of `synthetic.py` next to the tools for real data, and `split_data`, which works on any `TabularData`, is defined in `synthetic.py`.                                                                                                                           | [reading]  |

What is already right and must not regress: the single forward path, the blocks, `switch_off`, the
missing mask (all 16 models compile with `fullgraph` under `aot_eager` and export with it,
**[verified]**), the capability protocols, the batched explanations, the layering and the contract
tests over `tests/registry.py`.

## 3. Architecture

The data flow of a model does not change. The change is at the entry of the functions that read data:

```text
data -> validate (once) -> move to the model -> initialize | fit | fit_ridge | explain

(features, missing)
  -> blocks            one TermBlock per group of terms; NaN is the internal marker
  -> missing values    engine, for the blocks that do not handle NaN
  -> transform         transform_contributions
  -> switch off        engine
  -> term dropout      engine, training only
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions
```

### 3.1 One rule for the configuration (F1)

A constructor argument that changes what the weights mean, and that no tensor shape reveals, is
saved as a buffer and compared on load. One function in `xainam.utils.state`, on top of the existing
`check_state_buffer`:

```python
def save_config(module: nn.Module, **config: object) -> None:
    text = json.dumps(config, sort_keys=True)
    value = torch.tensor(list(text.encode()), dtype=torch.uint8)
    module.register_buffer("config", value)

    def check(module, state_dict, prefix, *args):
        message = f"Expected a state_dict saved with {text}"
        check_state_buffer(state_dict, f"{prefix}config", module.config, message=message)

    module.register_load_state_dict_pre_hook(check)


# in BinnedShapeModule
save_config(self, gamma=gamma, kernel_size=kernel_size)
```

| Module              | Saved arguments             |
| ------------------- | --------------------------- |
| `SPAM`              | `geometric_rescaling`       |
| `GrandSlamin`       | `hierarchy`, `gamma`        |
| `BinnedShapeModule` | `gamma`, `kernel_size`      |
| `NATT`              | `num_heads`                 |
| `MinMaxScaler`      | `feature_range`, `features` |

Arguments that do not change the loaded function (`dropout`, `feature_dropout`, the annealing
options of `NODEGAM`) are not saved. The existing checks of terms, cardinalities and classes stay:
their values are tensors already.

### 3.2 One rule for the data (F2, F14)

Three public functions, each the only place of its check:

```python
# xainam.utils.missing: replaces validate_missing_mask
def validate_features(features: torch.Tensor, missing: torch.Tensor | None) -> None:
    """Raise on a bad mask, an unmarked NaN or an infinite value."""


# xainam.utils.validation
def validate_index(index: int, size: int, *, name: str) -> None: ...


class BaseLoss(nn.Module, ABC):
    def validate_target(self, target: torch.Tensor) -> None:
        """Raise if the loss cannot use the target. The default requires finite values."""
```

- `fit`, `prune_terms`, `train_gaminet`, `initialize`, `fit_ridge`, `LaplaceApproximation.fit`,
  `pattern_gam` and the explanations call them once, at their entry.
- A loss narrows `validate_target`: labels in `[0, 1]` for `BCEWithLogitsLoss`, events in `{0, 1}`
  for the survival losses.
- Losses and models check nothing about the values in `forward`.

### 3.3 One rule for the device (F3, F5)

> A function that takes data moves the data to the device and floating dtype of the model. It never
> moves the model. A result that has one row per input row is on the device of the input.

`initialize`, `fit_ridge`, `sample_contributions` and `train_gaminet` follow it, with `find_device`.
A shape module called directly with `initialize` moves the data to its own buffers. `fit` still
moves the loss and the penalties to the model.

### 3.4 One name per concept (F8, F9, F10)

```python
# Every module that learns something from data before training
def initialize(self, input, *, generator: torch.Generator | None = None) -> None: ...


# xainam.training: replaces GPNAM.fit_ridge
def fit_ridge(model, features, target, *, missing=None, regularization=1.0) -> None: ...
```

- `fit_bins` and `fit_reference` become `initialize`. The `fit` of the preprocessing modules keeps
  its name: they are transforms fitted and used outside a model.
- `MultitaskNAM(num_features, num_outputs)`; `num_tasks` is removed.
- `fit_ridge` needs a capability `HasLinearFeatures`: a model whose contributions are linear in
  its features and weights. `GPNAM` has it.

### 3.5 Missing values to the end (F6)

- **Ridge regression with a mask.** The features of a term with a masked value are zero, and one
  column per term marks it. The solution gives the weights and `missing_values`:

  ```python
  phi = compute_features(torch.nan_to_num(x)) * ~missing_term
  design = torch.cat([ones, phi, missing_term], dim=1)
  ```

- `sample_risk_sets(features, times, events, *, missing=None)` returns
  `(inputs, targets, missing_of_inputs)`.
- `ShapeSurface` gets the effects of a missing feature: one curve along the other feature for each
  feature of the pair, and the value when both are missing. They are `None` if the model does not
  handle missing values, as for `ShapeCurve`.

### 3.6 The data package: `core` and `synthetic` (F15)

```python
from xainam.data import TabularData, split_data
from xainam.data.synthetic import add_missing_values, make_additive_data
```

- `xainam.data.synthetic` is the only import path of `SHAPE_FUNCTIONS`, `make_additive_data`,
  `make_multitask_data`, `make_seasonal_data`, `make_sensitivity_data`, `add_noise_features` and
  `add_missing_values`. `xainam.data` no longer re-exports them.
- A new `xainam.data.core` holds `TabularData`, moved from `tensors.py`, and `split_data`, moved from
  `synthetic.py`. Both stay exported by `xainam.data`.
- `tensors.py` keeps the conversion from a DataFrame, `to_tensors`. The other modules of
  `xainam.data` import from `core`, which imports none of them.
- `synthetic` stays one module: a sub-package is not needed at its size.

### 3.7 Small fixes (F4, F7, F11, F12, F13)

- `train_gaminet` records the `requires_grad` of each parameter and restores it.
- `sample_contributions(input, num_samples, *, generator, missing, batch_size)`. One seed is drawn
  per sample, and the generator of the layers is reset to it before each batch, so a sample is one
  draw of the weights applied to all the rows.
- `BayesNAM(pairs=...)`, built as in `NAM`.
- `TransformerBlock.forward` returns `torch.Tensor | tuple[torch.Tensor, torch.Tensor]`.
- The `searchsorted` warning is fixed in `SplineShapeModule` or, if it is raised by the compiled
  code itself, filtered in the test with its reason. Passing `.contiguous()` or `.clone()` of the
  searched values does not remove it **[verified]**.

### What is deliberately not proposed

- **A configuration object or a factory** to rebuild a model from a file. 3.1 checks, it does not
  build.
- **A check of the values in `forward`.** It would synchronize the device at every batch.
- **A batch object for the inputs**, or `TabularData` as an argument of the models and tools. Plain
  tensors and the `missing` mask follow the call of the model, and also work without targets.
- **Per-feature handling of missing values.** A model accepts a mask as a whole. Accepting it for
  some features only would require reading the mask in `forward`.
- **Merging the models into one configurable class.** The named constructors are short and
  documented one by one.
- **Calling `initialize` inside `fit`.** A second call would move the bins of a trained model.
- **A scikit-learn estimator, or more options in `fit`** (optimizer, schedulers). The models are
  regular modules.
- **`pairs` on `SplineNAM`, `GPNAM` and `DNAMite`**, and term parameters for `NATT`: new methods,
  not API gaps.

## 4. Public API after the change

| Today                                          | Target                                                       |
| ---------------------------------------------- | ------------------------------------------------------------ |
| `GPNAM.fit_ridge(data, targets)`               | `xainam.training.fit_ridge(model, features, target, ...)`    |
| `BinnedShapeModule.fit_bins(data)`             | `BinnedShapeModule.initialize(input)`                        |
| `TensorProductShapeModule.fit_reference(data)` | `TensorProductShapeModule.initialize(input)`                 |
| `MultitaskNAM(num_features, num_tasks)`        | `MultitaskNAM(num_features, num_outputs)`                    |
| `validate_missing_mask(features, missing)`     | `validate_features(features, missing)`                       |
| `xainam.data.make_additive_data`, ...          | `xainam.data.synthetic.make_additive_data`, ...              |
| `sample_risk_sets(...) -> (inputs, targets)`   | `sample_risk_sets(..., missing=) -> (inputs, targets, mask)` |
| none                                           | `BaseLoss.validate_target`, `save_config`, `validate_index`  |
| none                                           | `HasLinearFeatures`, `BayesNAM(pairs=)`                      |
| none                                           | `sample_contributions(..., batch_size=)`                     |

`xainam.testing` is unchanged, including `is_loss_decreasing`.

## 5. What the changes affect in the repository

| Area                                   | Change                                                                                |
| -------------------------------------- | ------------------------------------------------------------------------------------- |
| `docs/docs/uguide/`                    | models and training (`fit_ridge`, `num_outputs`, errors on bad data), explanations    |
| `README.md`, `examples/`, docstrings   | the imports of the synthetic generators (step 12)                                     |
| `docs/docs/dev/`                       | `design.md` takes the properties of section 1; `architecture.md` the rules of 3.1-3.3 |
| `docs/docs/models/`, `docs/docs/refs/` | `GPNAM`, `MultitaskNAM`, `BayesNAM` and the new names                                 |
| `tests/registry.py`                    | a changed argument for each configured module                                         |
| `tests/integration/`                   | load, bad data, mask and device tests over the public functions                       |

## 6. Evidence: prototypes

Throw-away scripts, kept outside the repository.

| Proposal                                | On `main`                          | Prototype                                                                                                                 |
| --------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Configuration as a `uint8` buffer (3.1) | other arguments load silently (F1) | Round trip through `torch.save` with `weights_only`; another value raises before the weights change; compiles and exports. |
| Data moved to the model (3.3)           | `RuntimeError` on MPS (F3)         | The `initialize` of the four models, `fit_ridge` and `sample_contributions` work once the data are on MPS.                |
| Ridge regression with a mask (3.5)      | raises (F6)                        | In `float64` on 200 rows, the gradient of the ridge objective of `forward` at the solution is at most 2.3e-14.            |
| One seed per sample (3.7)               | no `batch_size` (F7)               | Samples with batches of 7 and of 20 rows are equal, and the samples differ from each other.                               |

The ridge prototype penalizes the bias and the missing contributions, as `fit_ridge` penalizes the
bias today.

Not prototyped: `validate_features`, `validate_target`, the renames, the missing effects of
surfaces and the `BayesNAM` pairs.

## 7. Changes to reach the target state

One pull request per step, each releasable. Step 1 comes first so that the CI is green. Steps 6, 7
and 9 edit the shape modules or `GPNAM` and are stacked in this order.

| Step | Change                                                              | Breaking                                      | PR   |
| ---- | ------------------------------------------------------------------- | --------------------------------------------- | ---- |
| 1    | Fix the failing compile test (F13).                                 | no                                            | #204 |
| 2    | `train_gaminet` keeps `requires_grad` and the device (F4, F5).      | the model stays on its device                 | #205 |
| 3    | `save_config` (F1).                                                 | old `state_dict`s of five modules do not load |      |
| 4    | `validate_features`, `validate_target`, `validate_index` (F2, F14). | bad data raise                                |      |
| 5    | `TransformerBlock` return type (F12).                               | no                                            |      |
| 6    | `initialize` everywhere (F8).                                       | `fit_bins`, `fit_reference` removed           |      |
| 7    | Device rule in the data-fitting methods (F3).                       | no                                            |      |
| 8    | `MultitaskNAM(num_outputs)` (F9).                                   | `num_tasks` removed                           |      |
| 9    | `training.fit_ridge`, with `missing` (F10, F6).                     | `GPNAM.fit_ridge` removed                     |      |
| 10   | Batched `sample_contributions` and `BayesNAM(pairs=)` (F7, F11).    | samples of a given generator change           |      |
| 11   | `missing` in `sample_risk_sets` and the surfaces (F6).              | `sample_risk_sets` returns three values       |      |
| 12   | `data.core`; generators in `data.synthetic` only (F15).             | `xainam.data` drops the generators            |      |

Each step adds a regression test that fails without the change, updates the documentation of
section 5, and fills its PR number here.

The compile checks of the previous target (#190) are done.

## 8. Tests and gates

- **State** (step 3): for each row of the table of 3.1, loading into a module with another value
  raises and leaves it unchanged. Loading each registry case into a second instance gives the same
  outputs.
- **Data** (step 4): one parametrized test calls every public function that reads data with an
  unmarked NaN and with an infinite value; one per loss with a target out of its domain.
- **Device** (step 7): the same list of functions, with CPU data and a model on the accelerator.
  CI runners without an accelerator skip it, so it also has to be run locally.
- **Freeze** (step 2): a parameter frozen by `build` is still frozen after `train_gaminet`.
- **Missing values** (steps 9 and 11): the ridge solution is a stationary point of the objective;
  the effects of a surface equal the contributions of the model on a masked input.
- **Sampling** (step 10): the samples do not depend on `batch_size`.

## 9. Decisions for the maintainers

**D1. Should `forward` raise on an unmarked NaN?** It would cover custom loops too.
_Recommended: no. Check at the entry of the tools, where it costs one pass over the data._

**D2. Should the configuration be a buffer, or the extra state of the module?** `get_extra_state`
keeps a readable dictionary, but the check must then be in `_load_from_state_dict`, in a base class.
_Recommended: a buffer. It needs one function and reuses `check_state_buffer`._

**D3. Rename `fit_bins`, `fit_reference`, `num_tasks` and `GPNAM.fit_ridge`?** They work today.
_Recommended: yes, while nothing is published. Moving `fit_ridge` is the least valuable, but it is
where `missing` is added._

**D4. Should categorical features be part of the target?** Only `NATT` knows that a column is
categorical; the other models read its codes as numbers, without an error.
_Recommended: not yet. [data_representation.md](data_representation.md) and
[mixed_features.md](mixed_features.md) are still open; decide them first, then add them here. The
alternative, a feature schema now, changes `TabularData`, most models and every explanation._

**D5. Should `train_gaminet` freeze `bias` and `missing_values` in stage 2?**
_Recommended: no, as its docstring says. Freezing single rows of a parameter needs gradient masks._

**D6. Should survival models predict survival curves?** `CoxLoss` and `TimeNAM` give relative
hazards only. _Recommended: not in this target. It needs its own design._

## 10. Not covered

- CUDA: the device probes ran on MPS.
- `torch.compile` on a GPU, and compiling the losses, the penalties or a whole training step.
- Training cost on large data, not measured. By reading, `ANOVATPNN` builds its reference values at
  every forward pass, `HONAM` of order 2 has 5050 terms with 100 features, and `CoxLoss` is
  quadratic in the batch size.
- `shape_surfaces` evaluates the whole model for each pair.
- Curves of terms of order 3 or more.
- Accuracy on real datasets: the library has synthetic datasets only.

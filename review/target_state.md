# `xainam`: target state and the changes to reach it

`xainam` should be **one additive engine, one rule per concept, and no silent wrong answer**. This
document first defines the properties of the package, then lists what differs on `main` (`90d0baf`),
describes the target design and gives the steps to reach it.

The design is sound and stays: one forward path, terms fixed at construction, explanations that never
use stored statistics, tools that check the capability they need. What remains is where a wrong use
gives a plausible result instead of an error (a `state_dict` that loads and predicts something else,
a NaN that trains the model to NaN), where a data-fitting method does not follow the rules of the
other tools, and where one concept still has several names.

It replaces the previous target state, whose twelve steps were merged between #154 and #168 (see the
history of this file). Breaking changes are accepted, and the future state is more important than the
past one. Items marked **[verified]** were reproduced with probe scripts on `main`, kept outside the
repository; **[reading]** comes from the code or the signatures. The compile probes used `torch`
2.16.0 on CPU. This change only touches this document.

Baseline on `90d0baf` (macOS, CPU and MPS): `pytest tests` 7620 passed, 24 skipped; `ruff check`,
`ty check` and `lint-imports` are clean. So no gate covers any finding below.

## 1. Properties of the package

`xainam` is a PyTorch library of Neural Additive Models (NAM) and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model belongs to the package if it has this form,
is trained in `torch` and returns the contribution of each term.

The table is the target list, built on [design.md](../docs/docs/dev/design.md). **keep** is
unchanged, **tighten** has a stronger statement than today, **new** does not exist today. Each
property has a gate, and a claim without a gate is given one or removed.

| Property                 | Statement                                                                                                                                                                    | Status  | Enforced by                                     |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ----------------------------------------------- |
| NAM-like only            | Every model is an intercept plus explicit learned terms. Generic ML tooling is out of scope; the `is_loss_decreasing` checks of `xainam.testing` are a deliberate exception. | keep    | contract tests                                  |
| PyTorch                  | Models and layers are `nn.Module`; `torch`, `coola` and `rich` are the only required dependencies.                                                                           | keep    | `test_dependencies.py`                          |
| Additive                 | The prediction is the intercept plus the sum of the contributions.                                                                                                           | keep    | contract tests                                  |
| One path                 | Every public way to get the contributions of a model gives the values of `forward`.                                                                                          | keep    | contract tests                                  |
| Fixed structure          | The terms are set at construction, and no two terms have the same features.                                                                                                  | keep    | `test_additive.py`                              |
| Faithful state           | A `state_dict` either loads into a module that computes the same function, or raises.                                                                                        | tighten | `test_state.py`, every registry case            |
| Isolated terms           | In evaluation mode, a contribution depends only on the features of its term.                                                                                                 | keep    | contract tests                                  |
| Missing values           | A missing feature reaches whatever handles it: the block of the term, or the learned contribution of the engine, never both. No parameter is allocated that cannot be used.  | keep    | contract tests                                  |
| No silent NaN            | `fit` and the tools that read data raise on an infinite value, and on a NaN that nothing handles. `forward` does not check.                                                  | new     | `test_capabilities.py`, every public tool       |
| Trainable                | Every model trains with `fit` and each loss that suits its outputs.                                                                                                          | keep    | `test_matrix.py`                                |
| Fully explainable        | Every term of order 1 or 2 can be evaluated, ranked and plotted, including its learned effect when a value is missing.                                                       | keep    | contract tests                                  |
| Zero means no effect     | Regularization and pruning act only on weights. The structural parameters are declared.                                                                                      | keep    | contract tests                                  |
| Original units           | An explanation can be expressed in the units of the raw features; scaling does not have to touch categorical codes.                                                          | keep    | `test_raw_units.py`                             |
| No stale state           | A result is computed from the current parameters and the data it receives.                                                                                                   | keep    | `test_centering.py`, Laplace                    |
| Caller's model           | A function that trains or evaluates a model leaves its modes and the `requires_grad` of its parameters as it found them.                                                     | new     | unit tests of `training`                        |
| Reproducible per device  | Same device, versions and seed give the same result: exactly on CPU, up to the kernels on a GPU.                                                                             | keep    | `test_reproducibility.py`                       |
| Controlled randomness    | All randomness comes from `torch` generators.                                                                                                                                | keep    | `test_reproducibility.py`                       |
| Any device and precision | Runs on any device; every method or function that takes a dataset accepts data on another device than the model. `float32` by default, `float64` on request.                 | tighten | `test_devices.py`, `test_precision.py`          |
| Bounded memory           | Every method or function that reads a dataset to evaluate a model does it in batches.                                                                                        | tighten | `test_bounded_memory.py`                        |
| One contract             | A tool either works on a model, loss or scaler, or raises a `TypeError` naming it and the missing capability.                                                                | keep    | `test_capabilities.py`                          |
| One name per concept     | The same thing has the same name and signature on every module.                                                                                                              | new     | contract tests over `tests/registry.py`         |
| Extensible               | A new model is a new term block or shape module, with one method per concept. It changes no engine, loss, penalty, explanation or trainer.                                   | keep    | `test_extensibility.py`                         |
| Explicit data fitting    | What a module computes from data before training is computed by `initialize`.                                                                                                | tighten | contract tests                                  |
| Portable                 | Models keep the dtype of their inputs, round trip through `state_dict` and can be exported.                                                                                  | keep    | `test_state.py`, `test_export.py`              |
| Compilable               | Every layer, shape module and model compiles with `torch.compile` without a graph break, in training and evaluation modes, and computes what it computes uncompiled.         | new     | `test_compile.py`, every registry case          |
| Typed and strict         | Annotated, `py.typed`, `ty` and `pyright` clean; wrong types, ranges and shapes are rejected. `Any` is not used where a type can say what is needed.                         | keep    | `ci-type-checking`, unit tests                  |
| Light and layered        | Importing a package loads no optional library; a package only imports the packages below it.                                                                                 | keep    | `test_optional_dependencies.py`, `lint-imports` |
| Documented               | Every public name is in the reference with a runnable example; what the docs claim exists.                                                                                   | keep    | `test_documentation.py`, `ci-doctest`           |
| Readable reports         | Results can be shown as `rich` tables through `logging`; no `print`, no logging configuration.                                                                               | keep    | `tests/unit/report`, `ruff` `T20`               |

Not guaranteed, and documented as such:

- **Causality.** A shape function describes the model, not the effect of an intervention.
- **A unique split between a pair and its main effects** trained jointly. Only `ANOVATPNN` and
  `purify` give one.
- **Term isolation in training mode**, for `NODEGAM` during the annealing and for batch
  normalization.
- **Equality across devices, `torch` versions or thread counts**, and exact repeats on a GPU.
- **Inputs.** Unless a model says otherwise, its inputs are scaled to about `[-1, 1]`. A model
  that fits bins, knots or thresholds expects `initialize` before training.
- **Predictions on invalid rows.** `forward` returns NaN for a NaN that nothing handles; checking
  every batch would synchronize the device.
- **Capabilities of the members of an `Ensemble`** that are not about terms: the ensemble has no
  gates and no `sample_contributions`.

## 2. Constraints

1. **Simple and easy to maintain.** A change removes a form or fixes a behaviour; it adds no
   registry or configuration format.
2. **Breaking changes are free.** The version is `0.0.1a0` and nothing is published, so there is no
   deprecation period and no alias.
3. **The engine stays.** `AdditiveModel`, `TermBlock` and the shape modules are the extension points.
4. **`torch` first.** Optional libraries stay lazy.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                       | Status     |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| F1  | **A `state_dict` loads into a module that predicts something else**: `SPAM(geometric_rescaling=)`, `GrandSlamin(hierarchy=, gamma=)`, `DNAMite(gamma=, kernel_size=)`, `NATT(num_heads=)`, and `MinMaxScaler(feature_range=)`. `MinMaxScaler(features=)` is not saved either (**[reading]**). | [verified] |
| F2  | **A NaN that nothing handles is silent.** `fit` on a NaN feature reports a NaN loss and on a NaN target leaves a NaN `bias`, without error. `NODEGAM.initialize` accepts NaN with `missing_values=False`.                                                                                     | [verified] |
| F3  | **Data-fitting methods do not follow the device of the model.** With CPU data and a model on MPS, `initialize` (`SplineNAM`, `DNAMite`, `ANOVATPNN`, `NODEGAM`), `GPNAM.fit_ridge` and `BayesNAM.sample_contributions` raise a `RuntimeError`, while `fit` and every explanation work.        | [verified] |
| F4  | **`train_gaminet` unfreezes parameters that the caller froze**: it ends stage 2 with `requires_grad_(True)` on every parameter of the main blocks.                                                                                                                                            | [verified] |
| F5  | **`BayesNAM.sample_contributions` has no `batch_size`**: it evaluates all the rows at once, `num_samples` times.                                                                                                                                                                              | [reading]  |
| F6  | **"Compute from data before training" has three names**: `initialize` on models and `BaseShapeModule`, `fit_bins` on `BinnedShapeModule`, `fit_reference` on `TensorProductShapeModule`.                                                                                                      | [reading]  |
| F7  | **The number of outputs has a different name on `MultitaskNAM`** (`num_tasks`), though the engine, the losses and `fit` call it `num_outputs`.                                                                                                                                                | [reading]  |
| F8  | **A second training loop lives on a model class.** `GPNAM.fit_ridge` is the only training outside `xainam.training`, with its own data validation and device handling.                                                                                                                        | [reading]  |
| F9  | **`pairs` is missing where the shape module supports it.** `NAM`, `NBM`, `ANOVATPNN`, `GrandSlamin` and `EviNAM` have it; `BayesNAM`, built on the same `MLPShapeModule` as `NAM`, does not.                                                                                                  | [reading]  |
| F10 | **`TransformerBlock.forward` returns `Any`**, against the typing property.                                                                                                                                                                                                                    | [reading]  |
| F11 | **`NBM` with `basis_dropout` cannot be trained compiled with `aot_eager`**: the backward pass raises `view size is not compatible`. The default `inductor` backend works. Writing the `einsum` of `BasisShapeModule.forward` as a product and a sum fixes it.                                 | [verified] |
| F12 | **The compile test is too weak to catch it.** `test_export_compile.py` compiles each registry case with `aot_eager`, in evaluation mode, on one batch size, and allows graph breaks. Training mode, gradients and `inductor` are never compiled.                                              | [verified] |
| F13 | **A compiled `NODEGAM` has wrong gradients in training**: `forward` increments `num_steps` in place, and the compiled backward computes the temperature again from the new value.                                                                                                             | [verified] |

What is already right and must not regress: the single forward path and its one hook, `switch_off`,
the existing checks of terms, cardinalities and classes on load, GAMI-Net building a new model, the
batched evaluation of the explanations, the capability protocols, the layering, the optional
dependencies, and the contract tests over every case of `tests/registry.py`.

## 4. Architecture

The data flow does not change:

```text
features (batch_size, num_features)
  -> blocks            one TermBlock per group of terms; a block may handle NaN itself
  -> missing values    engine, for the other blocks
  -> transform         transform_contributions, identity by default
  -> switch off        engine
  -> term dropout      engine, training only
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions

data -> check and move to the model -> initialize | fit | fit_ridge | explain (batched)
```

### 4.1 One rule for the state (F1)

A module lists the constructor arguments that change what its weights mean and that no tensor shape
reveals. They are saved in the `state_dict` and checked before anything of that module is copied:

```python
class ConfiguredModule(nn.Module):
    _CONFIG: tuple[str, ...] = ()

    def get_extra_state(self):
        return {name: getattr(self, name) for name in self._CONFIG}

    def set_extra_state(self, state):
        pass  # checked before the load, see below

    def _load_from_state_dict(self, state_dict, prefix, *args):
        saved = state_dict.get(prefix + "_extra_state")
        if saved is not None and saved != self.get_extra_state():
            raise RuntimeError(f"built with {self.get_extra_state()}, saved with {saved}")
        super()._load_from_state_dict(state_dict, prefix, *args)
```

- The check is in `_load_from_state_dict`, because `set_extra_state` runs after the buffers of the
  module are already overwritten **[verified]**.
- It lives in `xainam.utils.state` and is used by the modules of F1. A custom block that has such
  an argument uses it too.
- It replaces the three separate load hooks and `check_state_buffer` (terms of `AdditiveModel`,
  cardinalities of `NATT`, classes of `EviNAM`): one mechanism for one rule.
- Only the modules that have something to list inherit it. The terms make `AdditiveModel` one of
  them.
- A failed load can leave other modules of the tree loaded, as today.

Arguments that do not change the function of the loaded weights (`dropout`, `feature_dropout`, the
annealing options of `NODEGAM`) are not listed.

### 4.2 One check of the data (F2, F3)

The model knows what handles a missing feature, so it owns the check:

```python
class AdditiveModel(nn.Module):
    def validate_data(self, features: torch.Tensor) -> None:
        """Raise if the shape is wrong, on an infinite value, or on a NaN that nothing handles."""
```

A feature handles NaN if the model has `missing_values`, or if every term that contains it is in a
block with `handles_missing`. An `Ensemble` handles a feature if all its members do.

- `fit`, `prune_terms`, `train_gaminet`, `initialize`, `fit_ridge` and the public explanations call
  it once, at their entry. The internal batched helpers do not, so that the explanations can still
  evaluate the missing effect of a curve.
- `fit` also requires finite targets and validation data.
- `initialize`, `fit_ridge` and `sample_contributions` move the data to the model, as
  `compute_contributions_in_batches` does. The results are on the device of the data.

### 4.3 One name per concept (F6, F7, F8)

```python
# Every module that learns something from data before training:
def initialize(self, values: torch.Tensor, *, generator: torch.Generator | None = None) -> None: ...
```

- `fit_bins` and `fit_reference` become `initialize`. `BaseShapeModule.initialize` takes the
  `generator` that `FeatureTerms` receives, so it is no longer dropped on the way.
- `MultitaskNAM(num_features, num_outputs=...)`; `num_tasks` is removed.
- `GPNAM.fit_ridge(data, target)` becomes `xainam.training.fit_ridge(model, features, target)`.
  It needs a capability `HasLinearFeatures` (`compute_features`), which `GPNAM` has. It keeps the
  requirement of finite data: the closed form does not learn missing contributions.

### 4.4 Small fixes (F4, F5, F9, F10)

- `train_gaminet` records the `requires_grad` of each parameter of the main blocks and restores it.
- `sample_contributions(input, *, num_samples, generator, batch_size)`. A sample is one draw of the
  weights applied to all the rows, so the state of the generator is restored for each batch of a
  sample. The values do not depend on `batch_size`.
- `BayesNAM(pairs=...)`, built as `NAM` builds its pairs.
- `TransformerBlock.forward` returns `torch.Tensor | tuple[torch.Tensor, torch.Tensor]`.

### 4.5 Compilation is part of the contract (F11, F12, F13)

The compile tests move to `tests/integration/modules/test_compile.py` and run on every case of
`tests/registry.py`, so a new layer or model is covered by its registry entry.

| Check                | Backend                    | Passes when                                                                                                               |
| -------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| No graph break       | `aot_eager`, `fullgraph`   | The module compiles, and gives the uncompiled outputs in evaluation mode.                                                 |
| Batch sizes          | counting backend           | Four batch sizes need at most two graphs: `torch.compile` specializes on the first one, then makes the dimension dynamic. |
| Training runs        | `aot_eager` and `inductor` | A forward and a backward pass run with dropout and sampling on.                                                           |
| Training values      | `aot_eager` and `inductor` | With dropout and sampling off, outputs and gradients match the uncompiled ones.                                           |
| Real code generation | `inductor`                 | Outputs match in evaluation mode.                                                                                         |

- Values are compared with a tolerance, and not with dropout or sampling on.
- A layer without parameter gets an input that requires a gradient.
- A case that cannot pass is listed in the test with its reason, not skipped silently.
- `BasisShapeModule.forward` replaces its `einsum` (F11).
- `NODEGAM` assigns a new `num_steps` tensor instead of incrementing it in place (F13).

### What is deliberately not proposed

- **A model configuration or factory** to rebuild a model from a file. The constructor call plus a
  checked `state_dict` is enough; 4.1 checks, it does not build.
- **A check in `forward`.** It would synchronize the device at every batch.
- **Merging the models into one configurable class**, or a helper to shorten their constructors.
  The named constructors are short, readable and documented one by one.
- **`pairs` on `SplineNAM`, `GPNAM` and `DNAMite`.** Their shape modules take one feature; a
  two-dimensional one is a new method, not an API gap.
- **Term parameters for `NATT`.** Its numerical features have their own subnetworks, but the
  categorical term has none, so `GroupLassoPenalty` would act on a part of the model only. It keeps
  raising.
- **A scikit-learn style estimator, or categorical encoding.** Both are generic ML tooling.
- **More options in `fit`** (optimizer, clipping, schedulers). The models are regular modules, so a
  user who needs them writes the loop.
- **Calling `initialize` inside `fit`.** A second call to `fit` would move the bins of a trained
  model.
- **A new approach to missing features.** The options are reviewed in
  [missing_values.md](missing_values.md).

## 5. Public API after the change

```python
from xainam.training import fit_ridge  # replaces GPNAM.fit_ridge
from xainam.utils.capabilities import HasLinearFeatures  # new
from xainam.utils.state import ConfiguredModule  # replaces check_state_buffer

AdditiveModel.validate_data(features)  # new
BayesNAM(..., pairs=()).sample_contributions(..., batch_size=4096)
MultitaskNAM(num_features, num_outputs=...)
BinnedShapeModule.initialize, TensorProductShapeModule.initialize
```

Removed: `GPNAM.fit_ridge`, `MultitaskNAM(num_tasks=)`, `fit_bins`, `fit_reference`,
`check_state_buffer`.

`xainam.testing` is unchanged.

## 6. What the changes affect in the repository

| Area                                       | Change                                                                                                       |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `docs/docs/uguide/`                        | models (`fit_ridge`, `num_outputs`, `BayesNAM` pairs, missing values), training (errors on NaN, ridge)       |
| `docs/docs/dev/`                           | `design.md` takes the property table of section 1; `architecture.md` for `_CONFIG` and `validate_data`       |
| `docs/docs/models/`, `docs/docs/refs/`     | the pages of `GPNAM`, `MultitaskNAM`, `BayesNAM`; the new names                                              |
| `tests/registry.py` and the contract tests | a changed-argument variant per configured module; NaN and device cases for every method that takes a dataset |

## 7. Evidence: prototypes

Throw-away scripts, kept outside the repository.

| Proposal                                                                 | Result                                                                                                                                                                                                             |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `_CONFIG` saved as extra state, checked in `_load_from_state_dict` (4.1) | Survives `torch.save` / `torch.load` with `weights_only`. Another value raises before the module is changed; the same value loads. In a `Sequential`, a sibling loaded first stays loaded.                         |
| Move the data to the model before `initialize` (4.2)                     | `SplineNAM`, `DNAMite`, `ANOVATPNN` and `NODEGAM` on MPS initialize from CPU data once it is moved.                                                                                                                |
| Compile with `fullgraph=True` (4.5)                                      | All 62 registry cases compile under `aot_eager` and match in evaluation mode. All match under `inductor` too, with graph breaks allowed.                                                                           |
| Four batch sizes (4.5)                                                   | All 62 cases need at most two graphs.                                                                                                                                                                              |
| Training, dropout and sampling off (4.5)                                 | `aot_eager`: two `NODEGAM` cases differ slightly. `inductor`: four `NODEGAM` cases, `BayesNAM` (two) and `VariationalGroupedLinear` differ by up to 1.7e-3, relative to the largest value. The cause is not known. |
| `einsum` replaced in `BasisShapeModule` (F11)                            | `NBM` with `basis_dropout` trains under both backends.                                                                                                                                                             |

Not prototyped: `validate_data`, `fit_ridge` as a function, the renames, the batched
`sample_contributions` and the `BayesNAM` pairs.

## 8. Changes to reach the target state

One pull request per step, each releasable. Steps 1 to 4 and 10 fix
behaviour, and step 10 is best done first, so that it guards the others. Steps 2 and 5 are stacked,
since both edit the shape modules, and so are steps 6 and 7 (`BayesNAM`).

| Step | Change                                                                                                  | Breaking                                                | PR  |
| ---- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | --- |
| 1    | **Checked state (F1).** `ConfiguredModule`, used by the modules of F1 and by the three existing checks. | old `state_dict`s of the configured modules do not load |     |
| 2    | **Data checks and devices (F2, F3).** `validate_data`, data moved to the model.                         | NaN and infinite data raise                             |     |
| 3    | **`train_gaminet` restores `requires_grad` (F4).**                                                      | frozen parameters stay frozen                           |     |
| 4    | **`TransformerBlock` return type (F10).**                                                               | no                                                      |     |
| 5    | **`initialize` everywhere (F6).**                                                                       | `fit_bins`, `fit_reference` removed                     |     |
| 6    | **Batched `sample_contributions` (F5).**                                                                | no                                                      |     |
| 7    | **`BayesNAM(pairs=)` (F9).**                                                                            | no                                                      |     |
| 8    | **`MultitaskNAM(num_outputs=)` (F7).**                                                                  | `num_tasks` removed                                     |     |
| 9    | **`training.fit_ridge` (F8).**                                                                          | `GPNAM.fit_ridge` removed                               |     |
| 10   | **Compile checks (F11-F13).** `test_compile.py` and the two fixes.                                       | no                                                      | #190|

Each step adds a regression test that fails without the change, updates the documentation of
section 6 that it affects, and fills its PR number here.

## 9. Tests and gates

- **State** (step 1): for each configured module and each listed argument, loading into a module
  with another value raises and leaves it unchanged; the same value gives the same predictions.
  A registry-wide test loads each case into a second instance and compares the outputs.
- **Data** (step 2): one parametrized test calls every public function and method that takes a
  dataset with a NaN on a model that does not handle it, with an infinite value, and, in
  `test_devices.py`, with CPU data and a model on the accelerator.
- **Freeze** (step 3): a parameter frozen by `build` is still frozen after `train_gaminet`.
- **Sampling** (step 6): the samples do not depend on `batch_size`.
- **Compilation** (step 10): the checks of 4.5. The `NBM` training and `NODEGAM` gradient tests fail without
  the fixes.

## 10. Decisions for the maintainers

**D1. Should `forward` raise on a NaN that nothing handles?**
It would cover custom loops too.
_Recommended: no. Check at the entry of the tools, where it costs one pass over the data._

**D2. Should the constructor arguments be checked on load, or only documented?**
Checking adds a key to the `state_dict` of the configured modules.
_Recommended: check. A silent change of the predictions is the worst failure a saved model can have,
and it replaces three special cases by one._

**D3. Rename the public `fit_bins`, `fit_reference`, `num_tasks` and `GPNAM.fit_ridge`?**
They work today.
_Recommended: yes, while nothing is published. Step 9 is the least valuable one and can be dropped._

**D4. Should `train_gaminet` freeze everything that belongs to the main effects in stage 2?**
It freezes the main blocks, while `bias` and `missing_values` keep training, as its docstring says.
_Recommended: keep. Freezing single rows of a parameter needs gradient masks._

**D5. Should survival models predict survival curves?**
`CoxLoss` and `TimeNAM` give relative hazards only; there is no baseline hazard.
_Recommended: not in this target. It is a new feature and needs its own design._

**D6. Should the `inductor` checks run in the integration tests of every pull request?**
They generate real code, so they are the slow ones: the evaluation check of the 62 cases took about
90 s, and each `aot_eager` check about 15 s. The `inductor` training checks were not timed.
_Recommended: yes, `inductor` is what users run. Move them to the nightly run if they slow CI down._

## 11. Not covered

- CUDA: the device probes ran on MPS.
- `torch.compile` on a GPU, and compiling the losses, the penalties or a whole training step.
- The cause of the small gradient differences of compiled `NODEGAM` and variational layers. Step 10
  has to explain them before it sets a tolerance.
- Training cost on large data. From the shapes alone (**[reading]**), `ANOVATPNN` with all the pairs
  of 100 features builds about 1.2 GB of reference values per forward pass with its defaults,
  `HONAM` of order 2 has 5050 terms with 100 features, and `CoxLoss` is quadratic in the batch size.
- `shape_surfaces` evaluates the whole model for each pair, so its cost grows with the square of the
  number of pairs.
- Curves of terms of order 3 or more (`HONAM`, the categorical term of `NATT` with three features
  or more).
- The accuracy gap on California Housing (its benchmark was removed with the `xaidata`
  dependency).

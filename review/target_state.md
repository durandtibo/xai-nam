# `xainam`: target state and the changes to reach it

`xainam` should be **one additive engine, one rule per concept, and tools that either work or say why
they do not**. This document first defines the properties of the package, then lists what differs on
`main` (`11f71a8`), describes the target design and gives the steps to reach it.

The engine is sound and stays: one forward path, terms fixed at construction, explanations that never
use stored statistics. What remains is at its edges. Some public combinations do not work
(`TimeNAM` cannot be trained with `fit`), and one concept often has several forms (four methods for
"the parameters of a term", three ways to turn a prediction into a mean).

It replaces the previous target state, whose ten steps were merged between #120 and #131 (see the
history of this file). Breaking changes are accepted, and the future state is more important than
the past one. Items marked **[verified]** were reproduced with probe scripts on `main`, kept outside
the repository; **[reading]** comes from the code. This change only touches this document.

Baseline on `11f71a8`: `pytest tests` 6987 passed, 2 skipped; `ruff check`, `ty check` and
`lint-imports` are clean. So no gate covers any finding below.

## 1. Properties of the package

`xainam` is a PyTorch library of Neural Additive Models (NAM) and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model belongs to the package if it has this form,
is trained in `torch` and returns the contribution of each term.

The table is the target list, built on [design.md](../docs/docs/dev/design.md). **keep** is
unchanged, **tighten** has a stronger statement, **new** does not exist today. Each property has a
gate, and a claim without a gate is given one or removed.

| Property                 | Statement                                                                                                                                                                    | Status  | Enforced by                                     |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ----------------------------------------------- |
| NAM-like only            | Every model is an intercept plus explicit learned terms. Generic ML tooling is out of scope; the `is_loss_decreasing` checks of `xainam.testing` are a deliberate exception. | keep    | contract tests                                  |
| PyTorch                  | Models and layers are `nn.Module`; `torch`, `coola` and `rich` are the only required dependencies.                                                                           | keep    | `test_dependencies.py`                          |
| Additive                 | The prediction is the intercept plus the sum of the contributions.                                                                                                           | keep    | contract tests                                  |
| One path                 | Every public way to get the contributions of a model gives the values of `forward`.                                                                                          | keep    | contract tests                                  |
| Fixed structure          | The terms are set at construction. A `state_dict` only loads into a model that reads it the same way: same terms, categories and outputs.                                    | tighten | `test_state.py`                                 |
| Isolated terms           | In evaluation mode, a contribution depends only on the features of its term.                                                                                                 | keep    | contract tests                                  |
| Missing values           | A missing feature reaches whatever handles it: the block of the term, or the learned contribution of the engine, never both. No parameter is allocated that cannot be used.  | new     | contract tests                                  |
| Trainable                | Every model trains with `fit` and each loss that suits its outputs.                                                                                                          | new     | a matrix test of models and losses              |
| Fully explainable        | Every term of order 1 or 2 can be evaluated, ranked and plotted, including its learned effect when a value is missing.                                                       | tighten | contract tests                                  |
| Zero means no effect     | Regularization and pruning act only on weights. Intercepts, knots, scales, gates, tokens and normalization parameters are structural.                                        | tighten | contract tests over all models                  |
| Original units           | An explanation can be expressed in the units of the raw features; scaling does not have to touch categorical codes.                                                          | tighten | `test_raw_units.py`                             |
| No stale state           | A result is computed from the current parameters and the data it receives.                                                                                                   | keep    | `test_centering.py`, Laplace                    |
| Reproducible per device  | Same device, versions and seed give the same result: exactly on CPU, up to the kernels on a GPU.                                                                             | keep    | `test_reproducibility.py`                       |
| Controlled randomness    | All randomness comes from `torch` generators.                                                                                                                                | keep    | `test_reproducibility.py`                       |
| Any device and precision | Runs on any device; a tool accepts data on another device than the model, as `fit` does. `float32` by default, `float64` on request.                                         | tighten | `test_devices.py`, `test_precision.py`          |
| Bounded memory           | A tool that takes a dataset evaluates it in batches.                                                                                                                         | keep    | `test_bounded_memory.py`                        |
| One contract             | A tool either works on a model, loss or scaler, or raises a `TypeError` naming it and the missing capability.                                                                | tighten | `test_capabilities.py`, every public tool       |
| Extensible               | A new model is a new term block or shape module, with one method per concept. It changes no engine, loss, penalty, explanation or trainer.                                   | tighten | `test_extensibility.py`                         |
| Explicit data fitting    | What a model computes from data before training is computed by `initialize`.                                                                                                 | keep    | contract tests                                  |
| Portable                 | Models keep the dtype of their inputs, round trip through `state_dict` and can be exported.                                                                                  | keep    | `test_state.py`, `test_export_compile.py`       |
| Typed and strict         | Annotated, `py.typed`, `ty` and `pyright` clean; wrong types, ranges and shapes are rejected.                                                                                | keep    | `ci-type-checking`, unit tests                  |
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
- **Capabilities of the members of an `Ensemble`** that are not about terms: the ensemble has no
  gates and no `sample_contributions`.

## 2. Constraints

1. **Simple and easy to maintain.** A change removes a form or fixes a behaviour; it adds no layer,
   registry or configuration format.
2. **Breaking changes are free.** The version is `0.0.1a0` and nothing is published, so there is no
   deprecation period and no alias.
3. **The engine stays.** `AdditiveModel`, `TermBlock` and the shape modules are the extension points.
4. **`torch` first.** Optional libraries stay lazy.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                                                                                 | Status     |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| F1  | **`TimeNAM` cannot be trained with `fit`.** `fit` shuffles rows, and `CoxTimeLoss` needs whole risk-set groups in each batch, so it raises. It only works with `shuffle=False` and a `batch_size` that is a multiple of the group size.                                 | [verified] |
| F2  | **A missing category erases the categorical term of `NATT`** with `missing_values=True`: the engine replaces the whole term by its constant, so the other categories have no effect. The docstring says a NaN has the embedding of the unknown category.                | [verified] |
| F3  | **`DNAMite(missing_values=True)` allocates a parameter that is never used** (zero gradient): the block handles NaN itself. It is still listed by `term_parameters`.                                                                                                     | [verified] |
| F4  | **`WeightDecayPenalty` penalizes what is not a weight**: the batch normalization scales and shifts of `NBM`, and the layer normalizations and `[cls]` token of `NATT`.                                                                                                  | [verified] |
| F5  | **A `state_dict` loads into a model that reads it differently**: `NATT` with cardinalities `{1: 3, 2: 5}` into `{1: 5, 2: 3}` (other predictions), and a 4-class `EviNAM` into a regression one.                                                                        | [verified] |
| F6  | **Tools do not check their model.** `feature_importance` and `shape_curves` on a `nn.Linear` raise `AttributeError`, not the `TypeError` of the contract. `fit` does too.                                                                                               | [verified] |
| F7  | **`fit` accepts data on another device than the model, the explanations do not**: after training on MPS with CPU data, `feature_importance` raises a `RuntimeError`.                                                                                                    | [verified] |
| F8  | **`MinMaxScaler` scales categorical codes**, which `NATT` then reads: raw codes `0, 1, 2, 3` are read as `4, 4, 0, 1` (4 is "unknown"). The only way out is to scale the columns by hand, and then the scaler cannot report raw units.                                  | [verified] |
| F9  | **The learned effect of a missing value is invisible** in `shape_curves`, the plots and the reports. Only `local_contributions` shows it, for given rows.                                                                                                               | [reading]  |
| F10 | **"The parameters of a term" has four forms**: `BaseShapeModule.term_parameters` (a list), `term_parameter_rows` (pairs), `TermBlock.term_parameters` (pairs) and `AdditiveModel.compute_term_parameters` (pairs). A custom shape module has to know which to override. | [reading]  |
| F11 | **"The mean prediction" has three forms**: `compute_mean` (distributional), `compute_probabilities` (evidential classification) and `compute_residuals` (five copies). `MSELoss` and `BCEWithLogitsLoss` give no way to get it.                                         | [reading]  |
| F12 | **`num_outputs` of a loss is set and never read.** A model with the wrong number of outputs fails at the first batch, or trains on a wrong meaning (a 4-class `EviNAM` with `EvidentialRegressionLoss`).                                                                | [reading]  |
| F13 | **Nine models repeat a `shape_module` property** that only returns the module of the first block: with pairs, the pair module is not reachable through it, and for `NATT` without numerical feature it is `None`.                                                       | [reading]  |
| F14 | **Small leftovers**: the `sklearn` extra of the package is only used by `benchmarks/`, which is not shipped; `concurvity` only calls `mean_absolute_correlation`; `resolve_pairs` tests `isinstance(pairs, str)` twice; `PurifiedModel` assigns `active` twice.         | [reading]  |

What is already right and must not regress: the single forward path and its one hook,
`switch_off`, the term check of the `state_dict`, GAMI-Net building a new model, batched evaluation,
the capability protocols, the layering, the optional dependencies and the contract tests over every
case of `tests/registry.py`.

## 4. Architecture

```text
features (batch_size, num_features)
  -> blocks            one TermBlock per group of terms; a block may handle NaN itself
  -> missing values    engine, for the other blocks
  -> transform         transform_contributions, identity by default
  -> switch off        engine
  -> term dropout      engine, training only
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions

data (num_samples, ...) -> loss.split_batches -> fit -> explain (batched, on the model device)
```

### 4.1 One method per concept (F10, F13)

`term_parameters` has one signature at every level, and `term_parameter_rows` and
`compute_term_parameters` are removed:

```python
def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pairs of a weight and the index of the term of each of its rows."""
```

The base shape module returns every non-structural parameter with `arange(num_terms)`;
`MultitaskShapeModule` overrides it. The block forwards it and the model adds the offsets. A model
that has none for a good reason (`NATT`) still returns an empty list.

The `shape_module` properties, `_get_shape_module` and `_get_block` are removed. `model.blocks` is
the way to a module, and it works for every block: `model.blocks[1].shape_module` for the pairs.

### 4.2 The loss owns its batches and its mean (F1, F11, F12)

```python
class BaseLoss(nn.Module, ABC):
    num_outputs: int | None = None

    def split_batches(
        self, target: torch.Tensor, batch_size: int, *, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, ...]:
        """The row indices of each batch. ``generator=None`` with ``shuffle=False``."""
```

- The default splits a permutation of the rows. `CoxTimeLoss` permutes the **groups** and never
  splits one. `fit` only calls this method, so it has no survival-specific code.
- Every likelihood loss has `compute_mean(prediction)`: the identity for `MSELoss`, the sigmoid for
  `BCEWithLogitsLoss`, the expected probabilities for the evidential classification. It replaces
  `compute_residuals` and `compute_probabilities`, and the capability `HasResiduals` becomes
  `HasMean`. `train_gaminet` computes `target - loss.compute_mean(prediction)`. The survival losses
  have no mean, as today.
- `fit` raises if `loss.num_outputs` is set and differs from `model.num_outputs`.

### 4.3 Missing values have one owner (F2, F3)

- `_CategoricalTerms.handles_missing` is `True`: a missing category is the unknown category.
- The engine lists a row of `missing_values` in `term_parameters` only for the terms that it
  replaces.
- `DNAMite` loses its `missing_values` argument, which has no effect.

### 4.4 Parameters and state (F4, F5)

- `collect_structural_parameters` also returns the parameters of the `torch` normalization layers
  (`BatchNorm`, `LayerNorm`), and `_CategoricalTerms` declares `cls_token`.
- What changes how a `state_dict` is read is saved in it and checked like the terms: the
  cardinalities of `NATT` and the number of classes of `EviNAM`. Hyperparameters that only change
  the function (`hierarchy`, `gamma`, `geometric_rescaling`) stay the job of the constructor call.

### 4.5 Tools (F6 to F9)

- Every public tool that takes a model calls `require_capability(model, HasTerms)` first, and `fit`
  does too.
- `compute_contributions_in_batches` and `compute_mean_contributions` move each batch to the device
  of the model and return the result on the device of the data. Every explanation goes through them,
  so no tool changes.
- `MinMaxScaler(num_features, features=...)` scales only the given columns and leaves the others, in
  both directions.
- `ShapeCurve` gets `missing: torch.Tensor | None`, the centered contribution of the term when the
  feature is missing, or `None` if the model does not handle it. The plots and reports show it.

### What is deliberately not proposed

- **A model configuration or factory** to rebuild a model from a file. The constructor call plus a
  checked `state_dict` is enough.
- **A scikit-learn style estimator, or categorical encoding.** Both are generic ML tooling.
- **More options in `fit`** (optimizer, clipping, schedulers). The models are regular modules, so a
  user who needs them writes the loop.
- **Calling `initialize` inside `fit`.** A second call to `fit` would move the bins of a trained
  model.
- **Merging the models into one configurable class.** The named constructors are cheap, readable
  and documented one by one.
- **A new approach to missing features.** The options are reviewed in
  [missing_values.md](missing_values.md).

## 5. Public API after the change

```python
from xainam.losses import BaseLoss  # + split_batches; compute_mean on likelihood losses
from xainam.data import MinMaxScaler  # + features=
from xainam.explain import ShapeCurve  # + missing
from xainam.utils.capabilities import HasMean  # replaces HasResiduals
from xainam.metrics import concurvity  # the only name of the measure
```

Removed: `compute_residuals`, `compute_probabilities`, `term_parameter_rows`,
`compute_term_parameters`, the `shape_module` properties, `DNAMite(missing_values=...)`,
`mean_absolute_correlation`, `check_sklearn`, `is_sklearn_available` and the `sklearn` extra.
`scikit-learn` moves to a dependency group for `benchmarks/`.

## 6. What the changes affect in the repository

| Area                                                      | Change                                                                                                           |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `docs/docs/uguide/`                                       | training (`split_batches`, `compute_mean`), data (`features=`), explain (missing effect), models (custom blocks) |
| `docs/docs/dev/`                                          | `design.md` takes the property table of section 1; `architecture.md` for the single `term_parameters`            |
| `docs/docs/get_started.md`, `README.md`, `pyproject.toml` | the `sklearn` extra                                                                                              |
| `tests/registry.py` and the contract tests                | a `NATT` and a `DNAMite` case with NaN; the matrix of models and losses                                          |

## 7. Evidence: prototypes

Throw-away scripts patched the current code from outside.

| Proposal                                                                  | Result                                                                                                                  |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| The loss permutes the groups (`CoxTimeLoss`, 3 controls, `batch_size=10`) | 125 training steps without error. The data are random, so this shows that groups stay whole, not that the model learns. |
| `_CategoricalTerms.handles_missing = True`                                | With one category missing, the term again depends on the other one (on `main` both rows give the constant).             |
| Normalization parameters as structural (`NBM`)                            | Only the coefficients and the linear layers of the basis are left to weight decay.                                      |
| Move each batch to the model device (MPS, CPU data)                       | Same values as on CPU (maximum difference 0.0 on this small `NAM`), returned on the CPU.                                |

Not prototyped: the single `term_parameters`, `compute_mean` in `train_gaminet`, the new
`state_dict` checks, `MinMaxScaler(features=...)` and `ShapeCurve.missing`.

## 8. Changes to reach the target state

One pull request per step. Steps 1 to 5 fix behaviour and are independent. Steps 6 and 7 are stacked,
since both edit the losses.

| Step | Change                                                            | Breaking                                                             | PR   |
| ---- | ----------------------------------------------------------------- | -------------------------------------------------------------------- | ---- |
| 1    | **Whole groups in a batch (F1).** `split_batches`, used by `fit`. | no                                                                   | #154 |
| 2    | **One owner of missing values (F2, F3).**                         | `NATT` outputs with NaN; `DNAMite` argument removed                  | #155 |
| 3    | **Structural normalization parameters and token (F4).**           | penalty values                                                       | #156 |
| 4    | **Checked state (F5).**                                           | old `NATT` and `EviNAM` `state_dict`s do not load                    | #157 |
| 5    | **Tools check their model and follow its device (F6, F7).**       | error types                                                          |      |
| 6    | **Check the outputs of the model against the loss (F12).**        | mismatches raise earlier                                             |      |
| 7    | **`compute_mean` (F11).**                                         | `compute_residuals`, `compute_probabilities`, `HasResiduals` removed |      |
| 8    | **One `term_parameters` (F10).**                                  | custom shape modules and blocks                                      |      |
| 9    | **Remove the `shape_module` accessors (F13).**                    | properties removed                                                   |      |
| 10   | **Partial scaling (F8).**                                         | no                                                                   |      |
| 11   | **Missing effect in curves, plots and reports (F9).**             | `ShapeCurve` has a new field                                         |      |
| 12   | **Leftovers (F14).**                                              | the `sklearn` extra and helpers, `mean_absolute_correlation`         |      |

Each step adds a regression test that fails without the change, updates the documentation of
section 6 that it affects, and fills its PR number here.

## 9. Tests and gates

- **Models and losses** (step 1, 6): an integration test trains every registry model with `fit` for
  one epoch with each loss that suits its number of outputs, `TimeNAM` with `CoxTimeLoss` and
  shuffling included.
- **Missing values** (step 2): for every model with NaN support, changing an observed feature of a
  term with a missing one changes the output only if the block handles NaN; every parameter listed
  by `term_parameters` gets a gradient on suitable data.
- **Weights** (step 3, 8): for every model, `WeightDecayPenalty` leaves the structural parameters
  without gradient.
- **State** (step 4): loading into a model with other cardinalities or classes raises.
- **Tools** (step 5): one parametrized test calls every public function of `explain`, `plot`,
  `report` and `training` with a non-additive model, and, in `test_devices.py`, with CPU data and a
  model on the accelerator.

## 10. Decisions for the maintainers

**D1. Should the batches belong to the loss?**
The alternative is a `groups=` argument of `fit`, which the caller has to get right.
_Recommended: the loss. It already defines what a group is._

**D2. Keep `DNAMite(missing_values=...)` as an ignored argument for uniformity?**
_Recommended: no. An argument without effect is a silent surprise._

**D3. Should `train_gaminet` freeze everything that belongs to the main effects in stage 2?**
It freezes the main blocks, while `bias` and `missing_values` keep training **[verified]**.
Freezing single rows of a parameter needs gradient masks.
_Recommended: no, say so in its docstring (with step 2)._

**D4. Should survival models predict survival curves?**
`CoxLoss` and `TimeNAM` give relative hazards only; there is no baseline hazard.
_Recommended: not in this target. It is a new feature and needs its own design._

## 11. Not covered

- CUDA: the device probes ran on MPS.
- Training cost on large data. From the shapes alone (**[reading]**), `ANOVATPNN` with all the pairs
  of 100 features builds about 1.2 GB of reference values per forward pass with its defaults, and
  `CoxLoss` is quadratic in the batch size.
- `shape_surfaces` evaluates the whole model for each pair, so its cost grows with the square of the
  number of pairs.
- Curves of terms of order 3 or more (`HONAM`, the categorical term of `NATT` with three features
  or more).
- The accuracy gap on California Housing noted in [benchmarks/](../benchmarks/README.md).

# `xainam`: target state and the changes to reach it

`xainam` should be **one engine with one path from the features to the contributions, terms that are
fixed when a model is built, and tools that never have to guess what a tensor or a parameter
means**. This document defines the properties of the package, lists what differs on `main`
(`dbab441`) and gives the steps to close the gap. Breaking changes are accepted, and the future
state is more important than the past one. It replaces the previous target state, whose steps were
done in #95 to #110 (see the history of this file).

Items marked **[verified]** were reproduced with probe scripts run on `main`, on CPU, kept outside
the repository; **[reading]** comes from the code. Nothing in `src`, `tests` or `docs` is changed by
this document.

Baseline on `main`: `pytest tests` 6146 passed, 3 skipped; `ruff check`, `ty check`, `pyright` and
`lint-imports` are clean. So every finding below is a gap that no gate covers today.

## 1. Properties of the package

`xainam` is a PyTorch library of Neural Additive Models (NAM) and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model belongs to the package if it has this form,
is trained in `torch` and returns the contribution of each term.

The properties of [design.md](../docs/docs/dev/design.md) stay. The table below is the target list:
**keep** is unchanged, **tighten** has a stronger statement or gate, **new** does not exist today.
Each property has a gate, and a claim without a gate is given one or removed.

| #   | Property                 | Statement                                                                                                     | Status  | Gate                                             |
| --- | ------------------------ | ------------------------------------------------------------------------------------------------------------- | ------- | ------------------------------------------------ |
| P1  | NAM-like only            | Every model is an intercept plus explicit learned terms, whose contributions are returned.                    | keep    | contract tests                                   |
| P2  | PyTorch                  | Models and layers are `nn.Module`; `torch`, `coola` and `rich` are the only required dependencies.            | keep    | `test_dependencies.py`                           |
| P3  | Additive                 | The prediction is the intercept plus the sum of the contributions.                                            | keep    | contract tests                                   |
| P4  | One path                 | Every public way to get the contributions of a model gives the values of `forward`.                           | new     | contract tests, all methods, after `switch_off`  |
| P5  | Isolated terms           | In evaluation mode, the contribution of a term depends only on the features of the term.                      | tighten | contract tests, including purified models on NaN |
| P6  | Fixed structure          | The terms of a model are set at construction. A `state_dict` only loads into a model with the same terms.     | new     | `test_state.py`                                  |
| P7  | Fully explainable        | Every term of order 1 or 2 of every model can be evaluated, ranked and plotted.                               | keep    | contract tests                                   |
| P8  | Original units           | An explanation can be expressed in the units of the raw features.                                             | keep    | `test_raw_units.py`                              |
| P9  | No stale state           | A result is computed from the current parameters and the data it receives, or the call raises.                | tighten | `test_centering.py`, Laplace                     |
| P10 | Zero means no effect     | Regularization and pruning only act on parameters whose value zero switches a term off.                       | new     | a contract test over all models and penalties    |
| P11 | No silent wrong result   | An input, a layer or a block that a tool cannot handle raises; it is not ignored or counted as zero.          | new     | contract and unit tests                          |
| P12 | Reproducible per device  | Same device, versions and seed give the same result: exactly on CPU, up to the kernels on a GPU.              | keep    | `test_reproducibility.py`                        |
| P13 | Controlled randomness    | All randomness comes from `torch` generators; drawing outside `forward` and construction takes a `generator`. | keep    | `test_reproducibility.py`, unit tests            |
| P14 | Any device and precision | Runs on any device; `float32` by default, `float64` on request.                                               | keep    | `test_devices.py`, `test_precision.py`           |
| P15 | Bounded memory           | A tool that takes a dataset evaluates it in batches, so memory does not grow with the number of rows.         | new     | unit tests of the batched helper                 |
| P16 | One contract             | A tool either works on a model or raises a `TypeError` naming the model and the missing capability.           | keep    | `test_capabilities.py`                           |
| P17 | Extensible               | A new model is a new term block or shape module. It changes no engine, loss, penalty, explanation or trainer. | tighten | `test_extensibility.py`, including GAMI-Net      |
| P18 | Explicit data fitting    | What a model computes from data before training is computed by `initialize`.                                  | keep    | contract tests                                   |
| P19 | Portable                 | Models keep the dtype of their inputs, round trip through `state_dict` and can be exported.                   | keep    | `test_state.py`, `test_export_compile.py`        |
| P20 | Typed and strict         | Annotated, `py.typed`, `ty` and `pyright` clean; wrong types, ranges and shapes are rejected.                 | keep    | `ci-type-checking`, unit tests                   |
| P21 | Light and layered        | Importing a package loads no optional library; a package only imports the packages below it.                  | keep    | `test_optional_dependencies.py`, `lint-imports`  |
| P22 | Documented               | Every public name is in the reference with a runnable example; what the docs claim exists.                    | keep    | `test_documentation.py`, `ci-doctest`            |
| P23 | Readable reports         | Results can be shown as `rich` tables through `logging`; no `print`, no logging configuration.                | keep    | `tests/unit/report`, `ruff` `T20`                |

### Not guaranteed

- **Causality.** A shape function describes the model, not the effect of an intervention.
- **A unique split between a pair and its main effects** trained jointly. Only `ANOVATPNN` and
  `purify` give one.
- **Term isolation in training mode**, for `NODEGAM` during the annealing and for batch
  normalization.
- **Equality across devices, `torch` versions or thread counts**, and exact repeats on a GPU.
- **Inputs.** Unless a model says otherwise, its inputs are scaled to about `[-1, 1]`.
- **Missing values without `missing_values=True`.** A NaN then gives a NaN prediction (or an
  arbitrary one, depending on the shape module); inputs are not checked in `forward`.

## 2. What differs today

### Contributions and structure

| #   | Finding                                                                                                                                                                                                             | Breaks   | Evidence       |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | -------------- |
| F1  | `compute_contributions` is public and differs from `forward`: it has the values before missing values and `switch_off`.                                                                                             | P4       | **[verified]** |
| F2  | `Ensemble.member_contributions` does not apply the `switch_off` of the ensemble: its mean differs from `forward` (by 0.076 on a switched-off term).                                                                 | P4       | **[verified]** |
| F3  | `load_state_dict` of `NAM(pairs=[(0, 1)])` into `NAM(pairs=[(0, 2)])` reports success. The pair network is then applied to the wrong features.                                                                      | P6       | **[verified]** |
| F4  | A model changed by `append_block` (so the output of `train_gaminet`) does not load into a model built by its constructor.                                                                                           | P6       | **[verified]** |
| F5  | `append_block` breaks `GrandSlamin` (`forward` raises, the gates keep their size) and `NATT` (`categorical_importance` raises), leaves `ANOVATPNN.pairs` empty, and adds a block in training mode to an eval model. | P6, P17  | **[verified]** |
| F6  | `purify` moves mass into the main effect of a missing feature: on a row with a NaN, the term of the NaN feature goes from 0 to 0.049.                                                                               | P5       | **[verified]** |
| F7  | A block that is not a `TermBlock` fails with `'Linear' object has no attribute 'terms'`; a shape module with the wrong number of outputs is only rejected by `forward`.                                             | P11, P20 | **[verified]** |

### Parameters, losses and uncertainty

| #   | Finding                                                                                                                                                                                                                                                                                                                                                   | Breaks | Evidence       |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | -------------- |
| F8  | `SplineShapeModule.term_parameters` includes learnable knots, so group lasso shrinks the knot **locations** towards zero: one proximal step moved `[-1, ..., 1]` to `[-0.76, ..., 0.76]`. `GaussianPriorPenalty` and `LaplaceApproximation` use the same list; `TensorProductShapeModule` should be checked for its locations and scales (**[reading]**). | P10    | **[verified]** |
| F9  | `WeightDecayPenalty` excludes only the parameter named `bias`: in an `Ensemble` the intercept of each member is decayed. Knots, thresholds and gates are decayed too (**[reading]**).                                                                                                                                                                     | P10    | **[verified]** |
| F10 | `KLDivergencePenalty` is accepted by any model that has a module with `kl_divergence`, but only sums `VariationalGroupedLinear`: a custom variational layer gets a penalty of 0.                                                                                                                                                                          | P11    | **[verified]** |
| F11 | `CoxTimeLoss` relies on the order of the rows of `sample_risk_sets`: shuffled rows give another value (0.720 instead of 0.692), with no error.                                                                                                                                                                                                            | P11    | **[verified]** |
| F12 | `LaplaceApproximation` keeps a reference to the live model. After further training, `variance` mixes the old curvature with the new parameters (0.15 became 1.35 after tripling them).                                                                                                                                                                    | P9     | **[verified]** |
| F13 | `NODEGAM.initialize` accepts NaN features, and the model then predicts NaN for every row.                                                                                                                                                                                                                                                                 | P11    | **[verified]** |

### Explanations and maintenance

| #   | Finding                                                                                                                                                                                                                | Breaks         | Evidence                                                                         |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------------------------------------- |
| F14 | `local_contributions` returns an `AdditiveOutput` whose `prediction` is not `intercept + sum of contributions` (-0.73 against -0.15), and does not return the baseline that would explain the gap.                     | P3             | **[verified]**                                                                   |
| F15 | The explanation tools evaluate the whole dataset in one pass, several times for some of them. For 100,000 rows and 30 features, one hidden layer of 64 units alone is 768 MB.                                          | P15            | **[reading]** (size computed, not measured)                                      |
| F16 | `pairs` has no single meaning: the default is `()` for `NAM` and `NBM`, `"all"` for `GrandSlamin` and `None` (all) for `ANOVATPNN`, which also stores its own `pairs` attribute.                                       | maintenance    | **[reading]**                                                                    |
| F17 | `GrandSlamin` and `EviNAM` subclass `NAM`, and `EviNAM` overrides `compute_contributions`, so inheritance is a second extension point. `train_gaminet` only builds `NAM`, and picks the class by the type of the loss. | P17            | **[reading]**                                                                    |
| F18 | Two terms on the same features are allowed (with `append_block`): curves, importances and penalties then see two half-functions.                                                                                       | interpretation | **[verified]** that `shape_curves` returns two curves; the rest is **[reading]** |

### Already right, must not regress

The additive engine and its `TermBlock` blocks, the capability protocols with one error message,
`switch_off` with stored constants, `initialize` for data-dependent setup, the one-contribution-per-
term output, the layering, optional dependencies, and the contract tests over every model of
`tests/registry.py`. `is_loss_decreasing` stays in the public testing API.

## 3. Target design

```text
features (batch_size, num_features)
  -> blocks            one TermBlock per group of terms: the only extension point for terms
  -> missing values    engine, unless the block handles them
  -> transform         one hook of the model, identity by default (EviNAM, GrandSlamin)
  -> switch off        engine
  -> term dropout      engine, training only
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions
```

### 3.1 One path (F1, F2, F14)

```python
class AdditiveModel(nn.Module):
    def forward(self, input: torch.Tensor) -> AdditiveOutput: ...

    def transform_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        return contributions  # the only hook of a model
```

- `compute_contributions` becomes private. `compute_missing_contributions` stays private too.
  `forward(x).contributions` is the only public way.
- `EviNAM` and `GrandSlamin` implement `transform_contributions` and nothing else of the pipeline.
- `Ensemble` applies its own switch-off in `member_contributions`, so the mean of the members is the
  contribution of the ensemble.
- `local_contributions` returns `LocalExplanation(baseline, contributions, prediction)`, with
  `prediction == baseline + contributions.sum(1)`.

### 3.2 Terms are fixed (F3 to F7, F16 to F18)

- Remove `append_block`. All blocks are passed to the constructor, which checks their type, their
  number of outputs and that no term appears twice.
- The `state_dict` stores the term membership (a boolean `(num_terms, num_features)` matrix), and
  loading it into a model with other terms raises.
- `pairs` is a keyword of the constructor everywhere, a sequence of pairs or `"all"`, default `()`.
  `None` is removed. `ANOVATPNN` and `GrandSlamin` keep `"all"` as their default, since their
  method needs the pairs. The `pairs` property is derived from the terms, in the base class.
- GAMI-Net stage 2 builds a new model and copies stage 1, instead of growing the first one:

```python
def train_gaminet(
    build: Callable[[list[tuple[int, int]]], AdditiveModel], ..., num_pairs: int
) -> AdditiveModel:
    main = build([])          # fit and prune the main effects
    full = build(pairs)       # pairs chosen on the residuals of main
    copy_terms(main, full)    # parameters, active mask and constants of the shared terms
```

`train_gaminet(lambda pairs: NBM(10, pairs=pairs), ...)` then works for any model with `pairs`, with
no test on the type of the loss. `copy_terms` needs to know which rows of the parameters belong to
which term, which the blocks know.

### 3.3 Parameters have a role (F8, F9)

Two rules, both declared by the module that owns the parameter:

- `term_parameters()` only returns **weights**: parameters whose value zero makes the term zero.
  Group lasso, the Gaussian prior and the Laplace approximation use it, so knots, locations and
  scales are out without any change in the penalties.
- A module lists its other parameters with `structural_parameters()` (intercept, knots, locations,
  scales, thresholds, gates, task weights). `WeightDecayPenalty` collects them over
  `model.modules()` and excludes them, which also covers nested intercepts. No match on the name.

`LaplaceApproximation` today rejects a model with a trainable parameter outside
`term_parameters()` (other than `bias`). It has to accept the structural parameters too and treat
them as fixed at their trained value, which its docstring must say. Otherwise splines with
learnable knots would lose the approximation.

### 3.4 No silent wrong result (F6, F10 to F13)

- `KLDivergencePenalty` sums every module that has `kl_divergence`, which is what its capability
  checks.
- `sample_risk_sets` returns `(rows, target)`, where `target` holds the group and the case flag of
  each row. `CoxTimeLoss` groups by the target, so the order of the rows no longer matters, and it
  raises if a group is incomplete. Training loops then treat it like the other losses.
- `LaplaceApproximation` copies the model in `fit` (`copy.deepcopy`). It describes the fitted
  model, and says so; further training cannot change its results.
- `purify` moves nothing to the main effect of a missing feature. The correction of the other
  feature still applies: without it, a main effect would depend on whether the other feature is
  missing.
- `NODEGAM.initialize` ignores the NaN values feature by feature.

### 3.5 Bounded memory (F15)

One public helper in `xainam.explain`, used by every tool that takes data:

```python
def compute_contributions_in_batches(
    model: nn.Module, data: torch.Tensor, *, batch_size: int = 4096
) -> torch.Tensor: ...
```

It runs in evaluation mode without gradients and restores the mode. The tools that take `data` gain
a keyword `batch_size`. `compute_mean_contributions` only needs a running sum. A tool that needs
both the contributions and their means computes them once. `purify` and the pattern GAM use it too.

### What is deliberately not proposed

- **A model configuration or a factory to rebuild a model from a file.** The constructor call plus
  the checked `state_dict` is enough, and a configuration format is a second API to maintain.
- **Feature names, types or scalers inside the models.** The explanations keep `feature_names=` and
  `scaler=`; a preprocessing pipeline in the model would be generic ML tooling (P1).
- **Splitting `AdditiveModel` or merging the models into one configurable class.** The models differ
  in their shape functions, which is what the blocks already express.
- **A new approach to missing features.** The options are reviewed in
  [PR #118](https://github.com/durandtibo/xai-nam/pull/118); the engine keeps one learned
  contribution per term until that is decided.

## 4. Prototype evidence

A throw-away prototype monkeypatched or recombined the current code, on the models of
`tests/registry.py`:

| Proposal                                             | Result                                                                                                                                 |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| The pipeline of section 3, written as one function   | Equal to `forward` (maximum difference 0.0) on 79 cases, with and without missing values, one term switched off.                       |
| Evaluation in batches of 7 rows                      | Equal to one pass up to 1.2e-7 on the 40 models.                                                                                       |
| GAMI-Net stage 2 as a new model, for `NAM` and `NBM` | Loading the main block of stage 1 and copying the intercept, mask and constants gives identical main effects.                          |
| `purify` without correction on missing rows          | The NaN row has the contributions of the original model (not tested: the effect on the purification statistics of data with many NaN). |

Not prototyped: the check of the terms in the `state_dict`, `transform_contributions` in the real
classes, the parameter roles and the new `CoxTimeLoss` target.

## 5. Steps

One pull request per step, in this order. The first three are bug fixes with no design change.

| Step | Change                                                                                                      | Findings         | Breaking                                     | PR   |
| ---- | ----------------------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------- | ---- |
| 1    | Weights only in `term_parameters`; `structural_parameters` for weight decay; a test of P10 over all models. | F8, F9           | penalty values and trained splines change    | #120 |
| 2    | `purify` on missing rows, `KLDivergencePenalty`, `NODEGAM.initialize`, `member_contributions`.              | F2, F6, F10, F13 | outputs change                               | #122 |
| 3    | `LaplaceApproximation` copies the model.                                                                    | F12              | results no longer follow further training    | #123 |
| 4    | `transform_contributions`; private `compute_contributions`; `EviNAM` and `GrandSlamin` use the hook.        | F1, F17          | `compute_contributions` removed              | #125 |
| 5    | GAMI-Net builds a new model (`copy_terms`, `build` argument).                                               | F17              | signature of `train_gaminet`                 | #126 |
| 6    | Remove `append_block`; checks in the constructor; one `pairs` convention.                                   | F5, F7, F16, F18 | `append_block` removed, `pairs=None` removed | #127 |
| 7    | Terms in the `state_dict`.                                                                                  | F3, F4           | old `state_dict`s do not load                | #128 |
| 8    | `sample_risk_sets` and `CoxTimeLoss` target.                                                                | F11              | both signatures                              | #129 |
| 9    | Batched evaluation in the explanation tools.                                                                | F15              | new keyword only                             | #130 |
| 10   | `LocalExplanation`.                                                                                         | F14              | return type of `local_contributions`         |      |

Step 5 comes before step 6, since GAMI-Net is the only user of `append_block` in `src`. Steps 1 to 3
and 8 to 10 are independent of the others.

Each step adds a regression test that fails without the change, updates
[design.md](../docs/docs/dev/design.md), [architecture.md](../docs/docs/dev/architecture.md) and the
guides it affects, and adds the gate of the property it delivers to the contract tests, so that
every model of the registry is covered. `tests/unit/models/test_additive.py` uses `append_block`
and changes in step 6.

## 6. Decisions to take

| #   | Question                                               | Recommendation                                                                                                                      |
| --- | ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| D1  | Remove `append_block`, or keep it and make it safe?    | Remove. Keeping it means every model with per-term state (gates, categorical layout, reference buffers) must support being resized. |
| D2  | Laplace: copy the model, or raise once it has changed? | Copy. It is one line, at the cost of the memory of one model. Raising needs a snapshot of the parameters anyway.                    |
| D3  | Old `state_dict`s after step 7                         | Do not support them. The version is `0.0.1a0` and nothing is released.                                                              |
| D4  | Should `forward` reject NaN without `missing_values`?  | No. The check costs a device synchronization per batch and breaks export. It stays in the list of what is not guaranteed.           |

## 7. Not covered

- CUDA and MPS: every probe ran on CPU.
- The cost and the numerics of training on large data; `CoxLoss` builds a risk matrix quadratic in
  the batch size (**[reading]**), which its docstring should state.
- Surfaces for terms of order 3 or more, including the categorical term of `NATT`, which
  `shape_curves` and `purify` do not handle.
- The accuracy gap on California Housing noted in the previous target state.
- A `fit` / `predict` wrapper and categorical preprocessing, which stay out of scope.

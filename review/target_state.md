# `xainam`: target state and the changes to reach it

This document defines the properties of `xainam`, compares them with `main`, and proposes the state
to reach. The previous target made the model hold its scaling and made most mistakes raise. This one
closes what is left: **a model is fitted once and predicts in one call, a tool is told the task
instead of assuming it, and the properties hold on large values and large datasets too.**

It was written from the whole of `src/xainam` at `23c9a86`, where the unit and integration tests
pass (9306 passed, 2 skipped, on macOS with `torch` 2.16.0). Claims are marked:

- **[verified]**: reproduced by a script on macOS and CPU.
- **[reading]**: from reading the code only.

It replaces the previous target state, whose nine steps are merged (#218 to #227). Nothing in `src`,
`tests` or `docs` is changed by this document.

## 1. Properties of the package

`xainam` is a PyTorch library of Neural Additive Models and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

These are the properties the package should have. They extend
[design.md](../docs/docs/dev/design.md), which describes what is claimed today. **keep**: holds and
has a gate. **tighten**: claimed, but holds only in part. **new**: not claimed yet.

### 1.1 Model

| Property             | Statement                                                                                                  | Status        | Enforced by                        |
| -------------------- | ---------------------------------------------------------------------------------------------------------- | ------------- | ---------------------------------- |
| NAM-like only        | Every model is the sum above, fitted by the model itself. No post-hoc explainer of a black box.            | keep          | Every model is an `AdditiveModel`. |
| PyTorch              | Layers, shape modules, models, losses and penalties are `nn.Module` subclasses that work in a user's loop. | keep          | Contract tests.                    |
| Additive             | `prediction = intercept + contributions.sum(dim=1)`, `(batch_size, num_terms, num_outputs)`.               | keep          | Contract tests.                    |
| One path             | One `forward`, in `AdditiveModel`. A model is a list of blocks and at most one hook.                       | keep          | Contract tests.                    |
| Fixed structure      | The terms are set at construction.                                                                         | keep          | No API mutates the terms.          |
| Fitted once          | What depends on the data is set once, by `initialize`. It never changes under a trained model.             | tighten (F2)  | State and training tests.          |
| Predicts in one call | A model predicts a dataset in evaluation mode, in batches, whatever its current mode.                      | new (F4)      | Contract tests.                    |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                                   | keep          | Isolation tests.                   |
| Fully explainable    | Every term of order 1 or 2 can be evaluated, ranked and plotted, with its uncertainty if the model has it. | tighten (F11) | Explanation tests.                 |
| Zero means no effect | A term whose penalized parameters are all zero contributes a constant.                                     | keep          | Contract tests.                    |

### 1.2 Data

| Property           | Statement                                                                                                  | Status       | Enforced by                        |
| ------------------ | ---------------------------------------------------------------------------------------------------------- | ------------ | ---------------------------------- |
| Raw features       | A model takes features in their raw units, whatever their offset, up to the precision of the given tensor. | tighten (F1) | Scaling tests with a large offset. |
| Typed features     | Features are floating point. Another dtype raises.                                                         | keep         | Wrong input tests.                 |
| Missing values     | The `bool` mask `missing` is the only source of missingness, and every tool that takes features takes it.  | keep         | `test_missing_values.py`.          |
| No silent bad data | A function that reads data rejects an unmarked NaN, an infinite value and a bad target.                    | tighten (F8) | `test_bad_data.py`.                |

### 1.3 Training and execution

| Property              | Statement                                                                                                  | Status       | Enforced by                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------ |
| Fail before work      | A bad argument raises before any training.                                                                 | new (F3)     | Unit tests of the trainers.                |
| Stated task           | A tool that depends on the task is given the loss. No default assumes a regression.                        | new (F5)     | Argument tests.                            |
| No silent failure     | A training that diverges raises. A default never makes a training useless.                                 | tighten (F6) | Training tests.                            |
| Bounded memory        | Training and evaluation use memory that grows at most linearly with the rows.                              | tighten (F7) | `test_bounded_memory.py`, with the losses. |
| Controlled randomness | A function that draws outside `forward` and construction takes a `generator`, and passes it on.            | tighten (F9) | Reproducibility tests.                     |
| Faithful state        | A `state_dict` holds everything the prediction needs, and loads only into a module that computes the same. | keep         | `test_state.py`.                           |
| One device rule       | A function that takes data moves the data to the model, never the model to the data.                       | keep         | `test_device_rule.py`.                     |
| Caller's model        | A tool restores the modes it changes and leaves `requires_grad` as it found it.                            | keep         | Unit tests of the tools.                   |
| Compilable, portable  | `torch.compile` with `fullgraph`, `state_dict` round trip and `torch.export`.                              | keep         | `test_compile.py`, `test_export.py`.       |

### 1.4 Code and documentation

| Property             | Statement                                                                            | Status        | Enforced by                                      |
| -------------------- | ------------------------------------------------------------------------------------ | ------------- | ------------------------------------------------ |
| One contract         | A tool either works on an object or raises a `TypeError` that names what is missing. | tighten (F10) | `test_capabilities.py`.                          |
| One way              | One implementation per concern.                                                      | tighten (F12) | Review.                                          |
| One name per concept | The same thing has the same name and signature on every object.                      | keep          | Review.                                          |
| Extensible           | A new variant is a subclass of one base class or of one block.                       | keep          | `test_extensibility.py`.                         |
| Light and layered    | Required: `torch`, `coola`, `rich`. Optional libraries are imported lazily.          | keep          | `test_optional_dependencies.py`, `lint-imports`. |
| Typed, documented    | Type hints everywhere; public objects have docstrings with runnable examples.        | keep          | `ty`, doctests, strict documentation build.      |

**Not guaranteed**, and documented as such:

- Causality: contributions show how the model uses its inputs.
- A unique split between pairs and main effects. `purify` picks one, under an independent reference.
- Term isolation in training (annealing of `NODEGAM`, batch normalization).
- Equality across devices, or exact repeats on GPU.
- Robustness of the scaling to outliers: it is a minimum and a maximum.
- A check of the values in `forward`: an unmarked NaN propagates, and a masked value is ignored even
  if it is not a NaN, which the tools reject **[verified]**.

## 2. Constraints

1. **Simple and easy to maintain.** One engine, one way to do each thing. A change that adds a second
   way removes the first. No new base class or protocol is added by this target.
2. **Breaking changes are fine.** No alias and no deprecation period. The future state matters more
   than the past one.
3. **Decisions already taken stand**: `MinMaxScaler` and `MissingIndicatorImputer` are kept,
   features are numerical for now, and `is_loss_decreasing` stays public.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Status     |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| F1  | **A large offset is lost before the scaling.** The tools cast the features to the dtype of the model, then the model subtracts the minimum. For a `float64` feature in `[1.7e9, 1.7e9 + 100]` (seconds since 1970) and a `float32` model, only 2 distinct values are left after the cast: `fit` ends with a loss of 0.211 (variance of the target 0.504), against 0.000036 on the shifted feature. `to_tensors` always returns `float32`, and loses them earlier. | [verified] |
| F2  | **`initialize` can be called on a trained model.** It silently refits the scaling, bins, knots or thresholds: a second call changed the predictions of a fitted `NAM` by up to 1.8. `fit` is safe, as it calls it only once.                                                                                                                                                                                                                                      | [verified] |
| F3  | **Arguments are checked after a training.** `train_gaminet` with a bad `heredity`, `tolerance` or `batch_size` raises only after the main effects are fitted. `fit` with validation features of the wrong width initializes the model and trains one epoch, then raises.                                                                                                                                                                                          | [verified] |
| F4  | **There is no way to just predict.** `fit` gives the model back in the mode it had, training by default for a new model, so `model(x)` keeps dropout: with `dropout=0.5`, two calls differ by up to 1.2. A user writes the evaluation mode, `no_grad`, batches and device moves, and the library itself computes `intercept + contributions.sum(dim=1)` in three places.                                                                                          | [verified] |
| F5  | **The task is said in three ways, two with a silent default.** `pattern_gam` takes `task="regression"`, `LaplaceApproximation` takes `likelihood="gaussian"`, `train_gaminet` takes the loss. On a classifier trained with `BCEWithLogitsLoss`, the two defaults run without a word and describe a regression.                                                                                                                                                    | [verified] |
| F6  | **A prior penalty with its default weight removes the model.** `BayesNAM` with `KLDivergencePenalty()` ends at a mean squared error of 1.855 for a target of variance 1.857; with `weight=1/N` it is 0.73, without penalty 0.67. The docstring asks for `1/N`, the default is 1. `GaussianPriorPenalty` has the same default **[reading]**.                                                                                                                       | [verified] |
| F7  | **The survival tools are quadratic.** `CoxLoss` builds a `(rows, rows)` matrix: 20,000 rows take 3.1 s and a matrix of 1.6 GB. `fit` evaluates the validation loss on all the rows at once. `sample_risk_sets` builds an `(events, rows)` matrix **[reading]**.                                                                                                                                                                                                   | [verified] |
| F8  | **`to_tensors` lets bad targets through.** A null target becomes a NaN that `missing` does not mark, and an infinite target is kept. `fit` rejects both later, but a user loop may not.                                                                                                                                                                                                                                                                           | [verified] |
| F9  | **`fit(generator=...)` does not reach `initialize`.** `NODEGAM` draws its thresholds there: with the same initial weights and the same generator, two global seeds give predictions that differ by 0.28.                                                                                                                                                                                                                                                          | [verified] |
| F10 | **Models that cannot be used fail late or in silence.** `fit` on a `PurifiedModel` raises `element 0 of tensors does not require grad`; its `initialize` does nothing **[reading]**. `Ensemble` accepts an `EviNAM` classifier of 4 classes together with an `EviNAM` regression, whose 4 outputs mean something else.                                                                                                                                            | [verified] |
| F11 | **Uncertainty does not reach the explanations.** `Ensemble`, `BayesNAM` and `LaplaceApproximation` each give it in their own form (`member_contributions`, `sample_contributions`, `contribution_variance`), and `shape_curves`, `shape_surfaces` and the plots use none.                                                                                                                                                                                         | [reading]  |
| F12 | **Some code is written several times.** `next(b for b in self._blocks() if isinstance(b, X))` in seven classes, the check of `feature_names` in three functions, the single output check in two tools, the message about missing values in two places, and `check_state_buffer`, public with one private caller.                                                                                                                                                  | [reading]  |

What is already right and must not regress: the single forward path, the blocks, the missing mask,
the scaling in the model, the one state check, the device rule, the layering and the contract tests
over `tests/registry.py`.

## 4. Architecture

```text
(features, missing)        raw units, floating point, any offset
  -> check                 once, at the entry of the tool
  -> move                  to the device of the model, dtype unchanged        (F1)
  -> scale                 in the dtype of the features, then cast to the model
  -> blocks                one TermBlock per group of terms
  -> missing, transform, switch off, term dropout
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions          model.predict       (F4)
mean       = loss.compute_mean(prediction)                 the loss is the task (F5)
```

### 4.1 Scaling in the precision of the features (F1)

The model is the only place that knows the offset, so the cast to its dtype happens after the
subtraction:

- `compute_contributions`, `compute_mean_contributions`, `switch_off`, `initialize`, `fit`,
  `fit_ridge` and `predict` move the features to the device of the model, without changing their
  dtype.
- `MinMaxScaler` keeps its minimum as two `float32` buffers (the rounded value and the remainder) and
  its range, and computes `((x - data_min) - data_min_residual) * (high - low) / data_range + low` in
  the dtype of `x`. No buffer is `float64`, so a model still moves to a device without it.
- `forward` scales, then casts to the dtype of the model, so `float64` features work on a `float32`
  model.
- `to_tensors` takes `dtype=torch.float32`; with `torch.float64`, large integers and doubles are kept.

A `float32` tensor with a large offset has already lost its precision. The guide says so.

### 4.2 Fitted once (F2, F9, F10)

- `initialize` raises a `RuntimeError` if the model is initialized. A new fit is a new model.
  `PurifiedModel` and an `Ensemble` of initialized members are initialized, so they raise too, and the
  no-op override of `PurifiedModel` is removed.
- `fit` passes its `generator` to `initialize`.
- `fit` raises a `TypeError` for a model with no trainable parameter.
- `copy_terms` keeps the scaling of the target when the source is not initialized.
- `Ensemble` rejects members that read their outputs differently (`num_classes` of `EviNAM`).

### 4.3 Fail before work (F3)

`train_gaminet` checks `heredity`, `clarity_weight`, `tolerance` and `batch_size` before its first
`fit`. `fit` and `train_gaminet` check the shape of the validation features against the model before
`initialize`.

### 4.4 Predict, and the loss as the task (F4, F5)

```python
model.predict(features, *, batch_size=4096, missing=None)  # (rows, num_outputs), link scale

mean = loss.compute_mean(model.predict(features))

pattern_gam(model, features, target, *, loss, batch_size=4096, missing=None)
LaplaceApproximation(model, *, loss, prior_precision=1.0, noise_std=1.0)
```

`predict` runs in evaluation mode without gradients, restores the mode, and returns on the device of
the features. It returns the link scale: the model does not know its link, the loss does.
`pattern_gam` and `LaplaceApproximation` accept `MSELoss` and `BCEWithLogitsLoss`, and raise a
`TypeError` for another loss. The `task` and `likelihood` arguments are removed.

### 4.5 Defaults that cannot ruin a training (F6)

`weight` has no default in `KLDivergencePenalty` and `GaussianPriorPenalty`: the right value depends
on the number of rows, which the user knows. The other penalties keep theirs.

### 4.6 Linear memory for survival (F7)

The risk set of a row is a suffix of the rows sorted by time:

- `CoxLoss` sorts, takes `torch.logcumsumexp`, and reads the value at the last row of each tie. Same
  Breslow loss and gradient, without the matrix (section 7).
- `sample_risk_sets` draws an index in the suffix of each case and skips the case itself. Same
  distribution, another random stream.

### 4.7 One sampling method for uncertainty (F11)

```python
sample_contributions(input, num_samples, *, generator=None, missing=None, batch_size=4096)
# (num_samples, rows, num_terms, num_outputs): BayesNAM today, LaplaceApproximation new
ensemble.member_contributions(input, missing=...)  # the same shape, one sample per member

shape_curves(model, features, *, samples=None, ...)  # fills ShapeCurve.std
shape_surfaces(model, features, *, samples=None, ...)  # fills ShapeSurface.std
```

`samples` is a function of the grid that returns samples of the contributions, for example
`ensemble.member_contributions`. Each sample is centered by its own mean over the data before the
standard deviation is taken: two members that differ by a constant in a term agree on its shape.
`LaplaceApproximation` draws the weights once per sample, from the posterior that
`contribution_variance` uses. The plots draw a band when `std` is set.

### 4.8 One place for each concern (F12)

`AdditiveModel._find_block(cls)` replaces the seven lookups, one validator checks `feature_names`,
`check_state_buffer` is folded into the hook of `save_config`, and `local_contributions`,
`pattern_gam` and `train_gaminet` use `predict`.

### What is deliberately not proposed

- **NaN instead of the mask.** It would remove `missing=` from most signatures, the largest
  simplification available, but a NaN produced by a bug would be read as missing (D1).
- **`model.fit`, a scikit-learn estimator, or an optimizer argument of `fit`.** The models are regular
  modules.
- **A model that stores its loss**, to return means from `predict`. It adds state and a second way to
  say the task.
- **Merging the models into one configurable class.** The named constructors are short.
- **Sample weights, more metrics, hyperparameter search**: features, not gaps in the properties.

## 5. Public API after the change

| Today                                                  | Target                                                |
| ------------------------------------------------------ | ----------------------------------------------------- |
| `model.eval()`, `no_grad`, batches, `model(x)`         | `model.predict(features)`                             |
| `pattern_gam(..., task="regression")`                  | `pattern_gam(..., loss=MSELoss())`, required          |
| `LaplaceApproximation(..., likelihood="gaussian")`     | `LaplaceApproximation(..., loss=MSELoss())`, required |
| `KLDivergencePenalty()`, `GaussianPriorPenalty()`      | `weight` required                                     |
| second `initialize`                                    | raises `RuntimeError`                                 |
| `to_tensors(...)`: `float32`, null or infinite target  | `dtype=`, a bad target raises                         |
| `MinMaxScaler` buffers `data_min`, `data_max`          | minimum in two parts and the range                    |
| none                                                   | `LaplaceApproximation.sample_contributions`           |
| `shape_curves`, `shape_surfaces`                       | `samples=`, `std` in the results                      |
| `check_state_buffer`, `PurifiedModel.initialize` no-op | removed                                               |

The `state_dict`s saved before the change of the scaler do not load. This is stated in the release
notes; there is no converter.

## 6. What the changes affect in the repository

| Area                                 | Change                                                              |
| ------------------------------------ | ------------------------------------------------------------------- |
| `docs/docs/uguide/`                  | `predict`, large offsets, the loss in the explanations, uncertainty |
| `docs/docs/dev/design.md`            | The new and tightened properties of section 1, each with its gate   |
| `docs/docs/dev/architecture.md`      | Where the features are cast, `predict`                              |
| `README.md`, `examples/`, docstrings | `predict` instead of the manual evaluation                          |
| `tests/registry.py`, contract tests  | A case with `float64` features on a `float32` model                 |

## 7. Evidence: prototypes

Throw-away scripts, kept outside the repository. **[verified]**

| Proposal                         | On `main`                  | Prototype                                                                                                                                                                      |
| -------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Scaling in input precision (4.1) | `fit`: loss 0.211 (F1)     | A `NAM` whose scaler keeps the minimum in two `float32` buffers, fed the same `float64` feature: loss 0.000012 after 400 steps of a manual Adam loop (not `fit`, which casts). |
| Sorted `CoxLoss` (4.6)           | 20,000 rows: 3.1 s, 1.6 GB | 3 ms. On 2,000 rows with ties, in `float64`, the loss and the gradient differ from `main` by less than 1e-15.                                                                  |

Not prototyped: `predict`, the guard of `initialize`, the sampling of the risk sets, the sampling of
`LaplaceApproximation`, the `std` of the curves, and the compilation and export of the new scaler.
The last one gates step 7.

## 8. Changes to reach the target state

One branch and pull request per step, each releasable. Steps 1 to 6 are independent and small. Steps
7 to 10 edit the same modules and are stacked in this order.

| Step | Change                                                                                            | Breaking                     | PR   |
| ---- | ------------------------------------------------------------------------------------------------- | ---------------------------- | ---- |
| 1    | `initialize` raises on an initialized model; `fit` passes `generator` (F2, F9).                   | a second call raises         | #229 |
| 2    | Trainers check their arguments first; `fit` and `Ensemble` reject what they cannot use (F3, F10). | new errors                   | #230 |
| 3    | The prior penalties require `weight` (F6).                                                        | signature                    | #231 |
| 4    | Linear memory for `CoxLoss` and `sample_risk_sets` (F7).                                          | other random draws           | #232 |
| 5    | `to_tensors` rejects bad targets and takes `dtype` (F8).                                          | bad targets raise            | #233 |
| 6    | One place for each concern (F12).                                                                 | `check_state_buffer` removed | #234 |
| 7    | Scale in the precision of the features (F1).                                                      | other `state_dict`           | #235 |
| 8    | `AdditiveModel.predict`, used by the tools (F4).                                                  | no                           | #237 |
| 9    | The explanations take the loss (F5).                                                              | signatures                   | #238 |
| 10   | One sampling method, `std` in the curves, surfaces and plots (F11).                               | no                           |      |

Each step adds a regression test that fails without the change, updates the documentation of section
6, and fills its PR number here.

## 9. Tests and gates

Unit tests mirror the source tree and follow `CLAUDE.md`. Each behaviour tested with a patch also has
a real integration test.

- **Fitted once** (step 1): a second `initialize` raises and leaves the predictions unchanged; two
  fits from the same weights and generator are equal under two global seeds.
- **Fail before work** (step 2): each bad argument raises and `fit` was not called; the model is not
  initialized after a bad validation set.
- **Penalties** (step 3): a missing `weight` raises.
- **Survival** (step 4): `CoxLoss` equals the matrix formula on tied times, for the value and the
  gradient; 100,000 rows in `test_bounded_memory.py`.
- **Data** (step 5): null, NaN and infinite targets raise; a large integer survives in `float64`.
- **Offset** (step 7): training on `x + 1.7e9` in `float64` recovers the shape as on `x`, on a CPU
  and on the accelerator of the machine; `test_compile.py` and `test_export.py` pass.
- **Predict** (step 8): contract test over `tests/registry.py`: equal to `forward` in evaluation
  mode, in any mode of the model, with the mode restored.
- **Task** (step 9): a loss that is not supported raises a `TypeError`.
- **Uncertainty** (step 10): equal members give a zero `std`, and so do members that differ by a
  constant per term; the Laplace samples have the variance of `contribution_variance`.

## 10. Decisions for the maintainers

**D1. Keep the explicit `missing` mask?** _Recommended: yes._ A model built with `missing_values=True`
could read NaN as missing and drop `missing`, `val_missing` and `features_missing` from the API. That
removes much code, but a `0 / 0` upstream would then be predicted as a missing value, against "a
mistake raises". Revisit if the mask proves to be `isnan(features)` at every call site of real users.

**D2. Should `forward` raise on a model that is not initialized?** _Recommended: no._ A loop written
by the user that skips `initialize` learns a constant on raw features (loss 0.494 for a variance of
0.496, against 0.00025 with it **[verified]**). The check would be a branch on a buffer in `forward`,
which breaks `fullgraph` and export. The guide on custom loops says to call `initialize` first.

**D3. Should the model store `feature_names`?** A matrix with its columns in another order is
predicted without an error. _Recommended: not now._ It touches every constructor, and the tensor API
has no names to compare with.

**D4. Require `weight` for the prior penalties, or compute it?** _Recommended: require it._ Passing
the number of rows from `fit` to the penalties changes the contract of every penalty for two of them.

**D5. Survival curves and a concordance index?** _Recommended: not in this target._ `CoxLoss` and
`TimeNAM` give relative hazards only; a baseline hazard needs its own design.

## 11. Not covered

- Categorical features. [data_representation.md](data_representation.md) and
  [mixed_features.md](mixed_features.md) stay the place where they are discussed.
- CUDA and MPS: the probes ran on CPU.
- Training cost on large data: `ANOVATPNN` builds its reference values at every forward pass and
  `HONAM` of order 2 has 5,050 terms with 100 features **[reading]**.
- Saving a `LaplaceApproximation`, which is not a module.
- Curves of terms of order 3 or more.
- Accuracy on real datasets: the library has synthetic datasets only.

## Appendix: effect on the size of the package

`src/xainam` has about 16,800 lines, more than half of them docstrings. Steps 4 and 6 should remove
a little code. Steps 8 and 10 add one method on the model, one on `LaplaceApproximation` and one
field on two results. The net effect was not measured.

# `xainam`: target state and the changes to reach it

This document defines the properties of `xainam`, compares them with `main`, and proposes the state
to reach. The aim is that **a fitted model is the whole predictor, and that a mistake raises**: the
model takes features in their raw units, one `state_dict` holds everything the prediction needs, and
no path returns a wrong result without an error.

It was written from the whole of `src/xainam` at `c3aeb65`, where the unit and integration tests
pass (8811 passed, 2 skipped, on macOS with `torch` 2.16.0; the CI of this commit had not finished).
Claims are marked:

- **[verified]**: reproduced by a script on macOS and CPU.
- **[reading]**: from reading the code only.

It replaces the previous target state, whose twelve steps are merged (#204 to #215). Nothing in
`src`, `tests` or `docs` is changed by this document.

## Constraints

1. **NAM-like models only.** Every model is `g(E[y | x]) = intercept + sum_S f_S(x_S)`, fitted by
   the model itself. No post-hoc explainer of a black box.
2. **Simple and easy to maintain.** One engine, one extension point, one way to do each thing. A
   feature that adds a second way replaces the first.
3. **Breaking changes are fine.** A change is judged by the state it leads to, so renamed or removed
   names get no alias.
4. **`torch` first.** Required: `torch`, `coola`, `rich`. Optional and imported lazily:
   `matplotlib`, `polars`.

## 1. Properties

These are the properties of the package. They extend
[design.md](../docs/docs/dev/design.md), which describes what holds today. **keep**: holds and has a
gate. **tighten**: holds in part (the finding says where not). **new**: does not hold yet.

### 1.1 Model

| Property             | Statement                                                                                                             | Status | Enforced by                                          |
| -------------------- | --------------------------------------------------------------------------------------------------------------------- | ------ | ---------------------------------------------------- |
| NAM-like only        | See constraint 1.                                                                                                     | keep   | Every model is an `AdditiveModel`.                   |
| PyTorch              | Layers, shape modules, models, losses and penalties are `nn.Module` subclasses that work in a user's own loop.        | keep   | `tests/registry.py` and its contract tests.          |
| Additive             | `prediction = intercept + contributions.sum(dim=1)`, `contributions` of shape `(batch_size, num_terms, num_outputs)`. | keep   | Contract tests of every case.                        |
| One path             | One `forward`, in `AdditiveModel`. A model is a list of blocks and at most one `transform_contributions` hook.        | keep   | No subclass overrides `forward`.                     |
| Fixed structure      | The terms are set at construction. Changing them builds a new model.                                                  | keep   | No API mutates the terms.                            |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                                              | keep   | Isolation tests.                                     |
| Fully explainable    | Every term of order 1 or 2 can be evaluated, ranked and plotted, missing effects included.                            | keep   | Explanation tests over every model.                  |
| Zero means no effect | A term whose penalized parameters are all zero contributes a constant.                                                | keep   | Contract test over every model with term parameters. |

### 1.2 Data

| Property             | Statement                                                                                                  | Status           | Enforced by                                 |
| -------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------- | ------------------------------------------- |
| Raw features         | A model takes features in their raw units. It learns their scaling from the training data.                 | new (F1)         | Recovery tests on shifted and scaled data.  |
| Typed features       | Features are floating point. Another dtype raises.                                                         | new (F2)         | Wrong input tests over every entry point.   |
| Missing values       | The `bool` mask `missing` is the only source of missingness, and every tool that takes features takes it.  | keep             | `tests/integration/test_missing_values.py`. |
| No silent bad data   | A function that reads data or returns a score rejects an unmarked NaN, an infinite value and a bad target. | tighten (F10)    | `tests/integration/test_bad_data.py`.       |
| Categorical features | A column of codes is declared once. No model or tool reads a declared code as a number.                    | new (F8, F9, D4) | Capability tests over every model and tool. |

### 1.3 Training and execution

| Property              | Statement                                                                                                           | Status       | Enforced by                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------ | -------------------------------------------- |
| No silent failure     | A training that diverges raises, and leaves the model finite.                                                       | new (F4)     | Training tests with a diverging optimizer.   |
| Trainable             | Every model trains with each loss of its task: regression, binary, multiclass, survival.                            | new (F7)     | `tests/integration/training/test_matrix.py`. |
| Unbiased intercept    | A regularization never shrinks the intercept.                                                                       | new (F3)     | Ridge test on a shifted target.              |
| One training meaning  | A call that trains a model does what the documentation of the model says.                                           | new (F5)     | Ensemble tests.                              |
| Faithful state        | A `state_dict` holds everything the prediction needs, and loads only into a module that computes the same function. | tighten (F1) | `tests/integration/modules/test_state.py`.   |
| One device rule       | A function that takes data moves the data to the model, never the model to the data.                                | keep         | `tests/integration/test_device_rule.py`.     |
| Caller's model        | A tool restores the modes it changes and leaves `requires_grad` as it found it.                                     | keep         | Unit tests of the tools.                     |
| Reproducible          | On one device, the same seed gives the same results. Randomness comes from `torch` generators.                      | keep         | Reproducibility tests.                       |
| Any device, precision | CPU, CUDA and MPS; `float32` by default, `float64` on request.                                                      | keep         | Device and precision tests.                  |
| Compilable, portable  | `torch.compile` with `fullgraph`, `state_dict` round trip and `torch.export`.                                       | keep         | `test_compile.py`, `test_export.py`.         |

### 1.4 Code and documentation

| Property             | Statement                                                                               | Status             | Enforced by                                      |
| -------------------- | --------------------------------------------------------------------------------------- | ------------------ | ------------------------------------------------ |
| One contract         | A tool either works on an object or raises a `TypeError` that names what is missing.    | tighten (F6)       | `tests/integration/test_capabilities.py`.        |
| One way              | One mechanism per concern: scaling, missing values, state check, batched evaluation.    | new (F1, F12, F14) | Review.                                          |
| One name per concept | The same thing has the same name and signature on every object.                         | tighten (F11)      | Review.                                          |
| Bounded memory       | A tool that returns one value per term uses memory that does not grow with the rows.    | tighten (F13)      | `tests/integration/test_bounded_memory.py`.      |
| Extensible           | A new variant is a subclass of one base class or of one block. No engine or tool edits. | keep               | `tests/integration/test_extensibility.py`.       |
| Explicit data fit    | What depends on the data is set by `initialize`, never in `forward`.                    | keep               | Purity tests.                                    |
| Typed and strict     | Type hints everywhere; constructors reject invalid arguments.                           | keep               | `ty`, argument tests.                            |
| Light and layered    | No optional library at import; the layers of `[tool.importlinter]`.                     | keep               | `test_optional_dependencies.py`, `lint-imports`. |
| Documented           | Public objects have docstrings with runnable examples.                                  | keep               | Doctests, strict documentation build.            |

**Not guaranteed:**

- Causality: contributions show how the model uses its inputs.
- A unique split between pairs and main effects. `purify` picks one, under an independent reference.
- Term isolation in training (annealing of `NODEGAM`, batch normalization).
- Equality across devices, or exact repeats on GPU.
- Atomic loading of a tree of modules.
- Robustness of the scaling to outliers: it is a minimum and a maximum.

## 2. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                            | Status     |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| F1  | **Raw features fail silently, and the model is only half of the predictor.** A `NAM` trained on a feature in `[1000, 1100]` ends with a training loss of 0.430, the variance of the target being 0.431: it learned a constant. With the feature scaled before, the loss is 0.0004. The scaling lives in a `MinMaxScaler` that the user saves, applies and passes as `scaler=` to the explanations. | [verified] |
| F2  | **Integer features give wrong explanations.** `shape_curves` of a `GPNAM` on integers from 0 to 4 returns the grid `[0, 0, 0, 0, 4]`. `forward`, `fit` and `feature_importance` accept them without a word.                                                                                                                                                                                        | [verified] |
| F3  | **`fit_ridge` shrinks the intercept.** For a target around 1000, 100 rows and two features, the mean error of the fitted model is -4.3 with `regularization=1` and -290 with 100. It is documented, and follows equation 8 of the GP-NAM paper.                                                                                                                                                    | [verified] |
| F4  | **A training that diverges returns a model.** With a huge learning rate, `fit` runs to the end, every validation loss is NaN, no error is raised and the predictions are not finite.                                                                                                                                                                                                               | [verified] |
| F5  | **`fit` on an `Ensemble` trains something else than an ensemble.** Its docstring says the members are trained separately. `fit` accepts it, trains them jointly on one loss, and learns the intercept twice: the ensemble's own `bias` and the bias of each member move together.                                                                                                                  | [verified] |
| F6  | **`HasTerms` promises less than the tools use.** For a module with `num_features` and `terms` only, `shape_curves`, `local_contributions`, `pattern_gam` and `purify` raise an `AttributeError`: they also read `intercept`, `num_outputs` or `handles_missing`.                                                                                                                                   | [verified] |
| F7  | **There is no multiclass loss.** The only losses for several classes are `BCEWithLogitsLoss` (each class against the rest) and the evidential one.                                                                                                                                                                                                                                                 | [reading]  |
| F8  | **Categorical codes are read as numbers** by every model but `NATT`, and by the explanations: the curve of a column with the codes 0, 1, 2 is evaluated at 0.5 and 1.5. No model uses `TabularData.categories`.                                                                                                                                                                                    | [verified] |
| F9  | **`NATT` accepts any value as a category.** `-1` and `7` of a feature with 3 categories go to the embedding of the missing values, and `1.9` is read as category 1.                                                                                                                                                                                                                                | [verified] |
| F10 | **`rmse` returns NaN for a NaN prediction**, while `auroc` raises.                                                                                                                                                                                                                                                                                                                                 | [verified] |
| F11 | **Names differ.** The features are `features`, `data`, `feature` or `input`; the target `target` or `targets`. `feature_dropout` drops terms (`TermDropout`). `ShapeCurve.missing` is an effect, while `missing` is a mask everywhere else.                                                                                                                                                        | [reading]  |
| F12 | **A `state_dict` is checked in two ways**: `save_config`, and a hook of its own for the terms, the numbers of categories and `num_classes`.                                                                                                                                                                                                                                                        | [reading]  |
| F13 | **Batched evaluation keeps every contribution.** `feature_importance` builds the whole `(rows, terms, outputs)` tensor before it averages it: 5050 terms for `HONAM` with 100 features. `switch_off` rewrites the loop of `compute_mean_contributions`.                                                                                                                                            | [reading]  |
| F14 | **Missing values have two mechanisms**: `missing_values=True` with a mask, and `MissingIndicatorImputer`, which changes the number of features and replaces a category by a mean of codes.                                                                                                                                                                                                         | [reading]  |

What is already right and must not regress: the single forward path, the blocks, `switch_off`, the
missing mask, the checks at the entry of the tools, the device rule, the batched explanations, the
layering and the contract tests over `tests/registry.py`.

## 3. Architecture

```text
(features, missing)        raw units, floating point, NaN exactly where missing
  -> check                 once, at the entry of the tool
  -> scale                 the model, with the buffers set by initialize
  -> blocks                one TermBlock per group of terms
  -> missing values        engine, for the blocks that do not handle NaN
  -> transform             transform_contributions
  -> switch off            engine
  -> term dropout          engine, training only
  -> contributions (batch_size, num_terms, num_outputs)
prediction = intercept + sum of the contributions
```

### 3.1 The model owns the scaling (F1)

`AdditiveModel` holds three buffers. The scaling is the identity until the model is initialized:

```python
class AdditiveModel(nn.Module):
    input_offset: torch.Tensor  # (num_features,)
    input_scale: torch.Tensor  # (num_features,)
    initialized: torch.Tensor  # bool

    def initialize(self, features, *, missing=None, generator=None) -> None:
        low, high = compute_observed_range(features)
        # identity for a constant feature and for a categorical one
        ...
        self.initialized.fill_(True)
        for block in self._blocks():
            block.initialize(self._scale(features), generator=generator)

    def _scale(self, input: torch.Tensor) -> torch.Tensor:
        return (input - self.input_offset) * self.input_scale  # NaN stays NaN
```

Rules:

1. `fit` and `fit_ridge` call `initialize` if the model is not initialized, and only then: training
   further never moves the scaling, the bins or the knots. The flag is in the `state_dict`.
2. `copy_terms` copies the scaling with the weights, which depend on it.
3. `Ensemble` and `PurifiedModel` keep the identity: the models inside them scale.
4. `MonotonicityPenalty.bounds` are in scaled units and mapped to raw ones with the buffers. The
   sign of a slope does not change, as the scale is positive.
5. The `scaler=` argument of the explanations and plots is removed: curves are already in raw units.
6. `MinMaxScaler` and `HasInverseTransform` are removed (D2).

A user who wants another transform applies it before the model; the scaling of the model is then
close to the identity.

### 3.2 Tools take an `AdditiveModel` (F6, F13)

The batched evaluation moves from `xainam.utils.contributions` to the model, the only object that
can do it:

```python
model.compute_contributions(features, *, batch_size=4096, missing=None)
model.compute_mean_contributions(features, *, batch_size=4096, missing=None)
```

- Every tool that reads terms checks `isinstance(model, AdditiveModel)`. `HasTerms` is removed. The
  capabilities that stay are the ones that are really optional: `HasTermParameters`, `HasMean`,
  `HasRoughness`, `HasGates`, `HasLinearFeatures`, `HasVariationalLayers`.
- `penalties` moves above `models` in `[tool.importlinter]`. `models` imports nothing from it.
- `switch_off` and `compute_mean_contributions` share one loop.
- `feature_importance` and `group_importance` take two passes over the batches, the means and then
  the absolute deviations, and keep one value per term.

### 3.3 A mistake raises (F2, F4, F5, F10)

- `validate_features` and `forward` raise a `TypeError` for features that are not floating point.
  A dtype check has no data-dependent branch, so it stays compilable.
- `fit` checks the objective of each batch before the optimizer step, and the validation loss of
  each epoch. A non-finite value raises a `RuntimeError` that names the epoch. The value is already
  read at each batch, so the check adds no synchronization.
- `fit` raises a `TypeError` for an `Ensemble`, whose `bias` is no longer trainable: train the
  members, then average them.
- `rmse` rejects non-finite values.

### 3.4 Intercept and multiclass (F3, F7)

```python
# xainam.training.fit_ridge: no penalty row for the intercept
penalty = math.sqrt(regularization) * torch.eye(design.shape[1])[1:]


# xainam.losses
class CrossEntropyLoss(BaseLoss):  # target: (batch_size, num_classes), probabilities
    def compute_mean(self, prediction):
        return prediction.softmax(dim=1)
```

The target has the shape of the prediction, as for `BCEWithLogitsLoss`, so `split_batches`,
`train_gaminet` (residuals `target - mean`) and `validate_shapes` work unchanged.
`xainam.metrics.accuracy` comes with it.

### 3.5 One state check (F12)

`save_config` accepts several calls on one module and merges the arguments. The terms, the numbers
of categories and `num_classes` are saved with it, and the three hooks and the buffers
`term_positions`, `cardinalities` and `saved_num_classes` are removed.

### 3.6 Names (F11)

| Today                                            | Target                                                   |
| ------------------------------------------------ | -------------------------------------------------------- |
| `data`, `feature` (matrix of features)           | `features`                                               |
| `targets`, also `TabularData.targets`            | `target`                                                 |
| `feature_dropout=`                               | `term_dropout=`                                          |
| `ShapeCurve.missing`                             | `ShapeCurve.missing_effect`                              |
| `ShapeSurface.missing`, `x_missing`, `y_missing` | `missing_effect`, `x_missing_effect`, `y_missing_effect` |

`input` stays the name of the argument of `forward`, as in `torch`.

### 3.7 Categorical features (F8, F9)

The minimal design, which needs the agreement of D4:

- Every named model takes `categorical_features={column: num_categories}`, as `NATT` does today.
- A declared column is not scaled, and its main effect is one value per category (a lookup table in
  a shape module), the missing category included.
- A code that is not an integer in `[0, num_categories)` raises at the entry of the tools.
- `shape_curves` returns one point per category, and the plots draw bars with the labels.

### What is deliberately not proposed

- **A configuration object or a factory** to rebuild a model from a file. The state checks, it does
  not build.
- **A check of the values in `forward`.** It would synchronize the device at every batch.
- **`TabularData` as an argument of the models and tools.** Plain tensors and the `missing` mask
  follow the call of the model, and also work without a target.
- **A choice of scalers** (standardization, quantiles). One transform in the model; others before it.
- **Merging the models into one configurable class.** The named constructors are short.
- **A scikit-learn estimator, or an optimizer and scheduler in `fit`.** The models are regular
  modules.
- **`pairs` on the models that do not have them**: new methods, not API gaps.

## 4. Public API after the change

| Today                                               | Target                                                  |
| --------------------------------------------------- | ------------------------------------------------------- |
| `MinMaxScaler`, `HasInverseTransform`, `scaler=`    | removed: `model.initialize(features)`                   |
| `MissingIndicatorImputer`                           | removed: `missing_values=True`                          |
| `compute_contributions_in_batches(model, data)`     | `model.compute_contributions(features)`                 |
| `xainam.utils.contributions`                        | removed                                                 |
| `HasTerms`                                          | removed: `AdditiveModel`                                |
| `fit` on an uninitialized model                     | initializes it                                          |
| `fit(ensemble, ...)`                                | raises `TypeError`                                      |
| `feature_dropout=`, `.targets`, `.missing` (effect) | `term_dropout=`, `.target`, `.missing_effect`           |
| none                                                | `CrossEntropyLoss`, `accuracy`, `categorical_features=` |

`xainam.testing` keeps its three functions, including `is_loss_decreasing`.

## 5. What the changes affect in the repository

| Area                                 | Change                                                                       |
| ------------------------------------ | ---------------------------------------------------------------------------- |
| `docs/docs/uguide/`                  | No scaling step, errors of `fit`, multiclass, ensembles                      |
| `README.md`, `examples/`, docstrings | The new names, no `MinMaxScaler`                                             |
| `docs/docs/dev/`                     | `design.md` takes the properties of section 1; `architecture.md` 3.1 and 3.2 |
| `docs/docs/refs/`                    | Removed and added names                                                      |
| `pyproject.toml`                     | The order of `penalties` and `models` in `[tool.importlinter]`               |
| `tests/registry.py`, contract tests  | An initialized and a raw case; categorical cases                             |

## 6. Evidence: prototypes

Throw-away scripts, kept outside the repository.

| Proposal                      | On `main`                       | Prototype                                                                                                                                                                     |
| ----------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Scaling in the model (3.1)    | loss 0.430 on raw features (F1) | A subclass of `NAM`: loss 0.0015 on raw features, curves in raw units, same predictions after a `state_dict` round trip, `aot_eager` `fullgraph` compilation and export work. |
| Intercept not penalized (3.4) | mean error -4.3 and -290 (F3)   | In `float64`, the mean error is below 1e-12 for both regularizations.                                                                                                         |

Not prototyped: the initialization flag, the model methods, the streaming importance, the new loss,
the merged `save_config` and the categorical features.

## 7. Changes to reach the target state

One branch and pull request per step, each releasable. Steps 1 to 5 are independent and fix wrong
results first. Steps 6, 7, 9 and 10 edit the same modules and are stacked in this order.

| Step | Change                                                                                                              | Breaking                            | PR  |
| ---- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | --- |
| 1    | `fit` raises on a non-finite loss (F4).                                                                             | a diverging training raises         |     |
| 2    | Features must be floating point (F2).                                                                               | integer features raise              |     |
| 3    | `fit_ridge` leaves the intercept unpenalized (F3, D5).                                                              | other weights                       |     |
| 4    | `fit` rejects an `Ensemble`; `rmse` rejects non-finite values (F5, F10).                                            | both raise                          |     |
| 5    | `CrossEntropyLoss` and `accuracy` (F7).                                                                             | no                                  |     |
| 6    | Batched evaluation on the model, tools take an `AdditiveModel` (F6, F13).                                           | `HasTerms`, `utils.contributions` gone |     |
| 7    | The model owns the scaling; `fit` initializes once (F1, D1, D2).                                                    | scaler removed, other `state_dict`  |     |
| 8    | Remove `MissingIndicatorImputer` (F14, D3).                                                                         | name removed                        |     |
| 9    | One state check (F12).                                                                                              | old `state_dict`s do not load       |     |
| 10   | One name per concept (F11).                                                                                         | renames                             |     |
| 11   | Categorical features (F8, F9, D4), in two pull requests: the block and the models, then the explanations and plots. | invalid codes raise                 |     |

Each step adds a regression test that fails without the change, updates the documentation of
section 5, and fills its PR number here.

## 8. Tests and gates

- **Raises** (steps 1, 2, 4): a diverging `fit` raises and the parameters stay finite; one
  parametrized test gives integer features to every entry point.
- **Intercept** (step 3): adding a constant to the target adds it to the predictions.
- **Multiclass** (step 5): the training matrix has a multiclass task over every model.
- **Contract** (step 6): `lint-imports`; an object that is not an `AdditiveModel` raises a
  `TypeError` in every tool; the importance on many rows stays within the memory bound.
- **Scaling** (step 7): training on `a * x + b` gives the predictions of training on `x`; a second
  `fit` does not change the buffers; the recovery tests run on raw features.
- **State** (steps 7 and 9): the scaling loads with the weights; other terms, categories or classes
  raise and leave the module unchanged.
- **Categorical** (step 11): the curve of a declared column has one point per category; another
  order of the categories gives the same fitted function.

## 9. Decisions for the maintainers

The removals of public names (D2, D3 and `HasTerms` in step 6) need an explicit agreement.

**D1. Should `fit` call `initialize` on an uninitialized model?** The previous target refused it,
because a second call would move the bins of a trained model. The flag removes that risk.
_Recommended: yes. Without it, forgetting one line gives the silent failure of F1._

**D2. Remove `MinMaxScaler`?** Keeping it next to the scaling of the model leaves two ways and keeps
`scaler=` in the explanations. _Recommended: remove._

**D3. Remove `MissingIndicatorImputer`?** It gives an indicator its own term, which
`missing_values=True` expresses inside the term of the feature. _Recommended: remove._

**D4. Are categorical features part of the target?** [data_representation.md](data_representation.md)
and [mixed_features.md](mixed_features.md) are drafts that ask not to be used for decisions yet.
_Recommended: yes, with the minimal design of 3.7: F8 gives wrong results without an error on common
tabular data. Special codes inside a numerical column stay out until the drafts are settled._

**D5. Stop penalizing the intercept in `fit_ridge`?** It departs from equation 8 of the GP-NAM paper.
_Recommended: yes. The penalty makes the fit depend on the origin of the target._

**D6. Should `forward` raise on an unmarked NaN?** _Recommended: no, the check stays at the entry of
the tools, without a data-dependent branch in `forward`._

**D7. Should survival models predict survival curves, with a concordance metric?** `CoxLoss` and
`TimeNAM` give relative hazards only. _Recommended: not in this target. It needs its own design._

## 10. Not covered

- CUDA and MPS: the probes ran on CPU.
- Training cost on large data. By reading, `ANOVATPNN` builds its reference values at every forward
  pass, `HONAM` of order 2 has 5050 terms with 100 features, and `CoxLoss` is quadratic in the batch.
- Saving a `LaplaceApproximation`, which is not a module.
- Curves of terms of order 3 or more.
- Accuracy on real datasets: the library has synthetic datasets only.

## Appendix: effect on the size of the package

`src/xainam` has about 16,400 lines, about 7,000 of them outside the docstrings. Steps 6 to 9 remove
`data/preprocessing.py` (210 lines), `data/missing.py` (179 lines), `utils/contributions.py` (170
lines, part of which moves to the model), two capabilities, three load hooks and the `scaler=`
argument. Steps 5 and 11 add code: one loss, one metric, and the categorical block with its
explanations. The net effect was not measured.

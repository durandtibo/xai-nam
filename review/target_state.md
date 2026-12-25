# `xainam`: target state and the changes to reach it

This document starts with the properties that `xainam` should have, then describes the design that
gives them and the changes to make to the current implementation (`main`, `ab3e304`) to get there.
The aim is a library that is easy to maintain: **one model engine, one extension point for the
terms, one way to do each thing**. Breaking changes are accepted, and the future state is more
important than the past one.

Evidence comes from probes and a throw-away prototype run on `main` (scripts kept outside the
repository). Items marked **[verified]** were reproduced; **[reading]** comes from the code. Nothing
in `src`, `tests` or `docs` is changed by this document.

## 1. Properties of the package

`xainam` is a PyTorch library of Neural Additive Models (NAM) and related models, for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of feature indices. A model belongs to the package if it has this form,
is trained in `torch` and returns the contribution of each term. All 17 models of today do
(**[reading]**), including the ones whose shape functions are splines, polynomials or trees.

Each property has an owner (the code that enforces it) and a gate (the test or job that fails when
it breaks). As in `batchtensor`, a claim without a gate is given one or removed; a gate marked
**new** does not exist yet.

| #   | Property                                   | Statement                                                                                                                                                                                                                     | Owner                 | Gate                                                       |
| --- | ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | ---------------------------------------------------------- |
| P1  | NAM-like models only                       | Every model is `intercept + sum of learned term functions`, with explicit terms whose contributions are returned. Non-additive models and generic ML tooling are out of scope.                                                | model engine          | additivity test on every model                             |
| P2  | PyTorch                                    | Every model and layer is an `nn.Module`; training and prediction only use `torch`. `torch`, `coola` and `rich` are the only required dependencies.                                                                            | `pyproject.toml`      | **new:** import test                                       |
| P3  | Additive                                   | The prediction is the intercept plus the sum of the contributions, including ensembles and purified models.                                                                                                                   | model engine          | contract test                                              |
| P4  | Isolated terms                             | In evaluation mode, the contribution of a term depends only on the features of the term.                                                                                                                                      | term block            | contract test                                              |
| P5  | Fully explainable                          | Every term of order 1 or 2 of every model can be evaluated, ranked and plotted.                                                                                                                                               | `explain`, `plot`     | **new:** every registry model                              |
| P6  | Original units                             | An explanation can be expressed in the units of the raw features.                                                                                                                                                             | `explain`             | **new:** scaler test                                       |
| P7  | No stale state                             | An explanation is computed from the current parameters and the data it receives.                                                                                                                                              | stateless centering   | **new:** regression test                                   |
| P8  | Reproducible per device                    | Running the same experiment again on the same device, with the same versions and seed, gives the same result: exactly on CPU, up to the nondeterminism of the kernels on a GPU. Different devices may give different results. | seeded generators     | **new:** run twice; exact on CPU, close on GPU             |
| P9  | Controlled randomness                      | All randomness comes from `torch` generators, so `torch.manual_seed` controls it. A function that draws outside `forward` and construction also takes a `generator`.                                                          | the drawing functions | **new:** seed and `generator` tests                        |
| P10 | Any device                                 | Models, losses, penalties, training and explanations run on any `torch` device, including one without `float64`. Outputs are on the device of the inputs.                                                                     | every module          | **new:** contract and tool tests on every available device |
| P11 | `float32` by default, `float64` on request | Computations are in `float32`. With `float64` inputs (and a `float64` model) they are in `float64`, on the devices that support it. The docstring of a function says when `float32` can be inaccurate.                        | every module          | **new:** both dtypes per tool, accuracy test               |
| P12 | Typed                                      | Every function is annotated, the package ships `py.typed`, and `ty` and `pyright` are clean. `Any` is not used where a protocol can say what is needed.                                                                       | annotations           | `ci-type-checking`                                         |
| P13 | Documentation up to date                   | Every public name is in the API reference and has a docstring with a runnable example; the examples of the docstrings and of the guides run; what the docs claim exists.                                                      | docstrings, `docs/`   | `ci-doctest`; **new:** reference and claim test            |
| P14 | One contract                               | A tool either works on a model or raises a `TypeError` that names the model and the missing capability.                                                                                                                       | one capability check  | **new:** capability matrix test                            |
| P15 | Extensible                                 | A new model is a new term block or shape module. It changes no engine, loss, penalty or explanation.                                                                                                                          | term block contract   | **new:** custom block test                                 |
| P16 | Explicit data fitting                      | What a model computes from data before training is computed by `initialize`.                                                                                                                                                  | model engine          | contract test                                              |
| P17 | Portable                                   | Models keep the dtype of their inputs, round trip through `state_dict` and can be exported.                                                                                                                                   | model engine          | contract tests                                             |
| P18 | Strict arguments                           | Wrong types, ranges and shapes are rejected with the name of the argument.                                                                                                                                                    | `coola.validation`    | unit tests                                                 |
| P19 | Light imports                              | Importing `xainam` or one of its packages does not import an optional library.                                                                                                                                                | lazy imports          | **new:** import test                                       |
| P20 | Layered                                    | A package only imports the packages below it.                                                                                                                                                                                 | `[tool.importlinter]` | `ci-cyclic-imports`                                        |
| P21 | Readable reports                           | Results can be reported as `rich` tables, sent through `logging`. The package never calls `print` and never configures logging handlers.                                                                                      | `report`              | **new:** captured log records; `ruff` rule `T20`           |

Not guaranteed, and documented as such:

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
- **Inputs.** Unless a model says otherwise, its inputs are scaled to about `[-1, 1]`.

## 2. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                                                         | Status         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **Centering goes stale.** `center` stores `offsets` and a `centered` flag. Training afterwards keeps the flag: after 20 SGD steps on a centered `NAM`, `is_centered` is `True` and a term has a mean of 0.76, so `feature_importance` silently explains an uncentered model.                                                                                    | **[verified]** |
| F2  | **Interactions cannot be seen.** `shape_curves` and `plot_shape_curves` skip every term with more than one feature. For an `NA2M` with 4 features, 4 of its 10 terms get a curve. All the terms of `TimeNAM` are pairs, so it has no curve at all and cannot be plotted.                                                                                        | **[verified]** |
| F3  | **Curves are in model units.** With a `MinMaxScaler`, the `x` of a curve goes from -1 to 1 while the raw feature goes from 0.5 to 95. The user has to map the values back by hand, and the plots show the scaled axis.                                                                                                                                          | **[verified]** |
| F4  | **`Ensemble` is not a model.** It copies part of the interface (`bias`, `intercept`, `terms`, `center`), so 8 signatures say `BaseAdditiveModel \| Ensemble`, and `prune_terms` and `GroupLassoPenalty` fail on it with an `AttributeError`.                                                                                                                    | **[verified]** |
| F5  | **Capabilities are implicit.** A model without a capability raises `NotImplementedError` (term parameters), `TypeError` (roughness, derivative), `AttributeError` (gates) or `ValueError` (variational layers, Laplace), depending on the tool. The table of the appendix shows the whole matrix. The tools use `Any` and `getattr`, so `ty` cannot check them. | **[verified]** |
| F6  | **Four names to fit a model to data** before training: `fit_bins` (`DNAMite`), `fit_reference` (`ANOVATPNN`), `initialize_knots` (`SplineNAM`) and `initialize` (`NODEGAM`). A generic training loop cannot call them. `DNAMite` without `fit_bins` puts all values above 1 in the same bin, without any message.                                               | **[verified]** |
| F7  | **Missing values depend on the order of the calls.** `enable_missing_values` must be called before the optimizer is created and before a `state_dict` is loaded; loading into a new model fails with a `RuntimeError`.                                                                                                                                          | **[verified]** |
| F8  | **Heavy imports.** `import xainam.training` imports `lightning` (and, through it, `matplotlib`), even to use only `Ensemble` or `prune_terms`. `import xainam.plot` imports `pyplot`. `CLAUDE.md` asks to import optional libraries lazily.                                                                                                                     | **[verified]** |
| F9  | **Repetition in the models.** `[(i,) for i in range(num_features)]` appears 12 times. `NA2M`, `NB2M` and `ANOVATPNN` repeat the same main/pair code; `NAM` is `NA2M` without pairs. Most models only override `compute_contributions` with `shape_module(input.unsqueeze(-1))`. The dropout range check is written 10 times.                                    | **[verified]** |
| F10 | **Work-arounds of the base class.** `EviNAM` deletes the `bias` parameter and registers a buffer of the same name, because `center` writes into `bias`. `WeightDecayPenalty` excludes the intercept by parameter name (`bias`, `raw_intercept`).                                                                                                                | **[reading]**  |
| F11 | **Losses.** The survival losses inherit `compute_residuals` only to raise from it. `train_gaminet` rejects the distributional and evidential losses, which do have residuals, because it cannot know the number of outputs they need.                                                                                                                           | **[reading]**  |
| F12 | **Misplaced code.** `utils.terms` and `utils.concurvity` know about models (the second one only to be shared by a metric and a penalty of the same layer). `LaplaceApproximation` calls the private `model._validate_features`.                                                                                                                                 | **[reading]**  |
| F13 | **Unused weight.** `rich` is a required dependency that `src` never imports: results can only be read as raw tensors (section 3.10 uses it). `utils.fallback.sklearn` has no user in `src`. `xainam.testing` is public API used only by the tests of this repository.                                                                                           | **[verified]** |
| F14 | **The plan is stale.** `review/implementation_plan.md` describes `data/schema.py`, `tests/benchmark/` and calibration metrics that do not exist.                                                                                                                                                                                                                | **[verified]** |
| F15 | **Randomness is controlled by the global seed only, outside the data generators.** `NODEGAM.initialize` and `BayesNAM.sample_contributions` take no `generator`. With the same seed, 20 training steps repeat exactly on CPU for every contract case; on MPS a few differ by about 1e-7 (`DNAMite`, `NATT`).                                                    | **[verified]** |
| F16 | **`pattern_gam` fails on MPS** with a `TypeError`: it converts to `float64` on the device. The other tools tried (curves, importances, `purify`, pruning, `train_gaminet`, metrics) ran. No contract test runs a model on an accelerator.                                                                                                                       | **[verified]** |
| F17 | **`float64` hides algorithms that need it.** `fit_ridge` solves normal equations, `LaplaceApproximation` forms `J'J` and `interaction_strength` subtracts large sums. Section 3.9 shows what each needs.                                                                                                                                                        | **[verified]** |
| F18 | **`pyright` reports 2 errors** in `models/node_gam.py` (`torch.rand` with `int \| None`), so `inv types.check --complete`, the command of `ci-type-checking`, exits 1 locally. `ty` is clean. The CI runs of `main` had not concluded.                                                                                                                          | **[verified]** |
| F19 | **`train_gaminet` fails on `float64` data** with a `RuntimeError`: it builds a `float32` model. The other tools tried, and every contract model, ran in `float64` on CPU.                                                                                                                                                                                       | **[verified]** |

What is already right and must not regress: the grouped, vectorized shape modules; the single output
`AdditiveOutput(prediction, contributions)`; the contract tests run over `tests/registry.py`; the
strict argument validation; evaluation that agrees between CPU and MPS on every model; the
doctests and the strict documentation build; the import layering (`lint-imports`
passes); 2138 unit tests in about 4 s (2 skipped).

## 3. Architecture

```text
                  AdditiveModel  (concrete: intercept, feature dropout, switched-off terms,
                        |         missing values, initialize)
                        v
        list of term blocks: (batch_size, num_features) -> (batch_size, len(terms), num_outputs)
             |                  |                 |                |
        FeatureTerms       HONAMTerms      PolynomialTerms     TreeTerms, CategoricalTerms,
     (terms, shape module)                      (SPAM)          MeanTerms (ensemble), ...
             |
        shape module: (batch_size, num_terms, order) -> (batch_size, num_terms, num_outputs)
             |
        grouped layers (xainam.nn)
```

The engine owns the invariants. A block only says which terms it has and how to compute them. A
named model (`NAM`, `NBM`, ...) is a constructor that builds blocks.

### 3.1 The term block contract

```python
class TermBlock(nn.Module, ABC):
    terms: tuple[tuple[int, ...], ...]
    handles_missing: bool = False

    @abstractmethod
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """(batch_size, num_features) -> (batch_size, len(terms), num_outputs)."""

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Parameters owned by one term each, with the index of the term of each row. Empty if the
        parameters are shared between terms."""
        return []

    def initialize(self, features: torch.Tensor) -> None:
        """Set what depends on the data (bins, knots, thresholds). No-op by default."""
```

`FeatureTerms(terms, shape_module)` covers most models: it selects `input[:, index]` and applies the
shape module. The index arithmetic of `term_parameters` (today `_rows` and `torch.arange` in each
model) is written once, in the engine, which shifts the indices of each block.

### 3.2 The model engine

`AdditiveModel(num_features, blocks, num_outputs=1, *, feature_dropout=0.0, missing_values=False)`
is concrete and is what a user instantiates for a custom model, without subclassing.

- `forward` concatenates the outputs of the blocks, applies the switched-off terms, the missing
  values and feature dropout, and adds `intercept`.
- `intercept` stays a property, so `EviNAM` only overrides it. The `del self.bias` work-around
  disappears because nothing writes into `bias` after training.
- `missing_values=True` creates the parameter in the constructor (F7). A block with
  `handles_missing` (`DNAMite`) keeps its own handling.
- `initialize(features)` validates the features once and calls every block (F6).
- `term_parameters` is the concatenation of the blocks. An empty list means "not supported".
- `set_active_terms` is replaced by `switch_off(terms, data)` and `switch_on(terms)`. A switched-off
  term is replaced by the constant of its mean on `data` (a buffer), so the mean prediction does not
  change and nothing else is modified.

`num_features` is always the number of columns of the input, including the time column of
`TimeNAM` (today `TimeNAM(3).num_features` is 4).

### 3.3 Centering without state

`center`, `is_centered`, `offsets` and `centered` are removed. A centered contribution is
`f_S(x_S) - mean of f_S over some data`, and every tool that shows one already receives data:

```python
curves = shape_curves(model, data)  # centered on data
importance = feature_importance(model, data)
output = local_contributions(model, x, data)  # explanation of the rows of x
```

`local_contributions` returns an `AdditiveOutput` with the same prediction, the contributions
centered on `data`, so it replaces reading `model(x).contributions` of a centered model. This fixes
F1, removes the `RuntimeError` path of every explanation, `Ensemble.center`, the offset copies of
`train_gaminet` and `fit_ridge`, and `explain.utils`. Ensembles need no special case: centering is
linear, so centering the average equals averaging the centered members.

### 3.4 Models

| Today                                       | Target                                                                       |
| ------------------------------------------- | ---------------------------------------------------------------------------- |
| `NAM`, `NA2M`                               | `NAM(..., pairs=())`; `pairs="all"` or a list adds a second block            |
| `NBM`, `NB2M`                               | `NBM(..., pairs=())`, same rule                                              |
| `SplineNAM`, `GPNAM`, `DNAMite`, `BayesNAM` | a constructor of one `FeatureTerms` block; their specific methods are kept   |
| `EviNAM`                                    | a `NAM` with the activation of the parameters and its `intercept`            |
| `TimeNAM`                                   | a `FeatureTerms` block with the terms `(i, time)`                            |
| `MultitaskNAM`                              | a shape module with subnetworks and task weights in a `FeatureTerms` block   |
| `ANOVATPNN`                                 | two `FeatureTerms` blocks of `TensorProductShapeModule`                      |
| `GrandSlamin`                               | a `NAM` with pairs and gates                                                 |
| `HONAM`, `SPAM`, `NODEGAM`                  | their own block                                                              |
| `NATT`                                      | a `FeatureTerms` block and a `CategoricalTerms` block                        |
| `Ensemble` (in `training`)                  | an `AdditiveModel` (in `models`) whose block averages the members (fixes F4) |

`compute_roughness` moves to the spline shape module, and `SmoothnessPenalty` sums it over the
blocks that have it. All 17 methods of today stay available (decision D4).

### 3.5 Capabilities

One public function, `require_capability(model, capability)`, raises the `TypeError` of the "One
contract" property. The capabilities are `typing.Protocol` classes (`HasTermParameters`,
`HasRoughness`, `HasGates`, `HasVariationalLayers`), so the penalties and `LaplaceApproximation` use
typed attributes instead of `Any` and `getattr`.

### 3.6 Losses and training

- A loss declares `num_outputs: int | None` (`None`: one per column of the target; 2 for the
  distributional losses; 4 for the evidential regression). `compares_outputs_to_targets` is removed,
  and `train_gaminet` builds its model with `loss.num_outputs`, so it supports them (F11).
- `compute_residuals` leaves `BaseLoss` for a `HasResiduals` protocol; the survival losses do not
  implement it.
- `AdditiveLightningModule` is imported from `xainam.training.lightning` and is not re-exported by
  `xainam.training` (F8). `plot` imports `pyplot` inside the functions.
- `train_gaminet` keeps its `fit` callback: training stays independent of `lightning`.

### 3.7 Explanations

| Function                                                              | Change                                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------- |
| `shape_curves(model, data, *, num_points, scaler=None)`               | centers on `data`; `scaler` gives raw units (F3)        |
| `shape_surfaces(model, data, *, terms=None, num_points, scaler=None)` | new: the terms of order 2 on a grid (F2)                |
| `plot_shape_curves`, `plot_shape_surfaces`                            | curves, and heatmaps for the pairs; `scaler` likewise   |
| `feature_importance`, `group_importance`, `pattern_gam`, `purify`     | same results, no centered model required                |
| `local_contributions(model, input, data)`                             | new: explanation of given rows                          |
| `LaplaceApproximation`                                                | uses `require_capability` and public validation helpers |

`scaler` is any object with `inverse_transform`, such as `MinMaxScaler`.

### 3.8 Layout and helpers

```text
plot | report
explain
training
models                 (engine, blocks, named models, ensemble)
interactions | losses | penalties
metrics                (concurvity lives here; the penalty imports it)
shapes
nn
data
utils                  (validation, bins, pairs, mode, imports, fallback)
```

- `utils.concurvity` and `utils.terms` disappear into `metrics` and `models`.
- `utils.validation` gains `validate_probability` and `validate_features(data, num_features, *,
min_samples=0)`, which replace the repeated range and shape checks.
- `xainam.testing` moves to `tests/`; the `sklearn` fallback is removed (F13).

### 3.9 Precision and randomness

Models, losses and training already use the dtype of their inputs. `float64` appears only in tools
that run on the data or after training. Each was run twice on the same synthetic inputs, on CPU:
as it is, and with every `float64` request replaced by `float32`.

| Computation                                                  | `float32`, same algorithm                   | `float32`, better algorithm        | Target                  |
| ------------------------------------------------------------ | ------------------------------------------- | ---------------------------------- | ----------------------- |
| `auroc` (up to 2e7 rows)                                     | absolute error 5e-8                         | (not needed)                       | `float32`               |
| `pattern_gam` (up to 1e6 rows)                               | relative error below 1e-6                   | (not needed)                       | `float32`               |
| `purify` (up to 1e6 rows)                                    | relative error below 1e-6                   | (not needed)                       | `float32`               |
| `interaction_strength`, residuals of mean 10, 1e7 rows       | a null pair scores 448 instead of 13        | centred residuals: error 1e-7      | `float32`, centre first |
| `fit_ridge`, regularization 1e-4                             | mean squared error 0.0233 instead of 0.0098 | QR of the augmented design: 0.0098 | `float32`, QR           |
| `LaplaceApproximation` variance, 1e5 rows, prior precision 1 | relative error 19%                          | square root (QR, then SVD): 0.03%  | `float32`, square root  |
| `LaplaceApproximation`, prior precision 1e-3, then 1e-6      | error 110 times, then 1e5 times the value   | square root: 2%, then 95%          | `float64` on CPU (D7)   |

These are synthetic cases run on CPU; the quantile levels of `utils.bins` were not measured.

**The rule.** A tool computes in the dtype of what it receives, promoted to at least `float32`. No
tool converts to `float64` by itself and none has a `dtype` argument: the user who needs the
precision converts the model and the data, and `torch` raises on a device without `float64`.

```python
model = model.double()  # on CPU or CUDA; MPS has no float64
laplace = LaplaceApproximation(model)
laplace.fit(features.double(), target.double())
```

`train_gaminet` builds its model with the dtype and device of the features (F19).

**The warnings.** Each function below gets a `Note:` in its docstring, the matching user guide says
the same, and a comment in the code marks the sensitive line. The better algorithms of the table
are applied first, so the note describes what remains. The first two rows were measured; the
last two are expected limits that the accuracy tests have to confirm or remove.

| Function                                           | `float32` can be inaccurate when                                                                                  |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `LaplaceApproximation`, `optimize_hyperparameters` | the prior precision is weak: variance off by 2% at 1e-3 and 95% at 1e-6 in the case above                         |
| `GPNAM.fit_ridge`                                  | the regularization is very small and features are collinear (QR matched `float64` down to 1e-6 in the case above) |
| `interaction_strength`                             | there are very many rows and a pair is weak next to the strongest one                                             |
| `purify`                                           | the `tolerance` is close to the `float32` resolution (about 1e-7)                                                 |

For randomness, `NODEGAM.initialize` and `BayesNAM.sample_contributions` take a keyword-only
`generator`, as the data generators already do.

### 3.10 Reports with `rich` and `logging`

A small `xainam.report` package turns results into `rich` tables and logs them. Building a table
and logging it are separate, so a table can also be used in a notebook or a test.

| Function                                                      | Table                                                    |
| ------------------------------------------------------------- | -------------------------------------------------------- |
| `model_table(model, *, feature_names=None)`                   | terms, their order, whether active; number of parameters |
| `importance_table(importances, terms, *, feature_names=None)` | terms sorted by importance, also used for groups         |
| `pattern_table(pattern, terms, *, feature_names=None)`        | the fields of `PatternGAM` for each term                 |
| `log_table(table, *, logger=None, level=logging.INFO)`        | renders the table to text and logs it as one record      |

```python
logging.basicConfig(level=logging.INFO)  # done by the application, never by xainam
log_table(importance_table(feature_importance(model, data), model.terms))
```

- The default logger is `logging.getLogger("xainam.report")`. Without a configured handler, `INFO`
  records are not shown: the user guide says so.
- The rendering has no colour codes, so it stays readable in a log file.
- Names are passed as `rich.text.Text`, not as markup: in a test, a term named `[x1] x x2` was
  printed as `x x2`.

## 4. Public API after the change

| Package            | Removed                                                                                                               | Added                                                           |
| ------------------ | --------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `models`           | `BaseAdditiveModel`, `NA2M`, `NB2M`                                                                                   | `AdditiveModel`, `TermBlock`, `FeatureTerms`, `Ensemble`        |
| `models` (methods) | `center`, `is_centered`, `set_active_terms`, `fit_bins`, `fit_reference`, `initialize_knots`, `enable_missing_values` | `initialize`, `switch_off`, `switch_on`, `missing_values=`      |
| `training`         | `Ensemble`, re-export of `AdditiveLightningModule`                                                                    | (none)                                                          |
| `explain`          | `explain.utils.check_explainable`                                                                                     | `shape_surfaces`, `ShapeSurface`, `local_contributions`         |
| `plot`             | (none)                                                                                                                | `plot_shape_surfaces`                                           |
| `losses`           | `compares_outputs_to_targets`                                                                                         | `num_outputs`                                                   |
| `testing`          | the whole package                                                                                                     | (none)                                                          |
| `report`           | (new package)                                                                                                         | `model_table`, `importance_table`, `pattern_table`, `log_table` |

`nn`, `shapes`, `data`, `interactions`, `metrics` and `penalties` keep their public names.
`state_dict` keys of the models change; no converter is provided (the package is an alpha that is
not on PyPI).

## 5. Evidence: a prototype of the engine

A prototype of a concrete model made of two `FeatureTerms` blocks, reusing the shape modules and
weights of an `NA2M` with 4 features, run on 200 rows:

| Check                                                          | Result            |
| -------------------------------------------------------------- | ----------------- |
| prediction and contributions equal to `NA2M` (`torch.equal`)   | yes               |
| curves centered on demand against `center` then `shape_curves` | largest gap `0.0` |
| `torch.export` with a dynamic batch size, same output as eager | yes               |

The prototype does not cover missing values, switched-off terms, the other blocks or training speed.
The shape modules are unchanged by the design, so the forward cost is expected to be the same; step
6 measures it.

## 6. Changes to reach the target state

One branch and one pull request per step (`CLAUDE.md`); dependent steps are stacked. Every step
leaves `main` releasable.

| Step | Change                                                                                                                                                                                                        | Breaking | PR  |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | --- |
| 1    | **Imports and dependencies (F8, F13).** Stop re-exporting `AdditiveLightningModule`, import `pyplot` lazily, remove the `sklearn` fallback. Add a test that importing each package loads no optional library. | yes      |     |
| 2    | **Move `testing` to `tests/` (F13, D6).**                                                                                                                                                                     | yes      |     |
| 3    | **Helpers and layers (F9, F12).** `validate_probability`, `validate_features`, `concurvity` in `metrics`, new `import-linter` layers.                                                                         | no       |     |
| 4    | **Capabilities (F5).** The protocols and `require_capability`; one exception type.                                                                                                                            | yes      |     |
| 5    | **Stateless centering (F1, F10, D1).** Remove `center` and its buffers, add `local_contributions`, `switch_off` and `switch_on`; update `prune_terms`, GAMI-Net, `purify`, the explanations and `EviNAM`.     | yes      |     |
| 6    | **Engine and blocks (F9).** `AdditiveModel`, `TermBlock`, `FeatureTerms`; port the main-effect models. Equivalence tests with copied weights against the step 5 outputs; forward time measured.               | yes      |     |
| 7    | **Pairs (D2).** `pairs=` on `NAM` and `NBM`; remove `NA2M` and `NB2M`; port `ANOVATPNN`, `GrandSlamin` and `train_gaminet` (which appends a block instead of copying a state).                                | yes      |     |
| 8    | **Other blocks.** `HONAM`, `SPAM`, `NATT`, `NODEGAM`; remove `BaseAdditiveModel`.                                                                                                                             | yes      |     |
| 9    | **Ensemble (F4).** As an `AdditiveModel` in `models`.                                                                                                                                                         | yes      |     |
| 10   | **`initialize` and `missing_values=` (F6, F7).**                                                                                                                                                              | yes      |     |
| 11   | **Losses (F11).** `num_outputs`, `HasResiduals`, GAMI-Net with all the losses that have residuals.                                                                                                            | yes      |     |
| 12   | **Surfaces and raw units (F2, F3).**                                                                                                                                                                          | no       |     |
| 13   | **Documentation (F14).** Put the properties of section 1 in `docs/`, rewrite the guides and `dev/architecture.md`, mark `review/implementation_plan.md` as historical.                                        | no       |     |
| 14   | **Reproducibility and devices (F15, F16, F18).** `generator` arguments, fix `pattern_gam` and the `pyright` errors, contract and tool tests on every available device. Do this first.                         | no       | #95 |
| 15   | **Precision (F17, F19, D7).** `float32` by default and `float64` on request: centred screening, QR ridge, square-root Laplace, the docstring notes, both dtypes tested.                                       | yes      |     |
| 16   | **Reports.** The `xainam.report` package, its `refs/` page, a guide section and the new layer in `import-linter`.                                                                                             | no       |     |

Steps 14 and 15 are independent of the engine. Each step updates the docstrings, guides and `refs/` pages that it affects; step 13 is only what
no earlier step owns. Steps 1 to 4 and 12 are too, and can be done first.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply; unit tests mirror the source tree.

- **Contract tests over `tests/registry.py`**, extended to each property: additivity, term
  isolation, batch independence, `state_dict` round trip, export, and, new, every term of order 1
  or 2 has a curve or a surface.
- **Capability matrix.** One test that asserts, as a whole literal, which capabilities every
  registered model has, and that the others raise `TypeError`.
- **Equivalence.** During steps 5 to 9, outputs with copied weights equal the previous
  implementation. These tests are removed once the old code is gone.
- **Regression tests** for F1 (explain, train, explain again), F6 and F7, checked to fail without
  the change.
- **Recovery** (`tests/integration/test_recovery.py`) keeps passing with the same tolerances,
  including an interaction checked on its surface.
- **Speed.** Forward and backward time of `NAM` and `NA2M` not slower than on `main`.
- 100% coverage of the changed code, `ruff`, `ty` and `lint-imports` clean, `inv doc.build` without
  warnings.

## 8. Decisions for the maintainers

**D1. Remove the stored centering?** _Recommended: yes_ (section 3.3). Cost: `model(x).contributions`
are never centered, so a local explanation needs `local_contributions` and data (or saved means),
and each explanation of new rows runs a forward pass on the data. Alternative: keep `center` and
clear the flag in `train(True)`; smaller change, but parameters can change without it, and the
`EviNAM` work-around stays.

**D2. Merge `NA2M` into `NAM` and `NB2M` into `NBM`?** _Recommended: yes._ They differ only by one
block. The default is `pairs=()`, so `NAM(8)` does not change; `"all"` must be asked for, because
the number of pairs grows quadratically. Alternative: keep the two names as constructors.

**D3. A concrete engine with blocks, or an abstract base class?** _Recommended: blocks._ Ensembles,
pairs, custom models and GAMI-Net become compositions instead of subclasses or copies. Cost: one
more concept and longer `state_dict` keys. Alternative: keep `compute_contributions` and add
helpers; cheaper, but F4 and F9 stay partly open.

**D4. Keep all the models?** _Recommended: yes._ Once each one is a block or a constructor, its cost
is its own computation. Alternative: move the recent or partial reproductions (`NODEGAM`, `NATT`,
`EviNAM`, `BayesNAM`) to an experimental package, or drop them; fewer lines to maintain, less useful
as a family.

**D5. Require `initialize`?** _Recommended: no._ The defaults are valid for inputs in `[-1, 1]`, the
documented assumption, and a required call needs one more piece of state. Alternative: raise on the
first forward of a model that was not initialized; it prevents the silent case of F6.

**D6. Remove the public `xainam.testing`?** _Recommended: yes._ It checks that a loss decreases,
which is not a feature of additive models. Alternative: keep it for users who write their own
blocks.

**D7. How does a user ask for `float64`?** _Recommended: with the dtype of the model and data_
(section 3.9): one rule and no new argument. Cost: a `float32` model has to be converted to get
`float64` statistics. Alternative: a `dtype` argument on each tool, which keeps the model in
`float32` but adds an argument and conversions to every tool.

## 9. Not covered

- CUDA: not available for the probes. MPS was the only accelerator.
- A scikit-learn style `fit`/`predict` wrapper, a feature schema and categorical preprocessing.
- Surfaces or plots for terms of order 3 and above (`HONAM` with `order >= 3`): they are ranked by
  the importances, not drawn.
- A concurvity warm-up, survival metrics, calibration metrics, new models.
- The California Housing gap (0.592 against 0.562, `benchmarks/README.md`): a matter of
  reproduction, independent of this design.

## Appendix: capability matrix on `main`

Probe: each model on 4 features (3 and the time for `TimeNAM`), centered, then each tool applied.
`ok` means it ran.

| Model                   | `GroupLasso`, `GaussianPrior` | `Laplace`                | main-effect curves |
| ----------------------- | ----------------------------- | ------------------------ | ------------------ |
| `NAM`                   | ok                            | ok                       | 4                  |
| `MultitaskNAM` (1 task) | ok                            | ok                       | 4                  |
| `NBM`                   | ok                            | `ValueError`             | 4                  |
| `NA2M`                  | ok                            | ok                       | 4                  |
| `NB2M`                  | ok                            | `ValueError`             | 4                  |
| `SPAM`                  | `NotImplementedError`         | `NotImplementedError`    | 4                  |
| `HONAM`                 | `NotImplementedError`         | `NotImplementedError`    | 4                  |
| `GrandSlamin`           | ok                            | `ValueError`             | 4                  |
| `ANOVATPNN`             | ok                            | ok                       | 4                  |
| `SplineNAM`             | ok                            | ok                       | 4                  |
| `GPNAM`                 | ok                            | ok                       | 4                  |
| `DNAMite`               | ok                            | ok                       | 4                  |
| `NATT`                  | `NotImplementedError`         | `NotImplementedError`    | 4                  |
| `NODEGAM`               | `NotImplementedError`         | `NotImplementedError`    | 4                  |
| `BayesNAM`              | ok                            | `ValueError`             | 4                  |
| `EviNAM`                | ok                            | `ValueError` (4 outputs) | 4                  |
| `TimeNAM`               | ok                            | ok                       | 0                  |

The other tools: `SmoothnessPenalty` runs on `SplineNAM` only (`TypeError` elsewhere), the gate
penalties on `GrandSlamin` only (`AttributeError`), `KLDivergencePenalty` on `BayesNAM` only
(`ValueError`). `MonotonicityPenalty` raises `TypeError` on `DNAMite` and `ValueError` on
`TimeNAM`. `purify` ran on all 17.

## Appendix: size of the package

Lines per package on `main`, with what the design does to them.

| Package        | Lines | Effect of the design                                               |
| -------------- | ----- | ------------------------------------------------------------------ |
| `models`       | 3047  | smaller per model; gains the blocks and the ensemble               |
| `explain`      | 1328  | loses the centering checks, gains surfaces and local contributions |
| `losses`       | 1192  | about the same                                                     |
| `shapes`       | 1148  | about the same, gains the multitask module                         |
| `penalties`    | 1051  | slightly smaller (one capability check)                            |
| `nn`           | 862   | unchanged                                                          |
| `training`     | 752   | smaller (no ensemble, no state copy)                               |
| `data`         | 685   | unchanged                                                          |
| `utils`        | 581   | smaller                                                            |
| `testing`      | 307   | removed                                                            |
| `interactions` | 293   | unchanged                                                          |
| `metrics`      | 160   | gains `concurvity`                                                 |
| `plot`         | 147   | gains the surfaces                                                 |

No line count is promised: the gate is the behaviour (sections 1 and 7).

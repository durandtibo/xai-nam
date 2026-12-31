# `xainam`: target state and the changes to reach it

This document describes the design that `xainam` should have, then the changes to make to the current
implementation (`main`, `05c204b`) to get there. The design follows the
[design properties](../docs/docs/dev/design.md) and the
[architecture guide](../docs/docs/dev/architecture.md). Its aim is a library that is easy to
maintain: **one data description, one block contract, one task, one predictor, one explanation**.
Breaking changes are accepted, and the future state is more important than the past one.

Evidence comes from probes and a throw-away prototype run on `main` (macOS, CPU, Python 3.14,
`torch` 2.16, scripts kept outside the repository). Items marked **[verified]** were reproduced;
**[reading]** comes from the code. Nothing in `src`, `tests` or `docs` was changed.

## Constraints

1. **Simple and easy to maintain.** A new concept must remove more than it adds. The target deletes
   the code that only works around the design (the mask threaded through every function, the
   capability protocols, the model classes that only choose a shape module, the overrides of
   `AdditiveModel` internals) instead of adding code next to it.
2. **Breaking changes are fine.** No alias, no deprecation period, no converter for saved states. The
   package is `0.0.1a0` and not on PyPI, so this is the cheapest moment.
3. **Same mathematics.** A model family computes after the change what it computes today, unless this
   document says otherwise. Golden tests check it.
4. **No slower than today.** `forward` and one epoch must not be slower than at `05c204b`.
5. **Plain PyTorch.** Everything stays an `nn.Module` that compiles and works in a user's own loop.

## 1. Properties of the package

`xainam` is a PyTorch library of additive models for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

These are the properties that the package should have. Each one is made true **by construction**, by
the object named in the last column, instead of by the discipline of each model and tool. **keep**:
holds today. **tighten**: holds only in part. **new**: not claimed today. Each property gets a gate
(section 8), as `design.md` requires.

### 1.1 Meaning

| Property              | Statement                                                                                                | Status  | Made true by     |
| --------------------- | -------------------------------------------------------------------------------------------------------- | ------- | ---------------- |
| Self-describing data  | A schema gives the name, the kind, the categories and the nullability of every feature.                  | new     | `Schema`         |
| Self-describing model | A model knows its schema and its task. Nothing that uses it asks for them again.                         | new     | `AdditiveModel`  |
| Columns checked       | A tool raises if the schema of the data is not that of the model. The same category has the same code.   | new     | `TableData`      |
| One missing rule      | A missing value is NaN in a nullable feature. A NaN elsewhere raises at the entry of a tool.             | new     | the engine       |
| Stated task           | One object gives the target, the loss, the batches, the link, the mean, the uncertainty and the metrics. | tighten | `Task`           |
| Terms by name         | A term is named by its features, `("age", "city")`, in every API, table and plot.                        | new     | `Schema`, blocks |
| Saved whole           | A file rebuilds the model, its schema and its task, without the code that built it and without pickle.   | new     | `save`, `load`   |

### 1.2 Model

| Property             | Statement                                                                                             | Status  | Made true by       |
| -------------------- | ----------------------------------------------------------------------------------------------------- | ------- | ------------------ |
| NAM-like only        | Every model is the sum above, with explicit terms. No post-hoc explainer of a black box.              | keep    | block contract     |
| Additive             | `outputs = intercept + contributions.sum(dim=1)`, with contributions `(rows, terms, outputs)`.        | keep    | the engine         |
| One model class      | A model is a schema, a task and a list of blocks. A named model is a function that builds them.       | new     | `AdditiveModel`    |
| Mixed features       | Every family takes numerical and categorical features. A pair it cannot compute raises at build time. | new     | builders, blocks   |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                              | keep    | the engine, blocks |
| Immutable structure  | The terms of a model never change. Pruning, extending and purifying return a new model.               | tighten | `select`           |
| Fitted once          | What depends on the data (scaling, bins, knots, intercept) is set once, by `initialize`.              | keep    | the engine         |
| Zero means no effect | Regularization and pruning only act on parameters whose value zero switches a term off.               | keep    | `Block.weights`    |

### 1.3 Explanation and uncertainty

| Property          | Statement                                                                                            | Status  | Made true by    |
| ----------------- | ---------------------------------------------------------------------------------------------------- | ------- | --------------- |
| One interface     | A model, an ensemble and a posterior give draws of contributions in the same way. Tools take any.    | new     | `Predictor`     |
| Fully explainable | Every term of order 1 or 2 can be evaluated, ranked and plotted, with its uncertainty if it has one. | tighten | `explain`       |
| Identifiable      | A reported effect does not depend on a shift that leaves the predictions unchanged.                  | new     | `explain`, task |
| Portable result   | An explanation is data: it can be saved, compared and plotted without the model.                     | new     | `Explanation`   |
| Raw units         | Features go in and come out in their own units and categories.                                       | tighten | encoder         |
| No stale state    | An explanation is computed from the current parameters and the data that it receives.                | keep    | `explain`       |

### 1.4 Training and execution

| Property          | Statement                                                                              | Status  | Made true by |
| ----------------- | -------------------------------------------------------------------------------------- | ------- | ------------ |
| Fail before work  | A bad argument raises before any training and leaves the model as it was.              | tighten | `fit`        |
| No silent failure | A training that diverges raises. A default never makes a training useless.             | keep    | `fit`        |
| Trainable         | Every model trains with `fit` on its task, for any number of features and rows.        | tighten | task matrix  |
| Pay for use       | A pruned term costs nothing. Training reads batches, so data need not fit in memory.   | new     | `select`     |
| Pure evaluation   | Only `forward` and `fit` depend on the mode of a model. The rest records no gradient.  | keep    | `Predictor`  |
| Compilable        | Models and task losses compile without a graph break, and models export.               | keep    | tensor-only  |
| One device rule   | A function that takes data moves the data to the model, never the model to the data.   | keep    | the engine   |
| Reproducible      | Randomness comes from `torch` generators; the same run on a CPU gives the same result. | keep    | generators   |

### 1.5 Code and documentation

| Property          | Statement                                                                              | Status  | Made true by   |
| ----------------- | -------------------------------------------------------------------------------------- | ------- | -------------- |
| One way           | One implementation and one public way per concern.                                     | tighten | review         |
| Few concepts      | Schema, block, task, model, predictor, explanation. A new idea fits one of them.       | new     | review         |
| Extensible        | A new variant is one block or one task. It edits no engine, trainer or explanation.    | tighten | full contracts |
| Strict arguments  | Wrong types, ranges and shapes are rejected with the name of the argument.             | keep    | unit tests     |
| Light and layered | Required: `torch`, `coola`, `rich`. Optional libraries are lazy. Packages are layered. | keep    | `lint-imports` |
| Typed, documented | Type hints everywhere; public objects have docstrings with runnable examples.          | keep    | CI             |

**Not guaranteed**, and documented as such: causality; a unique split between a pair and its main
effects when they are trained jointly; term isolation in training mode (annealing of the trees, batch
normalization); monotonicity, which is a penalty and not a constraint; equality across devices or
exact repeats on a GPU; robustness of the min-max scaling to outliers; a check of the values in
`forward`.

## 2. What differs today

Findings S1 to S10 are limits of the design: fixing one function does not remove them.

| #   | Finding                                                                                                                                                                                                                                                                                                                   | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| S1  | **The meaning of the data is in no object.** `TabularData` has the names and categories, and the model drops them. Columns in another order are predicted without an error: two rows predicted `[0.99, 2.04]` give `[10.15, 27.42]` with the columns swapped.                                                             | **[verified]** |
| S2  | **Missingness is a second tensor threaded everywhere**: 154 `missing`-like annotations in 33 files. A model handles it natively, by `missing_values=True`, or not at all (`handles_missing`, `handled_terms`, `replaced_terms`), and `MissingIndicatorImputer` is a fourth way.                                           | **[verified]** |
| S3  | **Two implementations of the tasks.** #246 added `xainam.tasks`, and no other module of `src` imports it: `fit`, `explain` and `prune_terms` still take a loss. `fit(..., loss=Binary())` raises `AttributeError`.                                                                                                        | **[verified]** |
| S4  | **17 subclasses of `AdditiveModel`**, most of which only choose a shape module. Options differ between them (`pairs`, `activation`, `missing_values`), and a mix such as spline main effects with MLP pairs needs hand-built blocks.                                                                                      | **[reading]**  |
| S5  | **Categorical features exist only in `NATT`.** Other models read the codes as numbers: the curve of a 3-category feature is drawn at `0, 0.5, 1, 1.5, 2`. `NATT` joins all categorical features in one term, so with 3 of them `shape_curves` returns only the numerical feature.                                         | **[verified]** |
| S6  | **`AdditiveModel` does everything** (1,162 lines with docstrings): scaling, missing values, activation, gates hook, switching off, dropout, batching, devices, initialization, weight transfer. `Ensemble`, `PurifiedModel`, `EviNAM`, `NATT` override its internals, and `fit` rejects or cannot use some of the result. | **[reading]**  |
| S7  | **Optional contracts.** A block may have term parameters, roughness, gates, KL, linear features: 266 lines of `capabilities.py` probe them, and a penalty or trainer fails at run time on a model without one.                                                                                                            | **[reading]**  |
| S8  | **A `state_dict` holds weights only**, checked by JSON stored in a byte buffer. The constructor arguments needed to rebuild the model (`hidden_sizes`, for example) are not in the file.                                                                                                                                  | **[verified]** |
| S9  | **Terms are never removed.** A switched-off term is still computed: `forward` of 30 features with all 435 pairs takes 54 ms, 50 ms with the pairs switched off, 3.5 ms without them.                                                                                                                                      | **[verified]** |
| S10 | **Uncertainty comes from three differently named methods** joined by a `samples=` callback, and the joining code checks the shape that the callback returns.                                                                                                                                                              | **[reading]**  |

Defects of behaviour, all reproduced:

| #  | Defect                                                                                                                                                                                | Removed by step |
| -- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| F1 | Metrics receive the link scale: `accuracy` raises on a binary task, and `rmse` of a trained binary model is 40.8 (0.05 on probabilities).                                             | 1               |
| F2 | `to_tensors` gives class indices and `CrossEntropyLoss` wants one-hot targets.                                                                                                        | 1               |
| F3 | `EviNAM(num_classes=3)` trains with `CrossEntropyLoss` without an error.                                                                                                              | 1               |
| F4 | `DiscreteTime` with the same arguments has 10 outputs on one dataset and 4 on another, so the number of outputs of the model depends on the data.                                     | 1               |
| F5 | Multiclass importance depends on an arbitrary shift: adding a per-row value to every class of one term leaves the probabilities unchanged and moves its importance from 0.006 to 2.6. | 8               |
| F6 | `MonotonicityPenalty` constrains main effects only (documented). With a pair, the prediction still decreases by 3.9 along the constrained feature after training with weight 100.     | 9               |

Two more from reading: `sample_risk_sets` draws the controls once, before training, so every epoch
sees the same ones; and `train_gaminet` computes residuals as `target - mean`, which needs one-hot
targets for a multiclass task.

What is already right and must not regress: the single path of `forward`, the term blocks, grouped
layers, the shape modules, the scaling inside the model and its precision, the device rule, the
per-row task losses, pure evaluation, compilation and export, the layering, and the contract tests
over a registry.

## 3. Target architecture

```text
frame ──> Schema + TableData
                 │
                 v
   AdditiveModel(schema, task, blocks)
     encode ─> blocks ─> missing rule ─> task activation ─> gates ─> intercept
                 │
   fit, prune, extend                  Ensemble, Laplace, variational draws
                 │                                  │
                 └──────────> Predictor <───────────┘
                                  │
                       explain(predictor, data) ──> Explanation ──> plot, table, save
```

### 3.1 Schema and data

```python
Schema([Numeric("age"), Numeric("income", nullable=True), Categorical("city", ("a", "b"))])
TableData(schema, features, target=None, weight=None)

schema = Schema.infer(frame, features=["age", "income", "city"])
train = TableData.from_frame(frame, schema, target="churn")
new = TableData.from_frame(other_frame, model.schema)  # same codes, checked columns
```

- `features` stays one floating point tensor `(rows, columns)`, so compilation and export do not
  change. A category is its code and a missing value is NaN.
- A tool takes `TableData` and compares its schema with that of the model. `forward` takes the tensor
  and checks the shape and dtype only.
- An unseen category is read as missing, and raises if the feature is not nullable.
- `initialize`, `fit` and every tool reject a NaN in a feature that is not nullable, so a `0 / 0`
  upstream is still caught, unless the feature was declared nullable.
- `from_frame` is the only reader of data frames. `to_tensors`, `TabularData`, `split_data` and the
  `missing` field are replaced.

### 3.2 One block contract

Every block has the whole contract, with defaults in the base class. There is no capability probing.

```python
class Block(nn.Module, ABC):
    terms: tuple[tuple[str, ...], ...]

    def forward(self, values) -> Tensor: ...  # (rows, len(terms), outputs); values are finite
    def initialize(self, values, observed, *, generator=None): ...  # default: nothing
    def weights(self) -> list[tuple[Tensor, Tensor]]: ...  # (weight, term of each of its rows)
    def select(self, terms) -> "Block": ...  # a new block with these terms only
    def roughness(self) -> Tensor: ...  # one value per term, default zeros
    def kl(self) -> Tensor: ...  # default zero
    def config(self) -> dict: ...  # enough to rebuild it, JSON types
```

A block with parameters shared between terms (`spam`, `honam`, trees) keeps them and returns the
selected columns from `select`. Every other block slices its grouped layers, so the cost falls with
the number of terms.

### 3.3 The engine

The model is small: it owns the order of the operations and nothing about any family.

```python
def forward(self, x):
    observed = ~torch.isnan(x)
    values = torch.where(observed, self.encoder(x), 0.0)  # blocks never see NaN
    c = torch.cat([block(values) for block in self.blocks], dim=1)
    c = self.missing_rule(c, observed)  # learned effect or NaN, per term
    c = self.task.activate(c)
    if self.gates is not None:
        c = c * self.gates().unsqueeze(-1)
    c = self.term_dropout(c)
    return AdditiveOutput(self.intercept + c.sum(dim=1), c)
```

- **One missing rule, owned by the engine.** A term that reads a missing value of a nullable feature
  gives a learned constant of that term; a NaN in another feature gives NaN, without a data-dependent
  branch. Blocks no longer declare `handles_missing`, and no model needs `missing_values=True`. A
  parameter is allocated only for the terms that have a nullable feature.
- The engine takes the missing flags of a term from the column indices of its block. A dense
  `(rows, terms, features)` mask, as today, is slower with many terms (section 6).
- A pair with one missing feature gives the constant of the pair: what the observed feature says is
  carried by its main effect. The missing bin of `DNAMite` is removed, because for a main effect it
  is already a constant.
- The encoder is the min-max scaling of today, applied to the numerical columns only, so
  `MinMaxScaler` leaves the public API. Another transform is a later extension of the schema.
- `model(x)` returns outputs on the link scale, for training. `model.predict(data)` returns the mean.

### 3.4 Feature kinds

Categorical features are handled by two small blocks that every family shares, so no family needs its
own categorical code and nothing is one-hot encoded.

| Term                                | Block                                                                  |
| ----------------------------------- | ---------------------------------------------------------------------- |
| numerical, or numerical x numerical | the block of the family (MLP, basis, spline, Fourier, tensor product)  |
| categorical                         | `TableTerms`: a lookup table, one row per category                     |
| categorical x categorical           | `TableTerms` over the crossed codes                                    |
| categorical x numerical             | `ByCategoryTerms`: the block of the family with one curve per category |

The joint blocks (`spam`, `honam`, `node_gam`) compute numerical terms, add `TableTerms` for the
categorical main effects, and raise on a pair with a categorical feature. `natt` keeps its attention
block, whose one term is all the categorical features.

### 3.5 Tasks

`Task` of today replaces the losses, the `HasMean` protocol and the logic of `EviNAM`, and gets what
the tools need from it:

| Member                                 | Today           | Used by                             |
| -------------------------------------- | --------------- | ----------------------------------- |
| `validate_target`, `loss` (per row)    | exists          | `fit`, `prune`                      |
| `activate`, `activate_intercept`       | exists          | the engine                          |
| `predict`, `uncertainty`               | exists          | `predict`, `explain`                |
| `initialize(target)`                   | exists          | `initialize` (intercept)            |
| `batches(data, batch_size, generator)` | `split_batches` | `fit`                               |
| `metrics()`                            | new             | `fit` (defaults, on the mean scale) |
| `residuals(outputs, target)`           | new             | screening                           |
| `canonical(contributions)`             | new             | `explain`                           |
| `curvature(outputs, target)`           | new             | `laplace`; most tasks raise         |

- `batches` yields `(features, target, weight)`. `CoxTime` samples new risk sets at every epoch and
  writes the time column, so `sample_risk_sets` is no longer a step of the user.
- `DiscreteTime` has `num_eval_times` outputs whatever the data; the times and the censoring
  distribution are fitted by `initialize`, not by the constructor.
- `canonical` centres the contributions across classes for `Multiclass`, and is the identity
  elsewhere.
- Another loss is a subclass that overrides `loss`.

### 3.6 One predictor interface

```python
class Predictor(Protocol):
    schema: Schema
    task: Task
    terms: tuple[tuple[str, ...], ...]

    # Returns intercepts (draws, outputs) and contributions (draws, rows, terms, outputs).
    def samples(self, features) -> tuple[Tensor, Tensor]: ...
```

- A model has one draw. `Ensemble(models)` has one per member and is no longer a model that cannot
  train; members may have different terms (an absent term is zero).
- `laplace(model, data, num_samples=..., generator=...)` and `variational(model, num_samples=...,
  generator=...)` **freeze their draws when they are built**. The same call on another batch uses the
  same draws, so a tool can stream batches without knowing where the uncertainty comes from.
- The predictor evaluates in evaluation mode without gradients and restores the modes. It is the one
  place that does.

### 3.7 Explanations as data

```python
explanation = explain(predictor, reference, terms=None, num_points=100)
explanation[("age", "city")]  # axes, mean, std, missing effect
explanation.importance  # one value per term and output
explain_rows(predictor, rows, reference)  # local contributions and baseline
```

- Every effect is centred over the rows of `reference`, and over the classes through
  `task.canonical`. The canonical form changes the report, never the predictions.
- A categorical axis is its categories, never an interpolated code.
- `plot(explanation)` and `table(explanation)` never read the model. Two explanations can be
  compared, for example before and after retraining.
- Terms of order 3 or more keep their importance and local contributions, without a surface.

### 3.8 Structural changes return new models

| Today                                              | Target                                                                       |
| -------------------------------------------------- | ---------------------------------------------------------------------------- |
| `switch_off`, `switch_on`, `active`, `constants`   | `model.select(terms, reference)`: the mean of a dropped term joins an offset |
| `prune_terms(model, ...)`                          | `prune(model, train, val)`: returns `model.select(...)`                      |
| `copy_terms`, `build` callbacks of `train_gaminet` | `model.extend(blocks)`: keeps the trained blocks and adds new ones           |
| `PurifiedModel`, a subclass with overrides         | `purify(model, data)`: an `AdditiveModel` with a correction block            |

### 3.9 Training

```python
fit(
    model, train, *, val=None, penalties=(), metrics=None, optimizer=torch.optim.Adam,
    scheduler=None, terms=None, max_epochs=100, batch_size=1024, patience=None,
    callbacks=(), generator=None,
)  # -> History(records, best_epoch)
```

- `train` is a `TableData` or a re-iterable of `TableData` batches. With batches, the user first calls
  `model.initialize` on a sample.
- `terms=` trains a subset. It replaces the `requires_grad` changes of GAMI-Net, which becomes about
  five calls: `fit`, `prune`, `screen`, `extend`, `fit`.
- `optimizer` is a factory, so no option of an optimizer becomes an option of `fit`.
- Divergence restores the initial state, as today.
- `fit_ridge` becomes `fit_exact` for the blocks that are linear in their weights.
- Mixed precision and several devices use a user's own loop, which a plain module and a per-row loss
  allow. `xainam` does not wrap them.

### 3.10 Penalties

A penalty is `penalty(model, output) -> scalar` and reads only `output.contributions`,
`block.weights()`, `block.roughness()`, `block.kl()` and `model.gates`. So every penalty works on
every model, or gives zero where the quantity does not exist, except the gate penalties, which raise
on a model without gates. `MonotonicityPenalty` takes the gradient of the whole prediction at the
rows of the batch, so it also covers the pairs that contain the feature; it stays a penalty (F6).

### 3.11 Persistence

`save(model, path)` writes a format version, the schema, the task, the configuration of each block and
the `state_dict`. `load` rebuilds them from a `coola.registry.Registry` of the built-in blocks and
tasks, with `weights_only=True`; a custom block or task is registered with one decorator.
`get_extra_state` replaces the byte buffer of `save_config`, so a `state_dict` still refuses a module
that computes something else.

### 3.12 Extension points

| To add               | Write                           | Register                        |
| -------------------- | ------------------------------- | ------------------------------- |
| a shape of functions | a `Block`                       | for `load`, in `tests/registry` |
| a problem or a loss  | a `Task` subclass               | for `load`, in the task tests   |
| a source of draws    | a `Predictor`                   | in the predictor tests          |
| a regularization     | a function of `(model, output)` | nothing                         |
| a named architecture | a function that returns a model | nothing                         |

### 3.13 Packages

```text
viz        plot, table, log
explain    explain, explain_rows, purify, concurvity report
train      fit, fit_exact, penalties, prune, gaminet, screening
predict    Predictor, Ensemble, laplace, variational
io         save, load
models     AdditiveModel, builders
blocks     term blocks (today's shapes and blocks)
tasks      tasks and metrics
nn         layers
data       Schema, TableData, synthetic data
utils
```

A package only imports the packages below it. `testing` stays apart.

### What is deliberately not proposed

- **A configuration language or a component framework.** Builders are Python functions.
- **A scikit-learn estimator, `model.fit`, or a dependency on a training framework.**
- **Data frames inside `forward`.** It takes a tensor.
- **A second way during the migration.** Each step removes what it replaces.

## 4. Public API after the change

```python
data = TableData.from_frame(frame, Schema.infer(frame, features=features), target="churn")
train, val = data.split([8000, 2000], generator=generator)

model = nam(data.schema, Binary(), pairs=[("age", "city")])
history = fit(model, train, val=val, patience=10)  # default metrics of the task
model = prune(model, train, val)

model.predict(val)  # probabilities
explanation = explain(model, train)
plot(explanation)

save(model, "churn.pt")
model = load("churn.pt")
```

No mask, no names, no scaler, no loss and no number of outputs is given twice.

| Today                                                                                             | Target                                                 |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `NAM(num_features=3, num_outputs=1, pairs=...)`                                                   | `nam(schema, task, pairs=...)`                         |
| `NBM`, `SplineNAM`, `GPNAM`, `DNAMite`, `ANOVATPNN`                                               | `nbm`, `spline_nam`, `gp_nam`, `dnamite`, `anova_tpnn` |
| `SPAM`, `HONAM`, `NODEGAM`, `NATT`, `MultitaskNAM`                                                | `spam`, `honam`, `node_gam`, `natt`, `multitask_nam`   |
| `TimeNAM`                                                                                         | `time_nam`: terms `(feature, "time")`                  |
| `BayesNAM`                                                                                        | `bayes_nam`, explained with `variational`              |
| `EviNAM`                                                                                          | `nam(schema, EvidentialRegression())`                  |
| `GrandSlamin`                                                                                     | `nam(..., gates=Gates(heredity=...))`                  |
| `features, target, missing`, `val_*`                                                              | `TableData`                                            |
| losses                                                                                            | tasks                                                  |
| `model.predict` (link scale)                                                                      | `model.predict` (mean)                                 |
| `compute_contributions`, `compute_mean_contributions`                                             | `predictor.samples`, `explain_rows`                    |
| `member_contributions`, `sample_contributions`, `samples=`                                        | `Predictor`                                            |
| `shape_curves`, `shape_surfaces`, `feature_importance`, `group_importance`, `local_contributions` | `explain`, `explain_rows`                              |
| `plot_shape_curves`, `plot_shape_surfaces`, the four tables                                       | `plot(explanation)`, `table(explanation)`              |
| `switch_off`, `prune_terms`, `copy_terms`                                                         | `select`, `prune`, `extend`                            |
| `state_dict` and the constructor call                                                             | `save`, `load`                                         |
| `MinMaxScaler`, `MissingIndicatorImputer`, `scaler`                                               | the encoder; removed from the API                      |

`is_loss_decreasing` and its two variants stay public in `xainam.testing`.

## 5. What becomes of the current modules

| Module today                                | Target                                                                 |
| ------------------------------------------- | ---------------------------------------------------------------------- |
| `data/core`, `data/tensors`                 | `Schema`, `TableData`                                                  |
| `data/missing`, `utils/missing`             | removed; the rule is in the engine                                     |
| `data/preprocessing`                        | the encoder of the model                                               |
| `data/survival`                             | private helpers of the survival tasks                                  |
| `shapes/*`, `models/blocks`                 | `blocks`, one contract                                                 |
| `models/additive`                           | a small engine; batching and devices move to `predict`                 |
| the 14 other model modules                  | builder functions, plus the blocks of HONAM, SPAM, trees and attention |
| `models/ensemble`, `explain/laplace`        | `predict`                                                              |
| `losses/*`                                  | removed                                                                |
| `metrics`                                   | with the tasks; `concurvity` with the penalties                        |
| `interactions`                              | `train/screening`                                                      |
| `explain/shape`, `importance`, `local`      | `explain`                                                              |
| `explain/pattern`, `purification`           | `explain`, on a `Predictor` and a task                                 |
| `plot`, `report`                            | `viz`                                                                  |
| `utils/capabilities`, `parameters`, `state` | removed with the block contract and `get_extra_state`                  |

## 6. Evidence: a prototype

A script of about 200 lines on the grouped layers and tasks of `main`: a model with the engine of 3.3,
`MLPTerms`, `TableTerms`, `ByCategoryTerms`, `select` and a configuration per block. The data have
2 numerical features, 2 categorical ones, 10 % of missing values in one feature, and the three kinds
of pairs. All **[verified]**.

| Check                                                              | Result                          |
| ------------------------------------------------------------------ | ------------------------------- |
| Mixed features and missing values, regression (noise 0.1)          | test RMSE 0.108                 |
| Same blocks with `Binary` and `Multiclass`                         | loss 0.70 to 0.13, 1.07 to 0.13 |
| `outputs` equals intercept plus contributions                      | yes                             |
| `select` of a block gives the same values for the kept terms       | yes                             |
| `torch.compile`, `fullgraph=True`, `aot_eager`                     | same outputs                    |
| `torch.export` with a dynamic batch                                | same outputs                    |
| Rebuilt from the saved configuration with `weights_only=True`      | identical outputs               |
| Softmax shift: raw importance moves, canonical importance does not | yes                             |

Cost of `forward` on 1,024 rows and 30 features (median, shared machine, noisy between runs):

| Model                               | `main`        | Prototype     |
| ----------------------------------- | ------------- | ------------- |
| main effects                        | 3.1 to 3.5 ms | 2.7 to 2.8 ms |
| all 435 pairs                       | 45 to 54 ms   | 42 to 49 ms   |
| 20 of the 435 pairs, after `select` | about 50 ms   | 7 ms          |

The first prototype used the dense missing mask and was slower with all pairs (48 to 97 ms), hence
the column indices of 3.3.

Not prototyped, and the main risks:

- `ByCategoryTerms` with a high cardinality: memory grows with `categories x outputs` per pair;
- `select` of the joint blocks, and the trees with the engine's missing rule;
- the intercept and draws of the evidential and survival tasks;
- the golden comparison with today's models;
- `fit` on batches that do not fit in memory, `inductor`, CUDA and MPS.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked. Each leaves `main` working and releasable, and
updates the documentation and this table. Before a model class is replaced, a test copies its weights
into the new blocks and compares the outputs.

| Step | Change                                                                                                                | Removes   | Breaking |
| ---- | --------------------------------------------------------------------------------------------------------------------- | --------- | -------- |
| 0    | Earlier fixes of pure evaluation, `scaler=`, target width and last batch; the tasks (#242 to #246).                   | done      | yes      |
| 1    | Models hold their task; `fit`, pruning and the explanations use it; delete the losses; F4 (#249).                     | S3, F1-F4 | yes      |
| 2    | `Block` contract: `weights`, `roughness`, `kl` and delete `capabilities.py` (#250); `select` (#251); `config` (#253). | S7        | yes      |
<<<<<<< HEAD
| 3    | `Schema` and `TableData` (#254); then the engine's missing rule; delete masks and the imputer.                                  | S1, S2    | yes      |
| 4    | `TableTerms` and `ByCategoryTerms`; categorical pairs.                                                              | S5        | no       |
| 5    | One `AdditiveModel` and builders (one PR per family, the class goes with its builder).                              | S4, S6    | yes      |
| 6    | `select`, `prune`, `extend`, `purify` return new models.                                                            | S9        | yes      |
| 7    | `save` and `load`.                                                                                                  | S8        | yes      |
| 8    | `Predictor`, `Explanation`, canonical form, `viz`.                                                                  | S10, F5   | yes      |
| 9    | `fit` on batches, optimizer factory, `terms=`; GAMI-Net and monotonicity on top of it.                              | F6        | yes      |
| 10   | New package layout, guides, model pages, migration page.                                                            | old paths | yes      |
=======
| 3    | `Schema` and `TableData`; the engine's missing rule; delete masks and the imputer.                                    | S1, S2    | yes      |
| 4    | `TableTerms` and `ByCategoryTerms`; categorical pairs.                                                                | S5        | no       |
| 5    | One `AdditiveModel` and builders (one PR per family, the class goes with its builder).                                | S4, S6    | yes      |
| 6    | `select`, `prune`, `extend`, `purify` return new models.                                                              | S9        | yes      |
| 7    | `save` and `load`.                                                                                                    | S8        | yes      |
| 8    | `Predictor`, `Explanation`, canonical form, `viz`.                                                                    | S10, F5   | yes      |
| 9    | `fit` on batches, optimizer factory, `terms=`; GAMI-Net and monotonicity on top of it.                                | F6        | yes      |
| 10   | New package layout, guides, model pages, migration page.                                                              | old paths | yes      |
>>>>>>> feat/block-config

Steps 1 and 2 are useful on their own and come first: step 1 ends the duplication that `main` has now.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply. Every property of section 1 has a gate:

- **Block contract**, over every block: shape, isolation, zero weights mean no effect, `select` keeps
  the values, `config` rebuilds it, compile, export.
- **Engine**: additivity; the missing rule (nullable, not nullable, pair with one and two missing);
  `forward` records no data-dependent branch.
- **Schema**: swapped columns, unknown category and undeclared NaN raise; the codes at inference are
  those of training.
- **Task contract**, over every task: target checks, per-row loss, batches, metrics on the mean scale,
  number of outputs independent of the data.
- **Task matrix**: every builder with every task and every kind of feature trains, or raises before
  training.
- **Predictor contract**: a model, an ensemble, a Laplace and a variational posterior are explained
  by the same test; the draws are the same for two calls and for any batch size.
- **Explanation**: additivity of `explain_rows`; invariance to the softmax shift (regression test of
  F5); a saved explanation plots without the model.
- **Persistence**: save and load of every builder in a new process.
- **Equivalence**: the golden comparisons of step 5, deleted with the last old class.
- **Recovery**: the tests on synthetic data with known shape functions, unchanged in what they ask.
- **End to end**: a data frame with categorical and missing values through `fit`, `prune`, `explain`,
  `save` and `load`, without patching.
- **Performance**: a benchmark of `forward` (main effects, all pairs, after `prune`) and of one epoch,
  not slower than `05c204b`.

## 9. Decisions

The maintainer accepted these on 2026-12-31. Those marked **reverses** undo a property or choice of
today.

**D1. NaN is the missing marker, with nullable features** (**reverses** the explicit mask). The
declaration keeps what the mask protected: a NaN in other features still raises. It does not catch a
NaN bug in a nullable feature.

**D2. A missing value gives one constant per term** (**reverses** the native handling of the
blocks). One rule replaces three, but a pair with one missing feature no longer depends on the other
one.

**D3. A nullable feature without missing values in training is accepted.** `initialize` accepts it
and `fit` logs a warning. Its constant stays zero, the value of an average term only if the term is
centred.

**D4. Categorical features are in scope** (**reverses** "numerical for now").

**D5. The model holds its task.** Changing the task of a trained model means building a model and
copying the blocks.

**D6. Builder functions replace the model classes.** `isinstance(model, NAM)` stops working and the
documentation is per builder.

**D7. Multiclass targets are class indices only.** Soft labels need a custom task.

**D8. Reported effects are centred across classes.** It changes the reported contributions of
multiclass models, not their predictions.

**D9. All the steps of section 7 are done,** before a first release fixes the API.

## 10. Not covered

- Terms of order 3 or more in surfaces and purification.
- Survival curves and a concordance index, although the survival tasks give a place for them.
- Hard shape constraints (monotone or convex by construction): a later `Block`.
- Quantile or other input transforms: a later field of the schema.
- A batched screening of pairs: `interaction_strength` takes 6.1 s for 200 features and 10,000 rows
  **[verified]**.
- Training the members of an ensemble together.
- Text, image and time series inputs.
- Accuracy on real datasets: the library has synthetic datasets only.

# `xainam`: target state and the changes to reach it

This document describes the design that `xainam` should have, then the changes to make to the current
implementation (`main`, `6ebce17`) to get there. The design follows the
[design properties](../docs/docs/dev/design.md) and the
[architecture guide](../docs/docs/dev/architecture.md). Its aim is a small library that is easy to
maintain: **a model is a schema, a task and a list of terms; one engine computes it; one predictor
interface explains it**. Breaking changes are accepted, and the future state is more important than
the past one.

It replaces the target state of #248. The decisions D1 to D9 that the maintainer accepted there still
hold (section 9). Its steps that have landed (#249 to #259) are the starting point. Four proposals are
new and need a decision (D10 to D13).

Evidence comes from probes and a throw-away prototype run on `main` (macOS, CPU, Python 3.14,
`torch` 2.16, scripts kept outside the repository). Items marked **[verified]** were reproduced;
**[reading]** comes from the code. Nothing in `src`, `tests` or `docs` was changed.

## 1. Properties of the package

`xainam` is a PyTorch library of additive models for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

where a term `S` is a tuple of features. These are the properties the package should have. Each one is
made true **by construction**, by the object in the last column, not by the discipline of each model
and tool. **keep**: holds today. **tighten**: holds in part. **new**: not claimed today. Each one needs
a gate (section 8), as `design.md` requires.

### 1.1 Meaning

| Property              | Statement                                                                                                 | Status  | Made true by    |
| --------------------- | --------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| Self-describing data  | A schema gives the name, kind, categories and nullability of every feature.                               | keep    | `Schema`        |
| Self-describing model | A model knows its schema, task and terms. Nothing that uses it asks for them again.                       | tighten | `AdditiveModel` |
| Columns checked       | A tool raises if the schema of the data is not that of the model. A category has one code.                | new     | `TableData`     |
| Categories respected  | A category is never read as a number: no scaling, ordering, interpolation or merging.                     | new     | encoder, blocks |
| One missing rule      | A missing value is NaN in a nullable feature. A NaN elsewhere raises at the entry of a tool.              | keep    | the engine      |
| Stated task           | One object gives the target, loss, batches, link, mean, uncertainty and metrics.                          | tighten | `Task`          |
| Terms by name         | A term is named by its features, `("age", "city")`, in every API, table and plot.                         | new     | `Term`          |
| Saved whole           | A file rebuilds the model, its schema, task and terms, without the code that built it and without pickle. | new     | `save`, `load`  |

### 1.2 Model

| Property             | Statement                                                                                     | Status  | Made true by       |
| -------------------- | --------------------------------------------------------------------------------------------- | ------- | ------------------ |
| NAM-like only        | Every model is the sum above, with explicit terms. No post-hoc explainer of a black box.      | keep    | block contract     |
| Additive             | `outputs = intercept + contributions.sum(dim=1)`, contributions `(rows, terms, outputs)`.     | keep    | the engine         |
| Declared structure   | A model is the list of its terms. What is built is what was declared, in the declared order.  | new     | `Term`             |
| Composable           | Each term chooses its kind of function. Any kinds, orders and feature types mix in one model. | new     | `Term`, the engine |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                      | keep    | the engine, blocks |
| Immutable structure  | The terms of a model never change. Selecting, extending and purifying return a new model.     | tighten | `select`, `extend` |
| Fitted once          | What depends on the data (scaling, bins, knots, intercept) is set once, by `initialize`.      | keep    | the engine         |
| Zero means no effect | Regularization and pruning only act on parameters whose value zero switches a term off.       | keep    | `Block.weights`    |

### 1.3 Explanation and uncertainty

| Property          | Statement                                                                                     | Status  | Made true by    |
| ----------------- | --------------------------------------------------------------------------------------------- | ------- | --------------- |
| One interface     | A model, an ensemble and a posterior give draws of contributions in the same way.             | new     | `Predictor`     |
| Fully explainable | Every term of order 1 or 2 can be evaluated, ranked and plotted, with its uncertainty if any. | tighten | `explain`       |
| Identifiable      | A reported effect does not depend on a shift that leaves the predictions unchanged.           | new     | `explain`, task |
| Portable result   | An explanation is data: it can be saved, compared and plotted without the model.              | new     | `Explanation`   |
| Raw units         | Features go in and come out in their own units and categories.                                | tighten | encoder         |
| No stale state    | An explanation is computed from the current parameters and the data it receives.              | keep    | `explain`       |

### 1.4 Training and execution

| Property          | Statement                                                                              | Status  | Made true by    |
| ----------------- | -------------------------------------------------------------------------------------- | ------- | --------------- |
| Fail before work  | A bad argument raises before any training and leaves the model as it was.              | tighten | `fit`           |
| No silent failure | A training that diverges raises. An argument or a field of the data is never ignored.  | tighten | `fit`           |
| Trainable         | Every model trains with `fit` on its task, for any number of features and rows.        | tighten | task matrix     |
| Pay for use       | A dropped term costs nothing. Training reads batches, so data need not fit in memory.  | new     | `select`, `fit` |
| Pure evaluation   | Only `forward` and `fit` depend on the mode of a model. The rest records no gradient.  | keep    | `Predictor`     |
| Compilable        | Models and task losses compile without a graph break, and models export.               | keep    | tensor-only     |
| One device rule   | A function that takes data moves the data to the model, never the model to the data.   | keep    | the engine      |
| Reproducible      | Randomness comes from `torch` generators; the same run on a CPU gives the same result. | keep    | generators      |

### 1.5 Code and documentation

| Property          | Statement                                                                              | Status  | Made true by   |
| ----------------- | -------------------------------------------------------------------------------------- | ------- | -------------- |
| One way           | One implementation and one public way per concern.                                     | tighten | review         |
| Few concepts      | Schema, term, block, task, model, predictor, explanation. A new idea fits one of them. | new     | review         |
| Extensible        | A new variant is one kind or one task. It edits no engine, trainer or explanation.     | tighten | full contracts |
| Strict arguments  | Wrong types, ranges and shapes are rejected with the name of the argument.             | tighten | unit tests     |
| Light and layered | Required: `torch`, `coola`, `rich`. Optional libraries are lazy. Packages are layered. | keep    | `lint-imports` |
| Typed, documented | Type hints everywhere; public objects have docstrings with runnable examples.          | keep    | CI             |

**Not guaranteed**, and documented as such: causality; a unique split between a pair and its main
effects when they are trained jointly; term isolation in training mode (annealing of the trees, batch
normalization); monotonicity, which is a penalty and not a constraint; equality across devices or
exact repeats on a GPU; robustness of the min-max scaling to outliers; a check of the values in
`forward`.

## Constraints

1. **Simple and easy to maintain.** A new concept must remove more than it adds. The target deletes
   the code that only works around the design instead of adding code next to it.
2. **Breaking changes are fine.** No alias, no deprecation period, no converter for saved states. The
   package is `0.0.1a0` and not on PyPI, so this is the cheapest moment.
3. **Same mathematics.** A model family computes after the change what it computes today, unless this
   document says otherwise. Golden tests check it.
4. **No slower than today.** `forward` and one epoch must not be slower than at `6ebce17`.
5. **Plain PyTorch.** Everything stays an `nn.Module` that compiles and works in a user's own loop.

## 2. Review of the current implementation

### 2.1 What is right and must not regress

- The single path of `forward`, and the contributions as the only thing penalties and tools read.
- Grouped layers: many small networks are one operation.
- The task object: per-row loss, no loss argument anywhere (#246, #249).
- One block contract with defaults, no capability probing (#250).
- `Schema` held by the model, and one missing rule owned by the engine (#254, #256, #259).
- The scaling inside the model and its precision, the device rule, pure evaluation.
- Compilation and export, the layering contracts, the contract tests over a registry, the property
  and recovery tests.

### 2.2 Limits of the design

Fixing one function does not remove these.

| #   | Finding                                                                                                                                                                                                                                                                                                                           | Status         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| S1  | **Two data paths, and the new one is a dead end.** `TableData` is read by no module outside `data`: `fit(model, data)` raises `TypeError`, `predict(data)` raises `AttributeError`. `TabularData`, `to_tensors` and `split_data` remain beside it.                                                                                | **[verified]** |
| S2  | **Categories are numbers** in every family but `NATT`. The curve of a 3-category feature is drawn at `0, 0.5, 1, 1.5, 2`; `predict` accepts code 7 (returns -21.6) and code -2.5.                                                                                                                                                 | **[verified]** |
| S3  | **Columns are not checked**, since tools take bare tensors: two rows predicted `[2.98, 0.52]` give `[0.99, 2.07]` with the columns swapped.                                                                                                                                                                                       | **[verified]** |
| S4  | **The family is a class.** 14 model classes mostly choose a shape module, and `Ensemble` and `PurifiedModel` are two more subclasses. A class fixes what a term can be: `SplineNAM`, `GPNAM`, `DNAMite` and `NODEGAM` have no pairs; `SPAM` always has all of them (20,100 terms at 200 features). A mix needs hand-built blocks. | **[verified]** |
| S5  | **Two levels of the same thing.** A `Block` wraps a `BaseShapeModule` in `FeatureTerms`, and `_SelectedTerms` wraps a block. Each level has its own registry, `config`, `from_config`, `select` and `weights`.                                                                                                                    | **[reading]**  |
| S6  | **The engine is extended by overriding it.** `Ensemble`, `PurifiedModel` and `GrandSlamin` override nine times the scaling, the missing rule, the activation or the transform of `AdditiveModel`.                                                                                                                                 | **[reading]**  |
| S7  | **The structure cannot really change.** Switched-off terms are still computed (`forward` of 30 features with all pairs: 43.5 ms, 42.3 ms with the pairs off, 3.1 ms without them). `copy_terms` adds a first pair block but raises when a second pair is added to it.                                                             | **[verified]** |
| S8  | **A file does not rebuild a model**: a `state_dict` of `NAM(hidden_sizes=(8,))` needs the constructor call. `PurifiedModel` and `Ensemble` have no configuration at all.                                                                                                                                                          | **[verified]** |
| S9  | **Uncertainty comes from three differently named methods** (`member_contributions`, `sample_contributions` twice) joined by a `samples=` callback whose output shape the caller of the callback checks.                                                                                                                           | **[reading]**  |
| S10 | **`fit` is closed**: tensors only (four data arguments), Adam only, no batches from disk, no subset of terms, and no sample weight although `TableData` has one.                                                                                                                                                                  | **[verified]** |

### 2.3 Defects

| #   | Defect                                                                                                                                                                                                                | Status         | Step |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- | ---- |
| F1  | Multiclass importance depends on an arbitrary shift: adding a per-row value to every class of one term leaves the probabilities unchanged and moves its importance from `[0.28, 0.26, 0.05]` to `[2.89, 2.36, 2.67]`. | **[verified]** | 8    |
| F2  | `purify` bins categories like numbers: a 100-category feature is merged into 32 bins.                                                                                                                                 | **[verified]** | 5    |
| F3  | `shape_curves` raises if a nullable column of the reference data is entirely missing.                                                                                                                                 | **[verified]** | 8    |
| F4  | 9 checks call `validate_in(condition, (True,), ...)`, so the message reads `... must be one of (True,), got False`.                                                                                                   | **[verified]** | 1    |
| F5  | `TableData.from_frame` goes through a Python list per column: 0.55 s for 10 columns of 10^6 rows, against 0.02 s through an array.                                                                                    | **[verified]** | 1    |
| F6  | `MonotonicityPenalty` constrains main effects only (documented), so a pair can undo the constraint.                                                                                                                   | **[reading]**  | 9    |
| F7  | `sample_risk_sets` draws the controls once, before training, so every epoch sees the same ones.                                                                                                                       | **[reading]**  | 9    |

## 3. Target architecture

```text
frame ──> Schema + TableData
                 │
                 v
   AdditiveModel(schema, task, terms)          a Term is (features, kind)
     encode ─> blocks ─> sum per term ─> missing rule ─> task activation
                                          ─> gates ─> corrections ─> intercept
                 │
   fit, prune, extend                  Ensemble, Laplace, variational draws
                 │                                  │
                 └──────────> Predictor <───────────┘
                                  │
                       explain(predictor, data) ──> Explanation ──> plot, table, save
```

### 3.1 Schema and data

```python
schema = Schema.infer(frame, features=["age", "income", "city"])
train = TableData.from_frame(frame, schema, target="churn", weight="w")
new = TableData.from_frame(other_frame, model.schema)  # same codes, checked columns
```

- `TableData` is the only container. `TabularData`, `to_tensors` and `split_data` are removed, and the
  synthetic generators return a `TableData` with its true contributions.
- A tool takes `TableData` and compares its schema with that of the model. `forward` takes the tensor
  `(rows, columns)` and checks its shape and dtype only, so compilation and export do not change.
- The encoder of the model scales the numerical columns (min-max, as today) and leaves the codes
  alone. `MinMaxScaler` leaves the public API.
- An unseen category is read as missing, and raises if the feature is not nullable.

### 3.2 Terms: the model is declared

A term is a pair of feature names and a **kind**, a frozen dataclass of the options of a function.

```python
model = AdditiveModel(
    schema,
    Binary(),
    [
        Term("age", Spline(num_knots=12)),
        Term("income", MLP(hidden_sizes=(64, 32))),
        Term("city", Table()),
        Term(("age", "city"), MLP()),
    ],
)
model = nam(schema, Binary(), pairs=[("age", "city")])  # a builder returns the same thing
```

- Terms of equal kind and order are computed by **one block**, which is the only vectorization rule.
  `model.terms` keeps the declared order.
- The named models are builder functions that return terms in an `AdditiveModel` (D6). A builder
  gives a categorical main effect the kind `Table` when its family is numerical only.
- The list of terms is also what is saved, selected and extended. No block has a `config`.

### 3.3 One block contract

`Block` and `BaseShapeModule` become one class. A kind builds it: `kind.build(schema, terms,
num_outputs) -> Block`, and raises there for a term it cannot compute.

```python
class Block(nn.Module, ABC):
    def forward(self, values) -> Tensor: ...  # (rows, terms, outputs); values are finite
    def initialize(self, values, observed, *, generator=None): ...  # default: nothing
    def weights(self) -> list[tuple[Tensor, Tensor]]: ...  # (weight, term of each of its rows)
    def select(self, positions) -> "Block": ...  # a new block with these terms only
    def roughness(self) -> Tensor: ...  # one value per term, default zeros
    def kl(self) -> Tensor: ...  # default zero
    def design(self, values) -> Tensor | None: ...  # features of a block linear in its weights
```

A block with parameters shared between terms (`spam`, `honam`, trees, attention) keeps them in
`select`; every other block slices its parameters, so the cost falls with the number of terms.

### 3.4 Basis blocks: one implementation for most term functions

A **basis** maps a feature to a vector `phi(x)`. The basis of a categorical feature is its indicator.
`BasisBlock` computes a term of any order as the coefficients times the product of the bases of its
features:

```text
f_S(x_S) = W_S · (phi_1(x_1) ⊗ ... ⊗ phi_k(x_k))
```

So one block gives main effects, pairs, categorical features and their crosses to every basis, and a
basis is a few lines. One exception keeps today's mathematics: `ANOVATPNN` multiplies the k-th
function of each numerical feature with the k-th of the others, not every cross, so `Sigmoid` combines
its numerical features that way and crosses the result with the indicators of the categorical ones.

A block has a `design` only if its basis has no learned parameter: this is the case of `Fourier`,
`Table` and `Spline` with fixed knots, not of `Sigmoid` or learnable knots.

| Kind      | Basis of a numerical feature  | Replaces                         | Numerical x categorical |
| --------- | ----------------------------- | -------------------------------- | ----------------------- |
| `Spline`  | cardinal natural cubic spline | `SplineNAM`, `SplineShapeModule` | yes, new                |
| `Fourier` | random Fourier features       | `GPNAM`, `FourierShapeModule`    | yes, new                |
| `Sigmoid` | centred soft steps            | `ANOVATPNN`                      | yes, new                |
| `Table`   | indicator of quantile bins    | new                              | yes, new                |

The other kinds are blocks of their own:

| Kind                   | What it is                                  | Replaces                     | Categorical input                     |
| ---------------------- | ------------------------------------------- | ---------------------------- | ------------------------------------- |
| `MLP`                  | a network per term (ReLU, ExU, variational) | `NAM`, `BayesNAM`, `TimeNAM` | a learned embedding                   |
| `MLP(subnets=k)`       | shared subnetworks per output               | `MultitaskNAM`               | a learned embedding                   |
| `NBM`                  | one learned basis network per order         | `NBM`                        | main effects use `Table`, pairs raise |
| `Binned`               | kernel-smoothed bins and a network          | `DNAMite`                    | main effects use `Table`, pairs raise |
| `LowRank`, `HighOrder` | shared factors over per-feature bases       | `SPAM`, `HONAM`              | indicator, embedding                  |
| `Trees`                | oblivious trees                             | `NODEGAM`                    | main effects use `Table`              |
| `Attention`            | one term of all categorical features        | `NATT`                       | its own embeddings                    |

`LowRank` and `HighOrder` compute the terms they are given, not all of them. Gates of GrandSlamin are
an option of the model, `gates=Gates(heredity=...)`.

### 3.5 The engine

The model owns the order of the operations and nothing about any family.

```python
def forward(self, x):
    observed = ~torch.isnan(x)
    values = torch.where(observed, self.encoder(x), 0.0)  # blocks never see NaN
    c = torch.cat([block(values) for block in self.blocks], dim=1)[:, self.order]
    c = self.missing_rule(c, observed)  # learned constant or NaN, per term
    c = self.task.activate(c)
    if self.gates is not None:
        c = c * self.gates().unsqueeze(-1)
    if self.correction is not None:
        c = self.correction(c, values, observed)  # tables of purify
    c = self.term_dropout(c)
    return AdditiveOutput(self.intercept + c.sum(dim=1), c)
```

- `forward` is not overridden and has no private hook. Purification is a `correction` of tables that
  moves values between a pair and its main effects, and that is zero for a missing side. An ensemble
  is not a model (3.7).
- `model(x)` returns the link scale, for training. `model.predict(data)` returns the mean.

### 3.6 Tasks

`Task` stays as it is, with three changes: `batches(data, batch_size, generator)` replaces
`split_batches` and yields `TableData`, so `CoxTime` samples new risk sets at each epoch (F7);
`canonical(contributions)` centres the classes of `Multiclass` and is the identity elsewhere (F1);
`config()` gives its constructor arguments, for `save`. `DiscreteTime`, the evidential and the
distributional tasks are unchanged.

### 3.7 One predictor interface

```python
class Predictor(Protocol):
    schema: Schema
    task: Task
    terms: tuple[tuple[str, ...], ...]

    # Returns intercepts (draws, outputs) and contributions (draws, rows, terms, outputs).
    def samples(self, features) -> tuple[Tensor, Tensor]: ...
```

- A model has one draw. `Ensemble(models)` has one per member; members may have different terms (an
  absent term is zero).
- `laplace(model, data, num_samples=..., generator=...)` and `variational(model, num_samples=...,
generator=...)` freeze their draws when built, so the same draws serve every batch. `laplace` uses
  `design` for a linear block and the Jacobian otherwise.
- The predictor evaluates in evaluation mode without gradients and restores the modes. It is the one
  place that does.

### 3.8 Explanations as data

```python
explanation = explain(predictor, reference, terms=None, num_points=100)
explanation[("age", "city")]  # axes, mean, std, missing effect, density of the data
explanation.importance  # one value per term and output
explain_rows(predictor, rows, reference)  # local contributions and baseline
```

- Every effect is centred over the rows of `reference`, and over the classes through
  `task.canonical`. The canonical form changes the report, never the predictions.
- A categorical axis is its categories. A numerical axis is the observed range, empty if there is
  none (F3).
- `plot(explanation)` and `table(explanation)` never read the model.

### 3.9 Structural changes return new models

| Today                                              | Target                                                                       |
| -------------------------------------------------- | ---------------------------------------------------------------------------- |
| `switch_off`, `switch_on`, `active`, `constants`   | `model.select(terms, reference)`: the mean of a dropped term joins an offset |
| `prune_terms(model, ...)`                          | `prune(model, train, val)`, which returns `model.select(...)`                |
| `copy_terms`, `build` callbacks of `train_gaminet` | `model.extend(terms)`: keeps the trained blocks and adds new ones            |
| `PurifiedModel`, a subclass with overrides         | `purify(model, data)`: a copy with a correction                              |

### 3.10 Training

```python
fit(
    model, train, *, val=None, penalties=(), metrics=None, optimizer=torch.optim.Adam,
    scheduler=None, terms=None, max_epochs=100, batch_size=1024, patience=None,
    callbacks=(), generator=None,
)  # -> History(records, best_epoch)
```

- `train` is a `TableData` or a re-iterable of `TableData` batches; with batches, the user first calls
  `model.initialize` on a sample. The loss of a row is multiplied by its weight.
- `terms=` trains a subset, so GAMI-Net is about five calls: `fit`, `prune`, `screen`, `extend`, `fit`.
- `optimizer` is a factory, so no option of an optimizer becomes an option of `fit`.
- Divergence restores the initial state, as today.
- `fit_exact` replaces `fit_ridge`, and solves every model whose blocks all have a `design`.
- A penalty is `penalty(model, output) -> scalar` and reads only `output.contributions` and the
  methods of the blocks. `MonotonicityPenalty` takes the gradient of the whole prediction, so it
  covers pairs (F6).

### 3.11 Persistence

`save(model, path)` writes a format version, the schema, the task, the terms of each block with their
kind, the options of the model and the `state_dict`. `load` reads it with `weights_only=True` and
rebuilds it from one registry of kinds and tasks (`coola.registry.Registry`); a custom kind is
registered with one decorator. The byte buffer of `save_config` becomes `get_extra_state`, so a
`state_dict` still refuses a module that computes something else.

### 3.12 Extension points and packages

| To add               | Write                              | Register                 |
| -------------------- | ---------------------------------- | ------------------------ |
| a basis              | a basis kind (size, call, penalty) | for `load`, in the tests |
| a kind of function   | a kind and a `Block`               | for `load`, in the tests |
| a problem or a loss  | a `Task` subclass                  | for `load`, in the tests |
| a source of draws    | a `Predictor`                      | in the predictor tests   |
| a regularization     | a function of `(model, output)`    | nothing                  |
| a named architecture | a function that returns a model    | nothing                  |

```text
viz        plot, table, log
train      fit, fit_exact, penalties, prune, gaminet, screening
explain    explain, explain_rows, purify
predict    Predictor, Ensemble, laplace, variational
io         save, load
models     AdditiveModel, Term, builders
blocks     kinds, bases and blocks
tasks      tasks and metrics
nn         layers
data       Schema, TableData, synthetic data
utils
```

A package only imports the packages below it. `testing` stays apart, and `is_loss_decreasing` and its
two variants stay public in it.

### What is deliberately not proposed

- **A formula string or a configuration language.** Terms are Python objects.
- **A scikit-learn estimator, `model.fit`, or a dependency on a training framework.** Mixed precision
  and several devices use a user's own loop.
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

No mask, name, scaler, loss or number of outputs is given twice.

| Today                                                                     | Target                                    |
| ------------------------------------------------------------------------- | ----------------------------------------- |
| `NAM(schema=..., task=..., pairs=...)`                                    | `nam(schema, task, pairs=...)`            |
| the other 13 family classes                                               | builders, or `AdditiveModel` with terms   |
| `FeatureTerms(indices, ShapeModule(...))`                                 | `Term(names, Kind(...))`                  |
| `features, target`, `val_features, val_target`                            | `TableData`                               |
| `compute_contributions`, `compute_mean_contributions`                     | `predictor.samples`, `explain_rows`       |
| `member_contributions`, `sample_contributions`, `samples=`                | `Predictor`                               |
| `shape_curves`, `shape_surfaces`, importances, `local_contributions`      | `explain`, `explain_rows`                 |
| the plot and table functions                                              | `plot(explanation)`, `table(explanation)` |
| `switch_off`, `prune_terms`, `copy_terms`                                 | `select`, `prune`, `extend`               |
| `state_dict` and the constructor call                                     | `save`, `load`                            |
| `register_block`, `register_shape_module`, `*_to_config`, `*_from_config` | one registry of kinds and tasks           |

## 5. What becomes of the current modules

| Module today                           | Target                                                        |
| -------------------------------------- | ------------------------------------------------------------- |
| `data/core`, `data/tensors`            | removed                                                       |
| `data/schema`, `data/table`            | kept; `from_frame` reads arrays (F5)                          |
| `data/preprocessing`                   | the encoder of the model                                      |
| `data/survival`                        | private helpers of the survival tasks                         |
| `data/synthetic`                       | returns `TableData`                                           |
| `shapes/*`, `models/blocks`            | `blocks`: bases, `BasisBlock` and the other kinds             |
| `models/additive`                      | a small engine; batching and devices move to `predict`        |
| the other model modules                | builders, plus the blocks of HONAM, SPAM, trees and attention |
| `models/ensemble`, `explain/laplace`   | `predict`                                                     |
| `metrics`                              | with the tasks; `concurvity` with the penalties               |
| `interactions`                         | `train/screening`                                             |
| `explain/shape`, `importance`, `local` | `explain`                                                     |
| `explain/pattern`, `purification`      | `explain`, on a `Predictor` and a task                        |
| `plot`, `report`                       | `viz`                                                         |
| `utils/state`, `slicing`, `parameters` | smaller, with the one block contract                          |
| `nn`, `testing`                        | kept                                                          |

## 6. Evidence: a prototype

About 50 lines: term specs grouped into blocks, one product block, a piecewise-linear basis (a
stand-in for the cubic spline) and the indicator, the missing rule. Data: 2 numerical features,
categorical features of 3 and 100 categories, a numerical pair and a numerical x categorical pair,
10 % missing values in one training feature, noise 0.1. All **[verified]**.

| Check                                                    | Result                    |
| -------------------------------------------------------- | ------------------------- |
| Exact ridge solve of the whole model (314 columns)       | test RMSE 0.102 in 0.03 s |
| Slicing a block keeps the values of the kept term        | yes                       |
| Rebuilt from specs and `state_dict`, `weights_only=True` | identical outputs         |
| `torch.compile`, `fullgraph=True`, `aot_eager`           | same outputs              |
| `torch.export` with a dynamic batch                      | same outputs              |

| `forward`, 1,024 rows, 30 numerical features (median)             | Time    |
| ----------------------------------------------------------------- | ------- |
| 30 main effects, product block                                    | 0.33 ms |
| 30 main effects, `SplineShapeModule` of `main` (12 knots)         | 0.74 ms |
| main effects and all 435 pairs, product block (28,666 parameters) | 19.3 ms |
| main effects and 20 pairs                                         | 1.4 ms  |

The main effects have 12 knots and the pairs 8 per feature. The basis of the prototype is linear, not
cubic, so the comparison with `SplineShapeModule` only gives an order of magnitude.

Counted, not trained: a numerical x categorical `MLP` pair with an embedding of 8 has 84,865
parameters at 10,000 categories, against about 650,000 with one output head per category.

Not prototyped, and the main risks:

- the cubic cardinal basis (the spline of `main` with learnable knots is not linear in the knots:
  `design` returns `None` then);
- memory of basis pairs of two high-cardinality features, which need a low-rank option;
- `select` of the joint blocks, and the trees with the encoder;
- the golden comparison with the models of `main`;
- `fit` on batches, `inductor`, CUDA and MPS.

## 7. Changes to reach the target state

Landed from #248: tasks and models that hold them (#246, #249), one block contract, selection and
configuration (#250, #251, #253), schema, table data and the missing rule (#254, #256, #259).

One branch and one pull request per step, stacked. Each leaves `main` working and releasable, and
updates the documentation and this table. Before a class is replaced, a test copies its weights into
the new blocks and compares the outputs.

| Step | Change                                                                                                             | Removes        | Breaking |
| ---- | ------------------------------------------------------------------------------------------------------------------ | -------------- | -------- |
| 1    | Every tool takes `TableData` and checks the schema; `fit` uses the weights; delete `TabularData` and `to_tensors` (#261). | S1, S3, F4, F5 | yes      |
| 2    | `Term`, kinds, one `Block` level; `FeatureTerms`, the shape registry and the `config` methods go.                  | S5             | yes      |
| 3    | `BasisBlock`, the bases and the categorical encoding; `MLP` with embeddings.                                       | S2             | yes      |
| 4    | One `AdditiveModel` and builders, one PR per family; each class goes with its builder.                             | S4             | yes      |
| 5    | `select`, `prune`, `extend`; `purify` as a correction.                                                             | S7, F2         | yes      |
| 6    | `save` and `load`.                                                                                                 | S8             | yes      |
| 7    | `Predictor`: `Ensemble`, Laplace and variational. Delete the hooks of the engine.                                  | S6, S9         | yes      |
| 8    | `Explanation`, canonical form, `viz`.                                                                              | F1, F3         | yes      |
| 9    | `fit` on batches, optimizer factory, `terms=`, `fit_exact`; GAMI-Net, risk sets and monotonicity.                  | S10, F6, F7    | yes      |
| 10   | New package layout, guides, model pages, migration page.                                                           | old paths      | yes      |

Steps 1 and 2 come first: step 1 ends the duplication that `main` has now, and step 2 avoids building
categorical blocks on two levels. `PurifiedModel` stays until step 5, and `Ensemble` until step 7.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply. Every property of section 1 has a gate:

- **Block contract**, over every kind: shape, isolation, zero weights mean no effect, `select` keeps
  the values, `design @ weights` equals `forward`, compile, export.
- **Bases**: each on numerical and categorical input, order 1 and 2, against literal values.
- **Engine**: additivity; declared order of the terms; the missing rule (nullable, not nullable, pair
  with one and two missing); no data-dependent branch.
- **Composition** (property-based): any list of terms of any kinds either builds and satisfies the
  contract, or raises before training.
- **Schema**: swapped columns, unknown category and undeclared NaN raise; the codes at inference are
  those of training.
- **Task contract**: target checks, per-row loss, batches, metrics on the mean scale, number of
  outputs independent of the data.
- **Task matrix**: every builder with every task and every kind of feature trains, or raises first.
- **Predictor contract**: a model, an ensemble, a Laplace and a variational posterior are explained
  by the same test; the draws are the same for two calls and for any batch size.
- **Explanation**: additivity of `explain_rows`; invariance to the softmax shift (regression test of
  F1); a saved explanation plots without the model.
- **Persistence**: save and load of every builder in a new process.
- **Equivalence**: the golden comparisons of steps 2 to 4, deleted with the last old class.
- **Recovery**: the tests on synthetic data with known shape functions, unchanged in what they ask.
- **End to end**: a data frame with categorical and missing values through `fit`, `prune`, `explain`,
  `save` and `load`, without patching.
- **Performance**: a benchmark of `forward` (main effects, all pairs, after `prune`) and of one
  epoch, not slower than `6ebce17`.

## 9. Decisions

Accepted by the maintainer on 2026-12-31, unchanged here:

- **D1.** NaN is the missing marker, with nullable features.
- **D2.** A missing value gives one constant per term.
- **D3.** A nullable feature without missing values in training is accepted, with a warning.
- **D4.** Categorical features are in scope.
- **D5.** The model holds its task.
- **D6.** Builder functions replace the model classes.
- **D7.** Multiclass targets are class indices only.
- **D8.** Reported effects are centred across classes.
- **D9.** All the steps are done before a first release.

New, to decide:

**D10. A model is declared as a list of `Term(features, kind)`.** _Recommended: yes._ It gives the
choice of a function per term, one saved description and one way to select and extend. It removes the
block and shape module configurations added by #253. Alternative: keep builders over hand-built
blocks, which is less code to change now and keeps S5.

**D11. One block level.** _Recommended: yes._ `BaseShapeModule` merges into `Block`; a custom shape is
a basis or a block. Alternative: keep both, with shape modules private.

**D12. `BasisBlock` replaces the lookup-table and by-category blocks of #248.** _Recommended: yes._
Categorical support then comes from the basis and not from two extra blocks. Cost: the coefficients
of a pair grow as the product of the basis sizes, so `Spline` pairs need fewer knots than main
effects, and `Fourier` pairs are large (10,000 coefficients per output at 100 frequencies).

**D13. Ensembles are predictors, not models.** _Recommended: yes._ It removes most overrides of the
engine. An ensemble can then not be exported as one module; a user who needs that wraps the members
in an `nn.Module` of their own.

## 10. Not covered

- Terms of order 3 or more in surfaces and purification.
- Survival curves and a concordance index.
- Hard shape constraints (monotone or convex by construction): a later basis.
- Quantile or other input transforms: a later field of the schema.
- A batched screening of pairs, and training the members of an ensemble together.
- Text, image and time series inputs.
- Accuracy on real datasets: the library has synthetic datasets only.

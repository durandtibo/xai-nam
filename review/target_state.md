# `xainam`: target state and the changes to reach it

## 1. Properties of the package

`xainam` is a PyTorch library of additive models for tabular data:

```text
g(E[y | x]) = intercept + sum over the terms S of f_S(x_S)
```

These are the properties the package should have. They rest on
[design.md](../docs/docs/dev/design.md). **keep**: holds today. **tighten**: holds only in part.
**new**: not claimed today. Each property gets a gate, a test or job that fails when it breaks.

### 1.1 One meaning, stated once

| Property              | Statement                                                                                                     | Status  |
| --------------------- | ------------------------------------------------------------------------------------------------------------- | ------- |
| Self-describing data  | A schema gives the name, the kind and the nullability of every feature. Data and models carry it.             | new     |
| Self-describing model | A model knows its schema and its task. Nothing that uses it asks for them again.                              | new     |
| Schema checked        | A tool raises if the columns of the data are not those of the model, in the same order.                       | new     |
| One missing marker    | A missing value is NaN, in a feature declared nullable. A NaN elsewhere raises at the entry of a tool.        | new     |
| Stated task           | The task gives the form of the target, the loss, the link, the mean, the uncertainty and the default metrics. | tighten |
| Saved whole           | A saved file rebuilds the model, its schema and its task, without the code that built it.                     | new     |
| Terms by name         | A term is named by its features, `("age", "city")`, in every API and report.                                  | new     |

### 1.2 Model

| Property             | Statement                                                                                            | Status  |
| -------------------- | ---------------------------------------------------------------------------------------------------- | ------- |
| NAM-like only        | Every model is the sum above, with explicit terms. No post-hoc explainer of a black box.             | keep    |
| One model class      | A model is a schema, a task and a list of term blocks. A named model is a function that builds them. | new     |
| Additive             | `outputs = intercept + contributions.sum(dim=1)`, `(rows, terms, outputs)`.                          | keep    |
| Immutable structure  | The terms of a model never change. Pruning, adding terms and purification return a new model.        | tighten |
| Any feature kind     | Every model family takes numerical and categorical features, or says which it cannot take.           | new     |
| Fitted once          | What depends on the data (scaling, bins, knots, intercept) is set once, by `initialize`.             | keep    |
| Isolated terms       | In evaluation mode, a term depends only on its features.                                             | keep    |
| Zero means no effect | Regularization and pruning only act on parameters whose value zero switches a term off.              | keep    |

### 1.3 Explanation and uncertainty

| Property          | Statement                                                                                              | Status  |
| ----------------- | ------------------------------------------------------------------------------------------------------ | ------- |
| One interface     | A model, an ensemble and a posterior give samples of contributions in the same way. Tools take any.    | new     |
| Fully explainable | Every term of order 1 or 2 can be evaluated, ranked and plotted, with its uncertainty if there is one. | tighten |
| Portable result   | An explanation is data: it can be saved, compared and plotted without the model.                       | new     |
| No stale state    | An explanation is computed from the current parameters and the data it receives.                       | keep    |
| Raw units         | Features go in and come out in their own units and categories.                                         | tighten |

### 1.4 Training and execution

| Property          | Statement                                                                                 | Status  |
| ----------------- | ----------------------------------------------------------------------------------------- | ------- |
| Fail before work  | A bad argument raises before any training and leaves the model as it was.                 | tighten |
| Trainable         | Every model trains with `fit` on its task, for any number of features and rows.           | tighten |
| Scales            | Training reads batches, so data need not fit in memory. A pruned term costs nothing.      | new     |
| Pure evaluation   | Everything but `forward` and `fit` ignores the mode of the model and records no gradient. | new     |
| No silent failure | A training that diverges raises. A default never makes a training useless.                | keep    |
| Plain PyTorch     | Models, blocks and tasks are `nn.Module` subclasses that work in a user's own loop.       | keep    |
| Compilable        | Models and task losses compile without a graph break, and models export.                  | tighten |
| One device rule   | A function that takes data moves the data to the model, never the model to the data.      | keep    |
| Reproducible      | Randomness comes from `torch` generators; the same run on a CPU gives the same result.    | keep    |

### 1.5 Code and documentation

| Property          | Statement                                                                              | Status  |
| ----------------- | -------------------------------------------------------------------------------------- | ------- |
| One way           | One implementation and one public way per concern.                                     | tighten |
| Few concepts      | Schema, block, task, model, predictor, explanation. A new idea fits one of them.       | new     |
| Extensible        | A new variant is one block or one task. It edits no model, trainer or explanation.     | tighten |
| Strict arguments  | Wrong types, ranges and shapes are rejected with the name of the argument.             | keep    |
| Light and layered | Required: `torch`, `coola`, `rich`. Optional libraries are lazy. Packages are layered. | keep    |
| Typed, documented | Type hints everywhere; public objects have docstrings with runnable examples.          | keep    |

**Not guaranteed**: causality; a unique split between a pair and its main effects; term isolation in
training mode (annealing of trees, batch normalization); equality across devices or exact repeats on
a GPU; robustness of the scaling to outliers; a check of the values in `forward`.

## 2. Constraints

1. **Simple and easy to maintain.** A new concept must remove more than it adds.
2. **Breaking changes are fine.** No alias, no deprecation period, no converter for saved states.
3. **Earlier decisions are open again.** This target reverses some of them; section 10 lists each.

## 3. Why the design has to change

The previous targets (#218 to #239) made the current design consistent. What remains comes from the
design itself: **the meaning of the data and of the outputs is not held by any object**, so every
function takes it as arguments and checks it again.

This review read all of `src/xainam` at `da8b213`.

| #  | Structural limit                                                                                                                                                                 | Consequence                                                                                                   |
| -- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| S1 | Data are loose tensors. `TabularData` has the names and categories, but the model drops them.                                                                                    | Columns in another order are predicted without an error. Reports need `feature_names=` again.                 |
| S2 | Missingness is a second tensor: 52 `missing`-style parameters in 19 files. A model handles it natively, by `missing_values=True`, or not at all, and an imputer is a fourth way. | Every new function has to thread a mask and check it.                                                         |
| S3 | The meaning of the outputs is split between the loss, the model (`EviNAM`) and `isinstance` checks in the tools.                                                                 | F1 to F3 below.                                                                                               |
| S4 | 17 subclasses of `AdditiveModel`, many of which only choose a shape module. Options differ between them (`pairs`, `activation`, `missing_values`).                               | A combination such as spline main effects with MLP pairs needs a new class or hand-built blocks.              |
| S5 | Categorical features exist only in `NATT`, which joins all of them in one term.                                                                                                  | With three or more it cannot be plotted. Other models read category codes as numbers.                         |
| S6 | `AdditiveModel` (1,162 lines with docstrings) does scaling, missing values, dropout, switching off, batching, devices, initialization and weight transfer.                       | `Ensemble`, `PurifiedModel` and `EviNAM` override its internals. The first two are models `fit` cannot train. |
| S7 | Uncertainty comes from three differently named methods, joined by a `samples=` callback.                                                                                         | Each explanation has to be told how to get it.                                                                |
| S8 | A `state_dict` holds weights only, checked by JSON stored in a byte buffer.                                                                                                      | A model cannot be rebuilt from its file.                                                                      |
| S9 | `fit` takes tensors in memory, fixes the optimizer, and stages are trained by toggling `requires_grad`. A pruned term is still computed.                                         | Large data and many pairs do not scale.                                                                       |

Defects of today, all reproduced on macOS and CPU. They are worth fixing whatever is decided on the
design.

| #  | Defect                                                                                                                                                                       | Removed by |
| -- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| F1 | Metrics get the link scale: `accuracy` raises on binary targets, `rmse` raises with a distributional loss (after an epoch) and compares logits with labels on a binary task. | stage 1    |
| F2 | `to_tensors` gives class indices; the multiclass losses want one-hot targets.                                                                                                | stage 1    |
| F3 | `EviNAM(num_classes=3)` trains with `CrossEntropyLoss` without an error.                                                                                                     | stage 1    |
| F4 | `member_contributions` and `compute_attention` are random in training mode; with `BayesNAM.sample_contributions` they record gradients.                                      | stage 0    |
| F5 | `shape_curves(model, raw, scaler=model.scaler)` reports a feature in `[900, 1100]` at values up to 109,062.                                                                  | stage 0    |
| F6 | A target of the wrong width raises in `fit` after `initialize`: the model stays initialized on those data.                                                                   | stage 0    |
| F7 | `fit(NBM(1))` with 129 rows and `batch_size=128` fails in the batch normalization on the last batch.                                                                         | stage 0    |
| F8 | Two evidential losses and `InverseGammaNLLLoss` call `.item()` and do not compile with `fullgraph=True`.                                                                     | stage 1    |

What is right and stays: the single forward path, the term blocks, grouped layers, shape modules,
scaling inside the model, the device rule, the layering and the contract tests over a registry.

## 4. Target architecture

```text
Schema ──> TableData ──> AdditiveModel(schema, task, blocks) ──> Explanation ──> plot, table
                              │            ▲
                           fit(...)        └── Ensemble, Laplace: the same Predictor interface
```

Six concepts:

| Concept     | Owns                                                                | Replaces                                                              |
| ----------- | ------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Schema      | names, kinds, categories, nullability                               | `feature_names=`, `categorical_features=`, `missing_values=`          |
| Block       | the term functions of a group of terms                              | `TermBlock` and most model classes                                    |
| Task        | target, loss, link, mean, uncertainty, metrics                      | `losses`, `HasMean`, the logic of `EviNAM`                            |
| Model       | encoding, blocks, intercept, task                                   | `AdditiveModel` and its subclasses                                    |
| Predictor   | samples of intercept and contributions                              | `member_contributions`, `sample_contributions`, `samples=`            |
| Explanation | curves, surfaces, importance, missing and category effects, as data | `ShapeCurve`, `ShapeSurface`, `feature_importance`, most of `explain` |

### 4.1 The code a user writes

```python
data = TableData.from_frame(frame, target="churn")  # infers the schema
train, val = data.split([8000, 2000], generator=generator)

model = nam(data.schema, Binary(), pairs=[("age", "city")])
result = fit(model, train, val=val, patience=10)  # default metrics of the task

model.predict(val)  # probabilities, (rows, 1)
explanation = explain(model, train)
explanation[("age", "city")].z  # in raw units and categories
plot(explanation)

save(model, "churn.pt")
model = load("churn.pt")  # weights_only, no pickle
```

No mask, no names, no scaler, no loss and no number of outputs is given twice.

### 4.2 Schema and data

```python
Schema([Numeric("age"), Numeric("income", nullable=True), Categorical("city", ("a", "b"))])
TableData(schema, features, target=None, weight=None)
```

- `features` stays one floating point tensor `(rows, columns)`, so compilation and export are
  unchanged. A category is its code, and a missing value is NaN.
- `initialize` and `fit` reject a NaN in a feature that is not nullable. So does every tool. A
  `0 / 0` upstream is therefore still a mistake, unless the feature was declared nullable.
- An unseen category is read as missing, and raises if the feature is not nullable.
- `forward` takes the tensor, and tools take `TableData`, which carries the schema to check.
- A learned missing effect per term replaces `MissingIndicatorImputer`, `missing_values=` and every
  `missing=` argument.

### 4.3 One model, many blocks

```python
AdditiveModel(
    schema,
    task,
    blocks=[
        MLPTerms(["age", "income"]),
        CategoryTerms(["city"]),
        MLPTerms([("age", "city")]),
    ],
    gates=None,
    term_dropout=0.0,
)
```

- A block lists its terms by name. The model builds it with the schema and the number of outputs,
  and the block refuses a kind of feature it cannot read.
- A block has `forward(encoded) -> (rows, terms, outputs)`, `initialize`, `term_parameters`,
  `select(terms)` and `config`. That is the whole extension contract.
- `nam`, `nbm`, `spline_nam`, `gp_nam`, `spam`, `honam`, `dnamite`, `node_gam`, `natt`, `anova_tpnn`,
  `time_nam`, `bayes_nam` and `multitask_nam` are functions that return an `AdditiveModel`. They
  hold the choices of the papers and nothing else.
- `EviNAM` is `nam(schema, Evidential...())`. `GrandSlamin` is `nam(..., gates=Gates(heredity=...))`.
  `TimeNAM` is terms `(feature, time)`.

The model does four things: encode, concatenate the blocks, apply the task activation and gates, add
the intercept. Batching and device moves become functions that the tools share.

### 4.4 Tasks

```python
class Task(nn.Module, ABC):
    num_outputs: int

    def validate_target(self, target): ...
    def initialize(self, target): ...  # intercept, censoring distribution
    def activate(self, contributions): ...  # identity, except evidential tasks
    def loss(self, outputs, target): ...  # one value per row, so rows can be weighted
    def predict(self, outputs): ...  # the mean, in the units of the target
    def uncertainty(self, outputs): ...
```

`Regression`, `Binary` (also multilabel), `Multiclass` (class indices), `Gaussian`, `InverseGamma`,
`EvidentialRegression`, `EvidentialClassification`, `Cox`, `CoxTime` and `DiscreteTime` replace the
losses. Another loss is a subclass that overrides `loss`. The intercept starts at the link of the
mean target; today it starts at zero.

`model(x)` returns outputs on the link scale, for training. `model.predict(data)` returns the mean.

### 4.5 One predictor interface

```python
class Predictor(Protocol):
    schema: Schema
    task: Task
    terms: tuple[tuple[str, ...], ...]

    def sample(
        self, features
    ) -> Samples: ...  # intercept (s, k), contributions (s, rows, terms, k)
```

- A model has one sample. `Ensemble(models)` has one per member, and is no longer a model that
  cannot train. `laplace(model, data)` and `posterior(bayes_model, num_samples)` draw theirs.
- `explain` takes any predictor, so uncertainty appears without an argument.
- Members may have different terms: an absent term is zero.

### 4.6 Explanations as data

`explain(predictor, reference, *, terms=None, num_points=100)` returns an `Explanation`: for each
term its grid or categories, mean, standard deviation and missing effect, plus the importances and
the schema. `plot` and `table` read it and never the model. `explain_rows(predictor, rows,
reference)` gives local contributions. Two explanations can be compared, for example before and
after retraining.

### 4.7 Structure changes return new models

| Operation                       | Target                                                                  |
| ------------------------------- | ----------------------------------------------------------------------- |
| `switch_off`, `prune_terms`     | `prune(model, data)`: the term is dropped, its mean joins the intercept |
| `copy_terms`, `build` callbacks | `model.extend(blocks)`: keeps the trained blocks and adds new ones      |
| `PurifiedModel`                 | `purify(model, data)`: the same class, with a correction block          |

`active`, `constants`, `switch_on` and `copy_terms` are removed. A dropped term is not computed. A
block with shared parameters (`spam`, `honam`) masks the term instead, inside `select`.

### 4.8 Training

```python
fit(
    model,
    train,
    *,
    val=None,
    penalties=(),
    metrics=None,
    optimizer=torch.optim.Adam,
    scheduler=None,
    terms=None,
    max_epochs=100,
    batch_size=1024,
    patience=None,
    callbacks=(),
    generator=None,
)
```

- `train` is a `TableData` or a re-iterable of `TableData` batches. With batches, the user calls
  `model.initialize` on a sample first.
- `terms=` trains a subset, which replaces the `requires_grad` changes of GAMI-Net.
- `optimizer` is a factory, so no option of an optimizer becomes an option of `fit`.
- `fit` returns the history and the best epoch.
- Distributed and mixed precision training use a user's own loop, which a plain module and a
  per-row loss allow. `xainam` does not wrap them.

### 4.9 Saving

`save(model, path)` writes the configuration (schema, task, blocks) and the `state_dict`. `load`
rebuilds from a registry of the built-in blocks and tasks; a custom one is registered with one
decorator. `get_extra_state` replaces the byte buffer of `save_config`, so a `state_dict` still
refuses a module that computes something else.

### 4.10 Packages

```text
viz          plot, table
explain      explain, purify, laplace
train        fit, penalties, prune, gaminet, screening
io           save, load
models       AdditiveModel, builders, Ensemble
blocks       term blocks, shape modules
tasks        tasks, metrics
nn           layers
data         Schema, TableData, synthetic data
utils
```

A package only imports the packages below it. `testing` stays apart.

### What is deliberately not proposed

- **A configuration language or a component framework.** Builders are Python functions.
- **A scikit-learn estimator, `model.fit`, or a dependency on a training framework.**
- **Data frames inside `forward`.** It takes a tensor.
- **A second way during the migration.** Each stage removes what it replaces.

## 5. Public API after the change

| Today                                                | Target                                    |
| ---------------------------------------------------- | ----------------------------------------- |
| `NAM(num_features=3, num_outputs=1, pairs=...)`      | `nam(schema, task, pairs=...)`            |
| `features, target, missing`, `val_*`                 | `TableData`                               |
| `to_tensors(frame, target=, categories=)`            | `TableData.from_frame`                    |
| `MSELoss()` and the other losses                     | `Regression()` and the other tasks        |
| `model.predict` (link scale)                         | `model.predict` (mean)                    |
| `shape_curves`, `shape_surfaces`, importances        | `explain`                                 |
| `plot_shape_curves`, `importance_table`, ...         | `plot(explanation)`, `table(explanation)` |
| `Ensemble.member_contributions`, `samples=`          | `Predictor.sample`                        |
| `prune_terms`, `switch_off`, `copy_terms`            | `prune`, `extend`                         |
| `state_dict` and the constructor call                | `save`, `load`                            |
| `MinMaxScaler`, `MissingIndicatorImputer`, `scaler=` | inside the encoding; removed from the API |

## 6. What the changes affect in the repository

Every package of `src/xainam`, the guides, the model pages (one per builder), the reference pages,
`design.md`, `architecture.md`, the examples, the README, `tests/registry.py` and the layering
contract of `pyproject.toml`. This is a new public API, so it is released as one version with a
migration page.

## 7. Evidence: a prototype of the core

A throw-away script of about 100 lines, kept outside the repository: an encoder with NaN as the
missing marker, numerical and categorical blocks, `Binary` and `Multiclass` tasks and one model
class, on 512 rows with missing values.

| Check                                          | Result            |
| ---------------------------------------------- | ----------------- |
| Trains, binary task                            | loss 0.69 to 0.20 |
| Trains, multiclass task                        | loss 1.16 to 0.03 |
| `torch.compile`, `fullgraph=True`, `aot_eager` | same outputs      |
| `torch.export` with a dynamic batch            | same outputs      |
| `state_dict` reloaded with `weights_only=True` | same outputs      |
| Outputs equal the intercept plus contributions | yes               |

Not prototyped, and the main risks:

- pairs with a categorical feature;
- `select` for the joint blocks (trees, polynomials, attention);
- the intercept and the sampling of the evidential and survival tasks;
- `save` and `load` of nested configurations;
- `fit` on batches that do not fit in memory, and any measure of speed;
- compilation with `inductor`, CUDA and MPS.

## 8. Changes to reach the target state

Stages are stacked. Each leaves `main` working and releasable, and each is several pull requests.
Before a model class is replaced, a test copies its weights into the new blocks and compares the
outputs, so the mathematics does not change unnoticed.

| Stage | Change                                                                                         | Removes       | PRs                    |
| ----- | ---------------------------------------------------------------------------------------------- | ------------- | ---------------------- |
| 0     | Fix F4 to F7 on today's design: pure evaluation, no `scaler=`, early target check, last batch. | F4-F7         | #242, #243, #244, #245 |
| 1     | Tasks replace losses; models hold their task.                                                  | F1-F3, F8, S3 | #246                   |
| 2     | `Schema` and `TableData`; NaN and nullable features replace the masks.                         | S1, S2        |                        |
| 3     | One `AdditiveModel`, builders, `CategoryTerms` and categorical pairs.                          | S4, S5, S6    |                        |
| 4     | `save` and `load`.                                                                             | S8            |                        |
| 5     | `prune`, `extend`, `purify` return new models.                                                 | rest of S6    |                        |
| 6     | `Predictor`, `Explanation`, `plot` and `table`.                                                | S7            |                        |
| 7     | `fit` on batches, weights, optimizer factory, `terms=`.                                        | S9            |                        |

Stages 1 and 2 are useful even if the work stops there. Each PR updates the documentation and this
table.

## 9. Tests and gates

The conventions of `CLAUDE.md` apply. The gates that hold the design together:

- **Registry contract tests** run over every builder and block: additivity, isolation, zero means no
  effect, pure evaluation, compile, export, `save` and `load`.
- **Task contract tests** run over every task: target checks, per-row loss, compile.
- **Task matrix**: every builder with every task trains, or raises before training.
- **Predictor contract**: a model, an ensemble, a Laplace and a variational posterior are explained
  by the same test.
- **Equivalence**: the golden comparisons of section 8, deleted with the last old class.
- **Recovery**: the tests on synthetic data with known shape functions, unchanged in what they ask.
- **End to end**: a data frame with categorical and missing values through `fit`, `explain`, `save`
  and `load`, without patching.
- **Performance**: a benchmark of `forward` and of one epoch must not be slower than `da8b213`.

## 10. Decisions for the maintainers

Those marked **reverses** undo an earlier choice.

**D1. NaN as the missing marker, with nullable features?** _Recommended: yes_ (**reverses** the
explicit mask). The declaration keeps what the mask protected: a NaN in other features still raises.
It does not catch a NaN bug in a nullable feature.

**D2. Categorical features in scope?** _Recommended: yes_ (**reverses** "numerical for now"). Without
them the schema and the explanations are half designed.

**D3. Does the model hold its task?** _Recommended: yes_ (**reverses** "no stored loss"). Changing
the task of a trained model then means building a model and copying the blocks.

**D4. Functions instead of model classes?** _Recommended: yes._ `isinstance(model, NAM)` stops
working, and the documentation is per builder. Alternative: thin subclasses, which keep the names as
types and every constructor signature to maintain.

**D5. Remove `MinMaxScaler` and `MissingIndicatorImputer` from the API?** _Recommended: yes_
(**reverses** keeping them). The encoding covers both.

**D6. Class indices only for multiclass targets?** _Recommended: yes._ Soft labels need a custom
task.

**D7. How far to go?** _Recommended: all stages,_ before a first release fixes the API. The package
is `0.0.1a0` and not on PyPI, so this is the cheapest moment. Alternative: stages 0 to 2.

`is_loss_decreasing` stays public.

## 11. Not covered

- Terms of order 3 or more in explanations.
- Survival curves and a concordance index, although `DiscreteTime` and `Cox` give a place for them.
- A batched screening of pairs: `interaction_strength` takes 6.3 s for 200 features and 10,000 rows.
- The cost of the reference values of `ANOVATPNN`.
- Text, image and time series inputs.
- Accuracy on real datasets: the library has synthetic datasets only.

## Appendix: effect on the size of the package

`src/xainam` has about 17,500 lines, docstrings included. Fewer model classes, no mask arguments and
no tool-side type checks remove code; the schema, the tasks, the explanation and `save` add some. The
net effect was not estimated.

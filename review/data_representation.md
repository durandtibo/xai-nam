# Data representation: categorical features, properties and preprocessing

> [!WARNING]
> **Work in progress. Do not use this document to make decisions yet.** The designs, the
> recommendations and the requirements below are under discussion, and none of the decisions is
> final.

This document explores how `xainam` could represent tabular data with numerical and categorical
features. It is a brainstorm: it compares designs, recommends some, and changes no code.

It separates two questions:

- **Representation:** what are the objects and tensors that hold the data, so that models and
  explanations can use them easily? This is the current focus (sections 2 to 7).
- **Generation:** which code turns raw data into this representation? It is discussed in section 8
  and left open for later.

Requirements stated so far:

- The models are as independent of the data preprocessing as possible. A single module from raw
  inputs to contributions is not required: several modules are fine.
- A category that was not seen in training is an error.

## 1. Where `main` stands

- `TabularData` has `features` (one `float32` matrix), `targets`, the names and `categories`
  (the labels of the categorical columns, by column). `to_tensors` builds it from `polars`: a
  categorical value becomes its code, a null becomes NaN.
- `AdditiveData` has `features`, `targets`, `contributions` and `names`. It is used by the synthetic
  datasets, `split_data` and `add_noise_features`.
- The models take one tensor of shape `(batch_size, num_features)`.
- `MinMaxScaler(features=...)` and `MissingIndicatorImputer` are `nn.Module` applied outside the
  model.
- Only `NATT` knows that a column is categorical (`categorical_features={column: num_categories}`).

`TabularData` can already hold categorical features. What does not work is what comes after: most
of the code treats a code as a number. From reading the code:

| Step                      | With a categorical column                                                        |
| ------------------------- | -------------------------------------------------------------------------------- |
| `NAM`, `SplineNAM`, ...   | the shape function depends on the arbitrary order of the categories              |
| `DNAMite`                 | smoothing (`gamma > 0`) mixes categories with neighbouring codes                 |
| `MinMaxScaler`            | scales the codes unless `features=data.numerical_features` is given              |
| `MissingIndicatorImputer` | replaces a missing category by the mean of the codes, which is not a category    |
| `shape_curves`, surfaces  | evaluate a regular grid from the lowest to the highest code, including `1.37`    |
| `plot_shape_curves`       | draws a line and a histogram over the codes, without the labels                  |
| screening, `purify`       | reject NaN; above `num_bins` (32) distinct values, categories share a bin        |
| `state_dict`              | `NATT` checks the numbers of categories, not the labels: a reordering loads fine |

Apart from the rejected NaN, none of these raises an error, which goes against the goal of "no
silent wrong answer" of [target_state.md](target_state.md).

## 2. Properties

The **today** column says whether `main` has the property: yes, partly, no, or new for what only
makes sense with categorical features.

### 2.1 Data representation

| Id  | Property            | Statement                                                                             | Today  |
| --- | ------------------- | ------------------------------------------------------------------------------------- | ------ |
| R1  | One type            | Real and synthetic datasets have the same class                                       | no     |
| R2  | Self-described      | The data say the name and type of each column, and the labels of the categories      | partly |
| R3  | Stable positions    | Column `j` is feature `j` in the data, the model terms and the explanations           | yes    |
| R4  | One scalar each     | A feature is one scalar per row, in one `float32` tensor `(N, F)`                 | yes    |
| R5  | Missing is explicit | Missing values are marked the same way for every type: NaN or a mask (section 5.3)    | yes    |
| R6  | Deterministic codes | A code depends on the declared categories, not on the values that are present         | partly |
| R7  | No unknown category | A value outside the categories is an error, not a code                                | partly |
| R8  | Checked             | Shapes and names agree at construction; codes are integers in range or NaN            | partly |
| R9  | Reversible labels   | Each code can be turned back into its label                                           | yes    |
| R10 | Original units      | Numerical values can be shown in the units of the raw data                            | partly |
| R11 | Usable for serving  | Data without targets have the same representation                                     | no     |
| R12 | Ground truth        | Known contributions can be attached to a dataset                                      | partly |
| R13 | Consistent subsets  | Selecting or splitting rows keeps all the metadata                                    | partly |
| R14 | Light               | Holding and using the data only needs `torch`; `polars` is only needed to read frames | yes    |

R6 and R7 are partly there: an enum or `categories` fixes the codes and rejects other values, but an
inference frame with its own enum type gets other codes without an error.

### 2.2 Data pipelines

A data pipeline is the code that generates the representation: parsing (`to_tensors`) and fitted
transforms (`MinMaxScaler`, `MissingIndicatorImputer`).

| Id  | Property          | Statement                                                                          | Today       |
| --- | ----------------- | ---------------------------------------------------------------------------------- | ----------- |
| P1  | Fit on training   | Statistics come from the data given to `fit`, and are fixed afterwards             | yes         |
| P2  | Same at serving   | The same fitted pipeline gives the same values in training and inference           | partly      |
| P3  | Schema in and out | A step says what schema it accepts and returns                                     | no          |
| P4  | Type aware        | A numerical transform cannot change a categorical column                           | no          |
| P5  | Keeps missingness | NaN stays NaN unless a step is asked to impute                                     | yes         |
| P6  | Column isolated   | An output column depends on one input column, so it can be explained by a feature  | yes         |
| P7  | Composable        | Steps can be chained, and replaced by external code that respects the schema       | partly      |
| P8  | Invertible        | A numerical transform maps back to the raw units                                   | partly      |
| P9  | Persisted         | The fitted state and configuration round trip                                      | partly      |
| P10 | Portable          | Steps run on any device, and can be exported and compiled                          | no          |
| P11 | Pure              | A step does not modify its input, and draws randomness only from a given generator | yes         |

P2 is partly there because nothing ties a fitted step to a model. P9: the columns selected in
`MinMaxScaler` are not in its `state_dict`. P10: see the probe in section 8.

### 2.3 Models

The first table is the list of [design.md](../docs/docs/dev/design.md), which holds today and must
keep holding with categorical features. [design.md](../docs/docs/dev/design.md) has the full
statements and the tests that enforce them.

| Property                  | What categorical features add                                        |
| ------------------------- | -------------------------------------------------------------------- |
| NAM-like models only      | nothing                                                              |
| PyTorch                   | no new dependency                                                    |
| Additive                  | nothing                                                              |
| One path                  | nothing                                                              |
| Fixed structure           | the numbers of categories are part of the structure                  |
| Isolated terms            | nothing                                                              |
| Missing values            | a missing category reaches one handler                               |
| Trainable                 | categorical models are in the loss matrix                            |
| Fully explainable         | categorical terms and mixed pairs can be evaluated and plotted       |
| Zero means no effect      | a table of zeros switches a term off                                 |
| Original units            | labels instead of codes                                              |
| No stale state            | nothing                                                              |
| Reproducible per device   | nothing                                                              |
| Controlled randomness     | nothing                                                              |
| Any device                | nothing                                                              |
| `float32` by default      | codes are exact up to 2^24                                           |
| Typed                     | nothing                                                              |
| Documentation up to date  | nothing                                                              |
| One contract              | a model or tool that cannot handle a categorical column raises       |
| Extensible                | a categorical term is a new shape module, with no change to tools    |
| Explicit data fitting     | numbers of categories are given at construction, not by `initialize` |
| Portable                  | nothing                                                              |
| Compilable                | the lookup has no data-dependent branch                              |
| Strict arguments          | invalid numbers of categories are rejected                           |
| Light imports             | nothing                                                              |
| Layered                   | models may import the schema from `xainam.data`, not the reverse     |
| Readable reports          | reports show names and labels                                        |

Properties about the input that this design adds:

| Id  | Property             | Statement                                                                      |
| --- | -------------------- | ------------------------------------------------------------------------------ |
| M1  | Preprocessing free   | A model does not know how its input was produced                               |
| M2  | Declared types       | A model knows which columns are categorical and their numbers of categories    |
| M3  | Order free           | Renaming or reordering categories does not change what a model can express     |
| M4  | Queryable            | A tool can ask a model for M2, as a capability                                 |
| M5  | No silent bad code   | A code out of range never reads the parameters of another category or feature  |

## 3. Approaches to represent categorical features

A categorical value can be turned into numbers in several ways. What matters here is where each one
lives: in the **stored data**, in a **pipeline**, or inside the **model**.

| Approach                  | Values                          | Fitted on              | Keeps one column per feature | Explanation reads as          |
| ------------------------- | ------------------------------- | ---------------------- | ---------------------------- | ----------------------------- |
| Strings                   | labels                          | nothing                | yes, but not a tensor        | one effect per label          |
| Codes                     | `0, 1, ..., K-1`                | declared categories    | yes                          | one effect per label          |
| Ordinal                   | codes with a meaningful order   | user knowledge         | yes                          | a curve over ordered levels   |
| One-hot                   | `K` columns of 0 and 1          | declared categories    | no                           | `K` terms to group again      |
| Binary or hashing         | a few columns                   | nothing                | no                           | not readable per category     |
| Count or frequency        | frequency in training           | features               | yes                          | categories can collide        |
| Target encoding           | mean target of the category     | features and targets   | yes                          | a curve over target means     |
| Learned value (table)     | one number per category, output | model, by gradient     | yes (codes in)               | one effect per label          |
| Learned embedding         | a vector per category           | model, by gradient     | yes (codes in)               | one effect per label, via MLP |

- **One-hot** is the classic choice and needs no change to the models, but it breaks "one feature,
  one term": importance, pruning, screening and plots would have to know which columns belong
  together, and the missing category needs a convention.
- **Count and target encodings** are numerical features in disguise. They are valid preprocessing
  (and M1 lets a user apply them), but two categories with the same value become the same, target
  encoding can leak the target, and the curve is no longer about categories.
- **Ordinal** values are numerical features: declare them as such.
- **Tables and embeddings** are not data representations: they are parameters of a model, whose
  input is the code.

**Recommendation: the data stores codes, the model chooses the encoding.** Codes keep R3, R4, R5 and
R9, lose no information, and every other approach can be derived from them.

## 4. Where to store the codes

### Option A: one float matrix of codes and a description of the columns (today)

```text
features: float32 (N, F)    categories: {1: ("Female", "Male")}
```

- Pros: nothing changes in the model signature, `fit`, the batching, the explanations,
  `torch.compile` or export; column `j` is feature `j` everywhere; NaN marks missing for both kinds.
- Cons: the type of a column is only in the metadata, so a tensor alone is ambiguous; codes need a
  `.long()` in the model; `float32` is exact only up to 2^24 codes (not a practical limit).

### Option B: two tensors, `numerical` (float) and `categorical` (long)

- Pros: the types are explicit; no cast; embedding lookups are direct.
- Cons: every signature changes (models, blocks, `fit`, losses helpers, metrics, explanations); the
  position in a tensor is no longer the feature index used by `terms`, so a mapping is needed; a
  missing category needs a sentinel such as `-1`; a term mixing both kinds reads two tensors.

### Option C: a mapping (or `TensorDict`) with one tensor per feature

- Pros: natural for mixed types, strings of different cardinalities, or later vector features
  (text, images, sequences).
- Cons: same signature changes as B; the vectorized shape modules, which stack all the features,
  must stack again at each batch; `tensordict` would be a new required dependency.

### Option D: an expanded matrix (one-hot in the data) and a map from columns to features

- Pros: models stay purely numerical; works with every existing shape module if a term may have
  several columns.
- Cons: "feature" and "column" become different concepts, which touches the terms, the importance,
  purification and the plots; wide and wasteful with a high cardinality; the codes are lost.

**Recommendation: A**, with the description of the columns made a first class object (section 5).

B or C would pay off if the inputs stopped being scalar per feature. That is not in the scope of the
package today.

## 5. Proposed representation

### 5.1 Describing the columns

| Schema shape                                        | Pros                                     | Cons                                        |
| --------------------------------------------------- | ---------------------------------------- | ------------------------------------------- |
| `names` and `categories: {column: labels}` (today)  | small, sparse                            | two containers to keep in step              |
| one object per column: `NumericalFeature`, ...      | one place per feature, new types are easy | more classes                               |
| `names` and `types: ("numerical", "categorical")`   | simple                                   | labels are stored elsewhere                 |

One object per column is preferred:

```python
@dataclass(frozen=True)
class NumericalFeature:
    name: str


@dataclass(frozen=True)
class CategoricalFeature:
    name: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSchema:
    features: tuple[NumericalFeature | CategoricalFeature, ...]
```

The schema offers `names`, `numerical_features` and `categorical_features` (`{column: K}`). It
holds no statistics: it says what the columns are, not how they were computed.

### 5.2 The dataset

```python
@dataclass(frozen=True)
class TabularData:
    features: torch.Tensor  # (N, F), codes and NaN
    schema: FeatureSchema
    targets: torch.Tensor | None = None  # (N, O)
    target_names: tuple[str, ...] = ()
    class_names: tuple[str, ...] = ()
    contributions: torch.Tensor | None = None  # (N, F, O), ground truth
```

`targets` is optional for R11. The price is a `None` check where targets are needed; the alternative
is a second class for features alone.

A transformed dataset is a `TabularData` too, with the same schema when the columns do not change.

### 5.3 Missing values: NaN or a mask

A second tensor could mark the missing values. The options:

| Option                        | Tensors                                   | Pros                                       | Cons                                          |
| ----------------------------- | ----------------------------------------- | ------------------------------------------ | --------------------------------------------- |
| NaN only (today)              | `features`                                | one input everywhere; nothing to keep in step | imputing erases the information; no reason   |
| Optional boolean mask         | `features`, `missing` `(N, F)`            | an imputed value stays marked as missing   | two tensors to carry and keep consistent      |
| Optional mask of reason codes | `features`, `missing` `(N, F)`, integers  | several reasons for a missing value        | the same, plus the names of the reasons       |

What a mask would make possible:

- An imputer keeps the number and order of the columns, and records what was missing in the mask,
  instead of appending indicator columns. The schema does not change.
- Several reasons for a missing value, discussed in [missing_values.md](missing_values.md).
- A value and its missingness at the same time, for the models that use both.

What it costs:

- **Signatures.** The models, `fit`, the explanations and the tools that take `data` must accept
  and pass the mask. A tool that forgets it gives a plausible wrong answer.
- **Composition.** `nn.Sequential` passes one tensor, so chaining modules (section 8) needs another
  way to pass the two.
- **Two sources of truth.** The rule must be stated when a value is NaN and the mask says observed.

A way to keep it cheap is a keyword-only `missing` argument (`model(x, missing=mask)`), where
`None` means "derive it from NaN". Existing calls keep working, and the mask is only needed when the
values were imputed or have reasons. `TabularData` would get an optional `missing` field, which
`split_data` must carry. This is not decided. The design should not prevent adding it: section 5
keeps NaN as the default.

### 5.4 Use by the models

A model takes the tensor and, at construction, only integers (M1, M2):

```python
model = NAM(
    num_features=data.features.shape[1],
    categorical_features=data.schema.categorical_features,  # {1: 2}
)
output = model(data.features)
```

`fit`, the batching, the losses and the penalties keep receiving tensors.

### 5.5 Use by the explanations

An explanation needs two kinds of information. The model provides what is needed to _compute_ it,
and the schema what is needed to _read_ it.

| Tool                               | Needs from the model            | Needs from the data            | With categorical features                          |
| ---------------------------------- | ------------------------------- | ------------------------------ | -------------------------------------------------- |
| `feature_importance`, groups       | contributions                   | rows                           | nothing changes                                    |
| `local_contributions`              | contributions                   | rows; names, labels to display | show the label of the value of each row            |
| `shape_curves`                     | which columns are categorical   | range of the numerical columns | evaluate each code, not a regular grid             |
| `shape_surfaces`                   | which columns are categorical   | ranges                         | the grid of a categorical side is its codes        |
| missing effect                     | missing handling                | nothing                        | the value of a NaN input, as today                 |
| `plot_shape_curves`, surfaces      | the curves                      | density; names, labels         | bars and category counts instead of histogram      |
| `purify`, screening                | terms                           | rows                           | one bin per category; decide how to treat NaN      |
| `pattern_gam`                      | contributions                   | rows, targets                  | nothing changes                                    |
| reports                            | terms                           | names                          | nothing changes                                    |

Two consequences for the outputs of the explanations:

- A curve of a categorical feature has `K` points, not `num_points`. `ShapeCurve` can keep its
  fields, with `x` holding the codes, plus `categories: tuple[str, ...] | None`. Curves then have
  different lengths, which the single shared grid of `shape_curves` handles by padding.
- The labels and names reach the tools through one optional `schema` argument, which can replace
  `feature_names`. Without it, the tools still work and show indices and codes, because the model
  says which columns are categorical (M4). The `scaler` argument only applies to numerical columns.

## 6. Merging `AdditiveData` into `TabularData`

### Option 2a: one class with an optional `contributions` (proposed)

The class of section 5.2, used for synthetic data too.

- Pros: one type for every dataset; `split_data` and `add_noise_features` work on real data too; the
  synthetic datasets can have categorical features and be summarized like the others.
- Cons: code that needs the ground truth must handle `None`, and `ty` will ask for the check;
  `AdditiveData.names` mixes two things that must be separated.

Points to settle:

- **`names`.** In `AdditiveData` it is the name of the _function_ of each feature (`"sine"`), not of
  the feature. Option: use `feature_names` for it (`("sine", "noise_0", ...)`, which must then be
  unique), or add an optional `function_names`. Using `feature_names` is simpler.
- **Meaning of `contributions`.** It is the ground truth, of shape
  `(num_examples, num_features, num_outputs)`: one row per feature, while a model returns one per
  _term_. A synthetic dataset with a true interaction would need a `contribution_terms` field. Add it
  only with the first such dataset, but say in the docstring that the contributions are per feature.
  The name `true_contributions` would avoid the confusion with `AdditiveOutput.contributions`.
- **Every method must carry every field.** `split_data` and `add_noise_features` rebuild the object;
  with `dataclasses.replace` a new field cannot be forgotten.

### Option 2b: a subclass `AdditiveData(TabularData)` with required `contributions`

- Pros: the type says that the ground truth is there; no `None` checks.
- Cons: two types remain, a dataclass with a required field after defaults needs `kw_only`, and the
  functions must preserve the subclass.

### Option 2c: a wrapper `GroundTruth(data: TabularData, contributions)`

- Pros: `TabularData` stays about real data.
- Cons: `split` and `add_noise_features` must split two objects together; more verbose.

**Recommendation: 2a.** The only cost is a `None` check in the few places that compare with the truth.
It is independent of the rest and can be done first.

## 7. Adapting the models

### 7.1 How a model learns which columns are categorical

- **`categorical_features={column: num_categories}`** (keyword-only, as `NATT`). Explicit, only
  integers, consistent with `main`. The labels are not checked when a `state_dict` is loaded.
- **`schema=FeatureSchema`.** One object, and the labels can be saved and checked. It changes how
  every model is built, and labels are strings, which need extra state to be saved.
- **Inferred by `initialize`** from the values. Rejected: the parameters depend on the number of
  categories, so they must exist at construction, and guessing the type from values is unreliable.

Recommendation: `categorical_features`. It keeps the models independent of the data: they only see
integers, and the labels stay in the schema.

### 7.2 How a categorical term is computed

- **A table: one value per category and output** (new `CategoricalShapeModule`). It is exactly the
  most general function of a categorical feature, equivalent to one-hot encoding and a linear layer.
  Very cheap, no activation, and the "curve" is a bar chart read from the weights. It does not share
  strength between categories, so rare categories need weight decay.
- **An embedding followed by an MLP.** Shares parameters across terms or categories and can help
  with a high cardinality, but a main effect cannot express more than the table does.
- **One-hot into the existing MLP.** Same expressiveness, more parameters, and it needs variable
  input sizes per term, which the grouped layers do not have.
- **One joint term for all categorical features** (`NATT`). Models their interactions, but the
  effect of one category is no longer readable.

Recommendation: the table. Each table has one extra row for a missing category (NaN), so the module
has `handles_missing = True`.

### 7.3 Unknown categories

A category that was not seen in training raises an error. A missing value is not an unknown
category: it stays NaN and has its own row.

- **Where to raise.** When the data are parsed, which is the only place that sees the labels.
  `to_tensors` already raises for a value that is not in `categories`. Two gaps remain: an inference
  frame with its own enum type, converted without `categories`, gets other codes silently, and
  `to_tensors` requires target columns, which do not exist at inference. Both can be closed by
  converting features with the training schema (`to_tensors(frame, schema=train.schema)` or a
  separate function).
- **Codes built by hand.** A model cannot raise on a code out of range without reading the values
  in `forward`, which synchronizes the device at every batch and breaks `torch.compile`. The table
  can return NaN for such a code, so the mistake is visible in the output. It must not index
  another row of the table.
- **`NATT`.** It gives the embedding of the unknown category to a code out of range. Following this
  rule is a behaviour change: only NaN would use that embedding.

### 7.4 Effect on the existing pieces

The engine needs little: `AdditiveModel` is already made of blocks, so a model builds a numerical
block and a categorical block, as `NATT` does. The order of the terms then needs care, because
`main_effect_terms` users expect term `i` to be feature `i`.

| Piece                              | Change                                                                    |
| ---------------------------------- | ------------------------------------------------------------------------- |
| `NAM`, `MultitaskNAM`              | categorical main effects use the table                                    |
| `SplineNAM`, `GPNAM`, `BayesNAM`   | same; `BayesNAM` needs a variational table, splines have no roughness     |
| `DNAMite`                          | one bin per category, without smoothing                                   |
| `NODEGAM`                          | splits on codes depend on their order: one-hot inside the block, or raise |
| Other models                       | to be checked one by one; raise until supported                           |
| numerical x categorical pair       | one curve per category                                                    |
| categorical x categorical pair     | a two-dimensional table                                                   |
| smoothness and monotonicity        | skip or reject categorical terms                                          |

The changes to the explanations are in section 5.5.

A model that does not support categorical features should ideally reject them. It cannot detect them
from the tensor, so the check has to be where the schema is known: at construction with a `schema`,
or in the documentation with `categorical_features`.

## 8. Which part generates what

This section is about generation, which is not the current focus. It is kept for later.

It helps to sort the transforms by what they need:

| Kind               | Examples                                    | Learned from                 |
| ------------------ | ------------------------------------------- | ---------------------------- |
| Parsing            | strings to codes, nulls to NaN              | the schema, not the values   |
| Fitted statistics  | scaling, quantile transform, imputed means  | the training values          |
| Model structure    | bins, knots, thresholds                     | the training values          |
| Trained encoding   | one value or embedding per category         | the targets, by gradient     |
| Feature generation | indicators, ratios, date parts              | user knowledge               |

Parsing is clearly a data job, and trained encodings and bins are clearly model jobs (`initialize`
already does the latter). The open question is the fitted statistics.

### Design 1: the data does all the preprocessing (closest to `main`)

```text
frame -> to_tensors -> imputer -> scaler -> model(x)
```

- Pros: small, simple models; transforms are computed once; any external tool (scikit-learn) works;
  nothing new to build.
- Cons: the user must apply the same chain at inference and save several `state_dict` next to the
  model; nothing checks that they belong together; a raw input gives a plausible wrong prediction;
  explanations need the scaler passed in; the user must remember which columns to skip.

### Design 2: the model does all the preprocessing

The model takes raw values and codes. It owns the scaling statistics, imputation and encodings as
buffers, fitted by `initialize`.

```python
model = NAM(schema=data.schema)
model.initialize(train.features)  # scaling, bins, ...
model(raw_features)
```

- Pros: one object and one `state_dict` to deploy and export; no train/serve skew; explanations are
  in the original units without a `scaler` argument.
- Cons: every model or `AdditiveModel` gets preprocessing options; the transforms run again at every
  batch; hard to plug in another transform; `initialize` becomes mandatory, and forgetting it must
  raise; the model mixes two responsibilities.

### Design 3: preprocessing modules next to the model (recommended)

Parsing stays in the data. Each fitted statistic lives in its own small module. The model owns its
structure and its encodings, and takes preprocessed values and raw codes. Nothing wraps them.

```python
imputer = MissingIndicatorImputer(2).fit(train.features)
scaler = MinMaxScaler(3, features=[0]).fit(imputer(train.features))
model = NAM(num_features=3, categorical_features={1: 2})

fit(model, scaler(imputer(train.features)), train.targets, loss=loss)
output = model(scaler(imputer(features)))
```

The only contract between the preprocessing and a model is what the model is built with and what
its input holds: a tensor of shape `(batch_size, num_features)`, the columns that are categorical
with their numbers of categories, codes in range, and NaN for a missing value. A model never knows
how the numbers were made, so any transform that respects this works, including one from outside
the package.

- Pros: each part has one job; the models do not depend on the preprocessing; `fit` receives
  transformed data once; transforms can be added, removed or swapped.
- Cons: the user keeps the modules together, saves one `state_dict` per module (or one of an
  `nn.Sequential`) and passes the scaler to the explanations; nothing checks that the modules match
  the model; the indicator method changes the number and order of the columns (see below).

**What can be combined today.** A probe with `torch` 2.16.0 on CPU chained the existing modules,
`nn.Sequential(imputer, scaler, model)`:

| Module                           | Eager | `torch.export` | `torch.compile(fullgraph=True)` |
| -------------------------------- | ----- | -------------- | ------------------------------- |
| `NAM`                            | works | works          | works                           |
| `MinMaxScaler`                   | works | fails          | fails                           |
| `nn.Sequential(scaler, model)`   | works | fails          | fails                           |

The preprocessing modules fail on a data-dependent branch: `if not self.fitted` in `forward`
(`MissingIndicatorImputer` has the same one, and also failed in the chain). The "Compilable"
property of [design.md](../docs/docs/dev/design.md) covers layers, shape modules and models, not
them. So several modules can already predict together, but exporting them needs this check to
change first, for example by keeping the fitted state in a Python attribute restored on load. That
has not been tried. A boolean mask that selects columns, as for the indicators, must be checked
too.

A wrapper (`Pipeline(preprocessor, model)`) is not part of the recommendation: `nn.Sequential`
covers prediction, and the tools keep working on the model and preprocessed data.

### Design 4: each block preprocesses its features

The scaling of a feature is a property of its shape module (`FeatureTerms(terms, module,
transform=...)`).

- Pros: each term can have its own transform; raw inputs; fits the extensibility of blocks.
- Cons: a feature used by a main effect and several pairs has its statistics duplicated, and they
  can diverge; models with shared bases (`NBM`) or their own blocks each need the logic; the most
  invasive option.

### Comparison

| Criterion                        | 1. data | 2. model | 3. modules      | 4. block |
| -------------------------------- | ------- | -------- | --------------- | -------- |
| Risk of train/serve mismatch     | high    | low      | medium          | low      |
| Size of the change               | none    | large    | small           | large    |
| Custom transforms                | easy    | hard     | easy            | medium   |
| One artifact to deploy           | no      | yes      | no              | yes      |
| Models independent of the data   | yes     | no       | yes             | no       |
| Cost per batch                   | none    | repeated | none in `fit`   | repeated |
| Explanations in original units   | manual  | built in | with the scaler | built in |

### Missing values and indicators

`MissingIndicatorImputer` appends columns, so it changes the schema: the number of features, their
names and which are categorical. Whatever the design, it needs to return the new schema (for
example `imputer.transform_schema(schema)`). For a categorical column, no imputation is needed:
"missing" can be a category of its own.

## 9. What existing tools and research do

Checked in December 2026 against the pages linked in section 9.6. Libraries change: check again
before relying on a detail.

### 9.1 Containers

| Approach                          | Used by                              | Missing                             | Fit for additive models                                  |
| --------------------------------- | ------------------------------------ | ----------------------------------- | -------------------------------------------------------- |
| one matrix, or a frame, and the list of categorical columns | LightGBM, XGBoost, scikit-learn, EBM, TabPFN | NaN (LightGBM: also negative codes) | column `j` stays feature `j` |
| one tensor per semantic type      | PyTorch Frame (`TensorFrame`)        | NaN for numbers, `-1` for categories | columns are grouped by type, so terms need a mapping     |
| one tensor per feature            | `TensorDict`, Keras feature inputs   | per tensor                          | flexible, but the vectorized modules must stack again    |

PyTorch Frame groups by type because it also handles text, lists of categories and embeddings, and
its encoders turn every column into a vector before mixing them. An additive model never mixes
columns outside its terms and indexes them by position, so grouping costs more than it brings here.
None of the pages read uses a mask tensor to store the data. `torch.masked` is still a
[prototype](https://docs.pytorch.org/docs/main/masked.html): a mask, if added, should be a plain
boolean tensor.

### 9.2 Where the vocabularies and statistics live

| Placement                                        | Used by                                                        |
| ------------------------------------------------ | -------------------------------------------------------------- |
| inside the fitted model                          | LightGBM (pandas categories), XGBoost 3.1+ (Python, dataframes), EBM, TabPFN |
| computed by the data, applied inside the model   | PyTorch Frame: column statistics, then normalization and imputation in the encoders |
| optional: in the model or in the input pipeline  | Keras preprocessing layers                                     |
| external transforms, model sees numbers          | NODE-GAM (target encoding and quantile transform)              |

The libraries that accept raw frames keep the categories with the model, so that inference data are
coded as training data. Keras documents that preprocessing inside the model reduces training-serving
skew, and also supports training with a separate pipeline and exporting both together.

Our models take tensors, and are meant to be independent of the preprocessing, so they cannot code
raw values. The lesson still applies: **the vocabulary must be saved with the model.** This design
had it only as an open question. It does not need the model to read the labels: a checkpoint can
hold the schema, the `state_dict` of the preprocessing modules and the one of the model, with a
helper that loads them together and checks that the numbers of categories agree. Without it, a
reordered vocabulary loads and predicts wrong values.

PyTorch Frame suggests a **design 5** for section 8: the data compute column statistics, and the
model receives them at construction and applies them. It keeps one source of statistics and one
artifact, but the model then knows about preprocessing, against the first requirement.

### 9.3 Unknown categories and missing values

| Tool          | Category not seen in training                                                  |
| ------------- | ------------------------------------------------------------------------------ |
| scikit-learn  | treated as missing                                                             |
| LightGBM      | treated as missing                                                             |
| EBM           | a dedicated "unseen" bin next to the "missing" bin                             |
| XGBoost       | no automatic answer: the documentation suggests an "unknown" category, among others |
| TabPFN, PyTorch Frame | not stated in the pages read                                           |

Raising an error, as decided, is stricter than these defaults. It fits "no silent wrong answer". The
EBM layout shows that "missing" and "unseen" are different things, which section 7.3 keeps.

### 9.4 Encodings of a single value

- **Numerical features.** [Piecewise linear and periodic embeddings](https://arxiv.org/abs/2203.05556)
  turn one value into a vector, often with bins from the training quantiles. The authors present the
  piecewise linear one as preprocessing. In an additive model, a vector built from one feature stays
  inside its term, so it belongs to the shape module, fitted by `initialize`, as the bins of
  `DNAMite` already are. It does not change the data representation.
- **Categorical features.** [NODE-GAM](https://arxiv.org/abs/2106.01613) uses target encoding. The
  curve is then drawn over target means, not over categories, so the explanation loses the labels
  unless the mapping is kept and inverted. This supports codes in the data and a table in the model.
- **Missing values.** The [NAM paper](https://arxiv.org/abs/2004.13912) reports a jump in a shape
  function caused by mean imputation: the imputed patients sit at the mean. An imputation that is
  not recorded misleads the explanation, which is the case for keeping NaN or a mask.
  [missing_values.md](missing_values.md) reviews the approaches.

### 9.5 What this changes

| Topic                  | Before                       | Now                                                              |
| ---------------------- | ---------------------------- | ---------------------------------------------------------------- |
| one tensor of codes    | recommended                  | unchanged: common for tabular libraries, and keeps positions     |
| labels of categories   | saving them was open         | save the schema with the model, in one checkpoint                |
| unknown category       | error                        | unchanged, and knowingly stricter than the usual default         |
| missing values         | NaN, mask to consider        | unchanged; no `torch.masked`                                     |
| numerical embeddings   | not discussed                | a shape module concern, outside the representation               |
| multi-valued and text  | out of scope                 | would need another container, such as PyTorch Frame's            |

A second lesson for the explanations: in EBM, the bins and their lookup tables are both the model
and what is plotted. Our equivalent is to give every feature an **axis**: the model values to
evaluate and how to show them (raw units for a number, labels for a category, plus "missing"). Curves,
surfaces, plots and local explanations would all read it, instead of each combining `scaler`,
`feature_names` and categories.

### 9.6 Sources

- [XGBoost, categorical data](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html)
- [LightGBM, advanced topics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html)
- [scikit-learn, categorical support](https://scikit-learn.org/stable/modules/ensemble.html#categorical-support-gbdt)
- [InterpretML, EBM internals](https://interpret.ml/docs/ebm-internals-regression.html)
- [PyTorch Frame paper](https://arxiv.org/abs/2404.00776) and
  [introduction](https://pytorch-frame.readthedocs.io/en/latest/get_started/introduction.html)
- [TabPFN classifier](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/classifier.py)
- [Keras preprocessing layers](https://www.tensorflow.org/guide/keras/preprocessing_layers)
- [TensorDict](https://github.com/pytorch/tensordict)

## 10. Recommendation and steps

Store codes in one float tensor, describe the columns with a `FeatureSchema`, use one `TabularData`,
and let the models choose the encoding. In short: **the data say what the columns are, the model
says how it uses them, and the explanations combine both.** The schema is saved with the model.

Steps on the representation, as small stacked pull requests:

1. Add `FeatureSchema` and use it in `TabularData` (breaking change).
2. Merge `AdditiveData` into `TabularData` (breaking change).
3. Add `CategoricalShapeModule`, with its case in `tests/registry.py`.
4. Add `categorical_features` to `NAM` and `MultitaskNAM`, with the capability.
5. Add the feature axes, and make `shape_curves`, the plots and the local explanations use them.
6. Save and load the schema, the preprocessing and the model in one checkpoint.
7. Extend to screening, `purify`, pairs and the other models, including the change of `NATT`.

The generation (converting inference data with the training schema, preprocessing modules that are
schema aware and exportable) comes after.

## 11. Open questions

- Is one object per column the right shape for the schema?
- Is a mask of missing values needed (section 5.3), and with reason codes? It is easier to plan
  before the signatures of the explanations change.
- Should `targets` be optional, or should features without targets have their own class?
- A category declared in the schema but absent from the training rows has a table row that is never
  trained. Is it "not seen in training", and so an error?
- Should a missing target be allowed? `to_tensors` turns it into NaN today.
- Are ordered categories needed, or is declaring them numerical enough?
- Should the checkpoint be a `xainam` helper, or only a documented convention?

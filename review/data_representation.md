# Representing the data: categorical features and preprocessing

This document explores how `xainam` could represent tabular data with numerical and categorical
features, and which part of the package should preprocess what. It is a brainstorm: it compares
designs and recommends one, and changes no code.

Two requirements are settled:

- The models are as independent of the data preprocessing as possible. A single module from raw
  inputs to contributions is not required: several modules are fine.
- A category that was not seen in training is an error.

It covers four questions, which are mostly independent:

1. Should `AdditiveData` and `TabularData` be one class? (section 2)
2. How are categorical values stored in memory? (section 3)
3. Which part preprocesses the data: the data, the model, or something between? (section 4)
4. How do the models handle the types of features? (section 5)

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
  `DNAMite` gets close, with one bin per distinct value.

So `TabularData` can already _hold_ categorical features. What does not work is what comes after:
the other models and tools treat a code as a number. From reading the code:

| Step                      | With a categorical column                                                        |
| ------------------------- | -------------------------------------------------------------------------------- |
| `NAM`, `SplineNAM`, ...   | the shape function depends on the arbitrary order of the categories              |
| `DNAMite`                 | smoothing (`gamma > 0`) mixes categories with neighbouring codes                 |
| `MinMaxScaler`            | scales the codes unless `features=data.numerical_features` is given              |
| `MissingIndicatorImputer` | replaces a missing category by the mean of the codes, which is not a category    |
| `shape_curves`, surfaces  | evaluate a regular grid from the lowest to the highest code, including `1.37`    |
| `state_dict`              | `NATT` checks the numbers of categories, not the labels: a reordering loads fine |

None of these raise an error, which goes against the goal of "no silent wrong answer" of
[target_state.md](target_state.md). That document also lists categorical encoding as "deliberately
not proposed": adopting the recommendation below means reversing that decision for the encoding that
is part of the model (one value per category), and keeping it for the rest.

## 2. Merging `AdditiveData` into `TabularData`

### Option 2a: one class with an optional `contributions` (proposed)

```python
@dataclass(frozen=True)
class TabularData:
    features: torch.Tensor
    targets: torch.Tensor
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    class_names: tuple[str, ...] = ()
    categories: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    contributions: torch.Tensor | None = None
```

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

## 3. Storing categorical values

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

**Recommendation: A**, with the description of the columns made a first class object so that it can
be passed around and checked:

```python
@dataclass(frozen=True)
class FeatureSchema:
    names: tuple[str, ...]
    categories: Mapping[int, tuple[str, ...]]  # absent column = numerical
```

`TabularData.schema` would return it (or hold it in place of `feature_names` and `categories`). It
belongs to `xainam.data`, below `xainam.models` in the import layers, so models can accept it. An
`ordered` flag or other kinds (cyclic, count) can be added later without changing the tensors.

B or C would pay off if the inputs stopped being scalar per feature. That is not in the scope of the
package today.

## 4. Which part preprocesses what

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

## 5. Adapting the models

### 5.1 How a model learns which columns are categorical

- **`categorical_features={column: num_categories}`** (keyword-only, as `NATT`). Explicit, only
  integers, consistent with `main`. The labels are not checked when a `state_dict` is loaded.
- **`schema=FeatureSchema`.** One object, and the labels can be saved and checked. It changes how
  every model is built, and labels are strings, which need extra state to be saved.
- **Inferred by `initialize`** from the values. Rejected: the parameters depend on the number of
  categories, so they must exist at construction, and guessing the type from values is unreliable.

Recommendation: `categorical_features`. It keeps the models independent of the data: they only see
integers, and the labels stay in the schema.

### 5.2 How a categorical term is computed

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

### 5.3 Unknown categories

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

### 5.4 Effect on the existing pieces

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
| `shape_curves`, `shape_surfaces`   | the grid of a categorical column is its codes; return the labels          |
| plots                              | bars and heatmaps for categorical terms                                   |
| screening, `purify`                | one bin per category; check that codes are never merged                   |
| smoothness and monotonicity        | skip or reject categorical terms                                          |

The tools need to know which columns are categorical. A capability (`HasCategoricalFeatures`,
following `xainam.utils.capabilities`) lets them ask the model, without a new argument.

A model that does not support categorical features should ideally reject them. It cannot detect them
from the tensor, so the check has to be where the schema is known: at construction with a `schema`,
or in the documentation with `categorical_features`.

## 6. Recommendation and steps

Data representation A with a `FeatureSchema`, one `TabularData` (2a), preprocessing design 3, and a
table for categorical terms. In short: **the data says what the columns are, the preprocessing
modules learn statistics of the numerical ones, the model learns everything that depends on the targets or defines
its structure.**

Small stacked pull requests, each useful on its own:

1. Merge `AdditiveData` into `TabularData` (breaking change).
2. Add `FeatureSchema`, and convert inference data with it, raising on unknown categories.
3. Add `CategoricalShapeModule`, with its case in `tests/registry.py`.
4. Add `categorical_features` to `NAM` (and `MultitaskNAM`).
5. Make `shape_curves` and the plots handle categorical terms.
6. Make the preprocessing modules exportable and compilable.
7. Extend to categorical pairs, then to the other models, including the change of `NATT`.

## 7. Open questions

- Should `FeatureSchema` replace `feature_names` and `categories` in `TabularData`, or be a property?
- Is exporting the preprocessing with the model needed, or is exporting the model enough?
- Are ordered categories needed? They can be treated as numbers today, at the user's choice.
- Should the labels be saved, so that a model or a schema with reordered labels fails at load time?

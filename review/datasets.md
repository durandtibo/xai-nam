# Brainstorming: the datasets of `xainam.datasets`

The goal is to decide what `xainam.datasets` contains and how a user loads a dataset: from the
disk, and by downloading it when it is not there, as `sklearn.datasets.fetch_california_housing`
does. This document lists ideas with their pros and cons. This change only adds this document.

Decided:

- **The goal is to reproduce papers.** A dataset is added because a paper to reproduce uses it.
- **`xainam` owns no copy of the data.** It downloads it from a third party, and states the license
  of each dataset.
- **A loader returns the raw data.** Preprocessing depends on the model and the experiment, so no
  loader imposes one.
- **The data comes from existing libraries** (scikit-learn, OpenML, Hugging Face) when they have
  it, and from the original host otherwise. These libraries are optional dependencies.
- **Categorical features must be easy to separate from the numerical ones.** Integer codes are the
  preferred tensor form, but the raw data is not assumed to be coded.
- **The raw data is a `polars` DataFrame**, and `to_tensors` builds the tensors (sections 3 and 4).
- **`fetch_dataset(name)` is the main way to load a dataset**, next to the `fetch_*` functions and
  the classes, which hold the logic (section 2).

Statements about `main` come from reading the code (`ee1cb0b`). The licenses of section 6 say how
they were checked (2026-12-26). The statements marked *probe* were run on 2026-12-27 with
scikit-learn 1.10.0 and polars 2.2.0. The other statements about external sources and libraries are from
memory and **must be checked before implementing a loader**.

## 1. Where we are

The package is not empty. The core of the request already works for one dataset:

```python
from xainam.datasets import fetch_fico_heloc

data = fetch_fico_heloc()  # downloads on the first call, then reads the disk
data.features, data.targets, data.feature_names
```

| Piece              | Today                                                                                 |
| ------------------ | ------------------------------------------------------------------------------------- |
| `TabularData`      | `features`, `targets`, `feature_names`, `target_names`, `class_names`                 |
| `BaseDataset`      | `download`, `is_downloaded`, `load`, `fetch`; a child sets `name`, `files`, `_read`   |
| `RemoteFile`       | file name, URL, SHA-256                                                               |
| `get_data_dir`     | argument, `XAINAM_DATA_DIR`, `.env`, `~/.cache/xainam/datasets`                       |
| `fetch_fico_heloc` | the only dataset; `download=False` forbids the network                                |
| Download           | `torch.hub.download_url_to_file`: temporary file, hash check, then move               |

So the open questions are less about the mechanism than about:

1. which datasets to ship;
2. what the user-facing API looks like when there are ten of them, not one;
3. what metadata and preprocessing a loader provides;
4. how robust the download has to be.

Gaps seen while reading:

- There is no way to list the available datasets.
- `TabularData` does not say which features are categorical, ordinal or binary, nor the task
  (regression, binary classification, ...).
- No split: every user writes their own.
- `load` hashes every file on every call. This is negligible for FICO and probably not for a file of
  a few hundred MB.
- A dataset has exactly one URL per file: if the host disappears, a new release is needed.
- `benchmarks/california_housing.py` still depends on scikit-learn to get its data.

## 2. API shape

### A. One `fetch_*` function per dataset (current, sklearn style)

```python
data = fetch_california_housing()
data = fetch_fico_heloc(special_as_nan=True)
```

- Pros: discoverable by autocompletion; typed signature with only the options of the dataset; one
  docstring per dataset; already in place.
- Cons: the common arguments (`data_dir`, `download`) are repeated in every function; choosing a
  dataset by name (benchmark script, CLI) needs a mapping written by the caller.

### B. One `load_dataset(name, ...)` entry point (Hugging Face / OpenML style)

```python
data = load_dataset("fico_heloc", special_as_nan=True)
list_datasets()  # ('california_housing', 'fico_heloc', ...)
```

- Pros: one function to learn; easy to loop over datasets; a registry gives the listing for free.
- Cons: options become `**kwargs`, so no autocompletion and weak type checking; a typo in the name
  is a runtime error; documentation of the options is indirect.

### C. Dataset classes (torchvision style)

```python
dataset = FicoHelocDataset(data_dir="~/data", special_as_nan=True)
dataset.download()
data = dataset.load()
```

- Pros: separates the configuration from the actions; one place to add `is_downloaded`, `clear`,
  `info`; users extend it for their own data. Already in place under A.
- Cons: two steps for the common case; more concepts than a function.

torchvision also makes the dataset a `torch.utils.data.Dataset` (`__getitem__`, `__len__`).

- Pros: plugs into `DataLoader`.
- Cons: per-example Python access is slow on tabular data that fits in memory, and `fit` takes
  tensors. A `TensorDataset(data.features, data.targets)` already covers it.

### D. A catalog object

```python
from xainam.datasets import catalog

data = catalog.fico_heloc.fetch()
```

- Pros: autocompletion and listing together.
- Cons: a convention that no other part of the package uses; awkward to document with mkdocstrings
  and to select by a string without `getattr`.

### E. A + B + C (decided)

The three styles are layers over one implementation:

```python
raw = fetch_dataset("fico_heloc")  # B, the main way
raw = fetch_fico_heloc()  # A, typed, for one dataset
dataset = FicoHelocDataset()  # C, holds the logic
dataset.download()
raw = dataset.load()  # disk only
list_datasets()  # ('california_housing', 'compas', ...)
```

- The logic (download, cache, read) is in the `*Dataset` class.
- `fetch_*` builds the class and calls its `fetch`.
- `fetch_dataset` looks up the `fetch_*` function in a dictionary and calls it. `data_dir` and
  `download` are explicit keyword arguments; only the options of a dataset go through `**kwargs`.
- A dataset needs a class, a function and an entry of the dictionary. A test checks that none is
  missing, and that each function accepts the options of its class.

Pros: one function to learn, datasets can be chosen by name, and typed functions remain. Cons:
three ways to do the same thing, so the user guide leads with `fetch_dataset`; the options of a
dataset are not checked or completed through it.

**`fetch` or `load`.** `fetch_dataset`, as `fetch` means "download if needed, then read", in
scikit-learn and in `BaseDataset`, where `load` reads the disk only. `load_dataset`, the name of
Hugging Face, would give `load` two opposite behaviours.

## 3. What a loader returns

| Idea                                             | Pros                                                              | Cons                                                                  |
| ------------------------------------------------ | ----------------------------------------------------------------- | --------------------------------------------------------------------- |
| D1. Tensors only (`TabularData`, current)        | Ready for `fit`; no new dependency                                | Strings must be encoded by the loader: not raw                        |
| D2. A bare `polars` DataFrame                    | Raw, keeps strings and nulls; easy to explore and preprocess      | Loses which columns are targets, and the license                      |
| D3. A DataFrame with its metadata, then tensors  | Raw first; one explicit and shared step to tensors                | Two objects and a new conversion to maintain                          |
| D4. A `pandas` DataFrame with its metadata       | What scikit-learn returns; widely known                           | Looser dtypes (missing integers become floats unless nullable types)  |

**D3, decided.** It is the intermediate representation: the loader stops at the DataFrame, and
everything that depends on the model happens after it.

```python
raw = fetch_dataset("compas")  # hypothetical names and columns
raw.frame  # polars.DataFrame, the source values
raw.target_names  # ("two_year_recid",)
raw.license

# The user preprocesses the frame, with polars.
frame = raw.frame.filter(pl.col("days_b_screening_arrest").abs() <= 30)

data = to_tensors(frame, targets=raw.target_names, features=("age", "sex", "priors_count"))
data.features  # float32, (num_examples, 3)
data.categories  # {1: ("Female", "Male")}
```

- `fetch_dataset`, `fetch_*` and the classes return the same raw object; the name of its class
  is open.
- `to_tensors` returns a `TabularData`, which stays a `torch`-only class. Users who bring their own
  DataFrame can call it too.
- This changes what `fetch_fico_heloc` returns, and `special_as_nan` moves out of it: a breaking
  change.

## 4. From raw data to tensors

### 4.1 What the loader does and does not do

| Idea                                                     | Pros                                        | Cons                                                |
| -------------------------------------------------------- | ------------------------------------------- | --------------------------------------------------- |
| P1. Source values only                                   | No hidden choice                            | Every paper's preprocessing is rewritten by users   |
| P2. Ready to train (scaled, one-hot, imputed)            | One line to a model                         | No universal choice; leaks test statistics          |
| P3. Source values by default, explicit options           | Common variants are easy                    | Each option is code and tests                       |
| P4. Source values, plus separate recipe functions        | The loader stays raw; recipes are testable  | One more function per paper                         |

Recommendation: P1 for the loaders, which only set the column types (for example string to
`pl.Enum`) without changing a value. The preprocessing of a paper is P4: a function that takes the
frame, kept in `benchmarks/` next to the result it reproduces. P3 stays possible for a variant that
many users need and that fits no statistic, such as the FICO special values.

### 4.2 The conversion, and separating numerical and categorical features

In the DataFrame, the column type separates them, and no code is assumed:

```python
import polars.selectors as cs

numerical = raw.frame.select(cs.numeric())
categorical = raw.frame.select(cs.enum() | cs.categorical() | cs.string() | cs.boolean())
```

A source that already stores a category as a number needs the loader, or the user, to cast it to a
string or an enum.

`to_tensors` then applies a few fixed rules:

| Column                | Tensor                                                        |
| --------------------- | ------------------------------------------------------------- |
| integer, float        | the value as `float32`                                        |
| enum                  | the position of the value in the enum                         |
| string, categorical   | an error asking for an enum, or an explicit list of categories |
| null, in any column   | NaN                                                           |

`polars` alone does not do this (*probe*): `DataFrame.to_torch` raises on a frame that mixes numbers
and strings. The codes of a `pl.Categorical` series follow the order in which the values appear, so
two splits could get different codes. A `pl.Enum` fixes the categories, and a null becomes NaN with
a floating point dtype. Requiring the enum keeps the codes stable.

For the tensors, the earlier idea remains, now as an output of the conversion:
`TabularData.categories` maps a column index to its labels, and the indices are derived.

```python
data.categories  # {1: ("Female", "Male")}
data.categorical_features  # {1: 2}, as NATT(categorical_features=...) takes
data.numerical_features  # (0, 2), as MinMaxScaler(features=...) takes
```

- A missing category is NaN, which `NATT` treats as unknown. The other models treat a code as a
  number, so the order of the enum matters to them.
- One-hot encoding is done on the frame (`to_dummies`) before the conversion.
- Two tensors (`numerical`, and `categorical` in `int64`) were considered and set aside: the models
  take one `(batch_size, num_features)` tensor, and `int64` cannot hold NaN.

## 5. Splits

| Idea                                             | Pros                                      | Cons                                                              |
| ------------------------------------------------ | ----------------------------------------- | ----------------------------------------------------------------- |
| S1. No split (current)                           | Simple, nothing to document               | Everybody rewrites it; results are hard to compare                |
| S2. `split=` argument on the loader              | One line                                  | Mixes loading and protocol; which seed and ratios?                |
| S3. A separate helper on the returned data       | Explicit, works on user data too          | One more call                                                     |
| S4. Published folds per dataset                  | Reproduces papers exactly                 | Most papers only give a seed of scikit-learn, not the indices     |

Recommendation: S1 now, S3 when a second user of it appears. Note that `split_data` exists for
`AdditiveData`, and that the import contract keeps `xainam.data` and `xainam.datasets`
independent: a shared helper goes in `xainam.utils`, or the contract changes. The paper protocols
stay in `benchmarks/`: reproducing a paper needs its folds and seeds, which `benchmarks/` can
record next to the published value, as `california_housing.py` does. The order of the rows
matters too: the same seed gives other folds on a reordered copy (section 7).

## 6. Which datasets

The datasets are those of the papers to reproduce, starting with the NAM paper (Agarwal et al.) and
`review/implementation_plan.md`:

| Dataset             | Task               | Size (approx.) | Candidate source               | License                                                                                          | Points to check                                                  |
| ------------------- | ------------------ | -------------- | ------------------------------ | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| FICO HELOC (done)   | regression, binary | 10k x 23       | OpenML and GitHub copy         | None declared by the GitHub copy (GitHub API). The terms of FICO were not found                  | The regression target (section 6.2)                              |
| California Housing  | regression         | 20k x 8        | scikit-learn                   | None declared by StatLib (web search). Tags of mirrors (CC0, CC BY) are not from the authors     | Features derived by scikit-learn                                 |
| Credit Card Fraud   | binary, imbalanced | 285k x 30      | OpenML (section 7.1)           | ODbL 1.0, contents under DbCL 1.0 (Kaggle page of the ULB Machine Learning Group)                | 150 MB; `Time`                                                   |
| COMPAS              | binary, multitask  | 7k             | ProPublica repository          | None declared (no license file in `propublica/compas-analysis`)                                  | Filtering rules; sensitive attributes, a warning in docstrings   |
| MIMIC-II            | binary             |                | PhysioNet                      | Credentialed access under a data use agreement (from memory)                     | It cannot be downloaded for the user                             |

The plan orders them: California Housing and Credit Card Fraud, then COMPAS (FICO is done).
The datasets of later papers are added with their reproduction.

For MIMIC-II there are two options: leave it out (recommended for now), or a loader with no URL
that reads files the user placed in the data directory. The second needs `BaseDataset` to support a
manual download with a clear error message.

### 6.1 Indicating the license

| Idea                                             | Pros                                          | Cons                                       |
| ------------------------------------------------ | --------------------------------------------- | ------------------------------------------ |
| Docstring and user guide only                    | No code                                       | Not readable by a program                  |
| `license: ClassVar[str]` on `BaseDataset`        | Readable before any download; listed by name  | One more attribute that a child must set   |
| `license` field of `TabularData`                 | Travels with the data                         | A property of the source, not of tensors   |

Recommendation: the class attribute, plus a sentence in the docstring and the user guide with the
link to the terms. When no license is declared, say exactly that: it does not mean that the data is
free to use or to redistribute. Downloading does not make `xainam` a distributor, but the user
remains responsible for the terms.

Synthetic data stays in `xainam.data` (`make_additive_data`): it is generated, not fetched.

### 6.2 The FICO task

**Decided: the FICO benchmark is a regression.** The NAM paper ([arXiv 2004.13912](https://arxiv.org/abs/2004.13912),
Table 1 and section A.2.1) predicts the FICO score assigned to each application, with an RMSE of
3.490 for NAMs.

It is the same data as the classification, but not the same target: `RiskPerformance` is `Good` or
`Bad`, and the file has no column named after the score. The likely target is `ExternalRiskEstimate`:

- it is absent from the features that Table A.3 of the paper lists, while the other features of the
  file are there;
- it ranges from 33 to 94 with a standard deviation of 9.9 (without the negative special values), so
  an RMSE of 3.5 is plausible.

This is an inference, confirmed only when the published RMSE is reproduced. How the paper treats the
special values of the target also needs a check.

The raw loader needs no option for this: the benchmark chooses the columns.

```python
raw = fetch_dataset("fico_heloc")
excluded = {"ExternalRiskEstimate", "RiskPerformance"}  # the label would leak
data = to_tensors(
    raw.frame,
    targets=("ExternalRiskEstimate",),
    features=tuple(name for name in raw.frame.columns if name not in excluded),
)
```

## 7. Where the data comes from

| Idea                                               | Pros                                      | Cons                                                              |
| -------------------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------- |
| R1. Original host, pinned by SHA-256 (current)     | Exactly the published file                | Hosts move or change files; a parser per format                   |
| R2. Several URLs per file, tried in order          | Survives a dead host                      | Mirrors must be byte-identical                                    |
| R3. scikit-learn, OpenML or Hugging Face `datasets`| No URL or parser to maintain              | Optional dependencies; a copy may differ from the original        |

**Decided: R3 first, R1 and R2 when R3 does not have the data.** A mirror that we host is ruled out,
since `xainam` keeps no copy of the data.

### 7.1 What the libraries have

| Dataset            | Source                              | Findings (*probe*)                                                                       |
| ------------------ | ----------------------------------- | ---------------------------------------------------------------------------------------- |
| California Housing | R3: `fetch_california_housing`      | 20640 rows, 8 features and the target. These features are derived from the census ones   |
| Credit Card Fraud  | R3: OpenML 1597, with a problem     | 30 columns: `Time` is declared as row identifier and dropped. The NAM paper uses it (step 5) |
| FICO HELOC         | R3: OpenML 46932, and R1            | Same 10459 rows as the current file, in another order. Source: a Kaggle copy (section 7.3) |
| COMPAS             | R1: ProPublica                      | The OpenML versions found have 4966 to 16644 rows: they are processed subsets            |
| MIMIC-II           | none                                | Credentialed access                                                                      |

- A name is not enough: OpenML also has a `heloc` of 10000 rows (45023). A loader pins the
  `data_id`, and a test checks the shape and the column names.
- OpenML labels both entries "Public"; that is the uploader's statement, not a license of the
  author. The licenses of section 6 are about the original data.
- For Credit Card Fraud, use OpenML if the paper does not use `Time`, otherwise R1.
- The search of the Hugging Face Hub found a `mstz/heloc` copy and nothing for COMPAS. No dataset
  of the list needs `datasets`, so it is not a dependency until one does.
- scikit-learn reads OpenML (`fetch_openml`), so the `openml` package is not needed.

### 7.2 Optional dependencies

A `datasets` extra, imported lazily: `polars` and `scikit-learn`. OpenML is read with
`fetch_openml(as_frame=False, parser="liac-arff")`, whose NumPy arrays give a `polars` frame
without `pandas` and `pyarrow` (*probe*). A missing package raises an error that names the extra, as for `matplotlib`. An extra per
backend would be lighter, but harder to explain for two packages.

### 7.3 Two sources for FICO HELOC

**Decided: keep both sources for now, and compare them.** To make the comparison easy, the loader
returns the rows in a predefined order: sorted by all the columns, ascending, taken in the order of
the header of the published file. Rows that tie are identical, so the order of the values is the
same whatever the order of the source.

- Both sources are converted to the same column order and types before the sort.
- A `source` option of `FicoHelocDataset` selects `"openml"` (the default, following section 7) or
  `"github"`.
- A test of the real downloads checks that the two frames are equal. A first comparison of the
  sorted rows found them equal (*probe*).
- The order differs from the published file, so a split by row index of another work does not
  apply. The sort is only for datasets with several sources: the others keep the order of their
  source.

## 8. Download policy and cache

The download stays automatic on first use, with `download=False` to forbid it.

The libraries have their own cache and options (*probe*, signatures): `fetch_california_housing`
has `download_if_missing`, `fetch_openml` has no such switch. Both accept `data_home`.

| Idea                                             | Pros                                                      | Cons                                                |
| ------------------------------------------------ | --------------------------------------------------------- | --------------------------------------------------- |
| K1. Rely on each library cache, in `get_data_dir`| No code                                                   | `download=False` cannot be honored for OpenML       |
| K2. Save the raw frame as Parquet in `get_data_dir` | One behaviour for all sources; offline works; fast reload | A cache version to manage; some data stored twice   |

Recommendation: K2. `load` reads the Parquet file, and `download` calls the library or the host and
writes it. The enum types must survive the round trip, which a test checks. For R1 and R2 the raw
file keeps its SHA-256 check; for R3 the integrity checks are those of the library, and the tests of
the real downloads check the shape and columns.

For R1: `download_url_to_file` has no timeout argument and no retry. Archives are read in memory,
without extraction.

## 9. Testing

- Unit tests: a tiny file or frame, with the download or the library function patched.
- `to_tensors`: each rule of section 4.2, nulls, and the same codes on two subsets of a frame.
- `CLAUDE.md` asks for an integration test of every patched behaviour: download a local
  `file://` URL through the real `download_url_to_file`, without network.
- Real URLs: a scheduled workflow that fetches every dataset, so that a broken link or a changed
  file is seen by us first. Not on pull requests, which would become flaky.
- Never commit a copy of a dataset to the repository.

## 10. Proposed steps

Each step is one pull request.

1. The `datasets` extra, `to_tensors` and `TabularData.categories`. **Done (#171).**
2. The raw data class with its `license`, the Parquet cache, and FICO HELOC moved to it, with its
   two sources and sorted rows, and without `special_as_nan` (breaking).
   **Done (#172).**
3. `fetch_dataset` and `list_datasets`. **Done (#173).**
4. `fetch_california_housing` with scikit-learn, used by the benchmark. **Done (#174).**
5. `fetch_credit_card_fraud`, after checking the use of `Time`. **Done (#175).** The reference
   code of the NAM paper keeps `Time`, so the loader does not use OpenML, which hides it. It
   downloads the copy that TensorFlow hosts (the Kaggle page needs an account), whose other columns
   are equal to the ones of OpenML 1597.
6. `fetch_compas` from ProPublica. **Done (#176).**
7. A scheduled workflow that checks the real downloads. **Done (#177).**

## 11. Open questions

1. Is `ExternalRiskEstimate` the target of the FICO regression of the NAM paper (section 6.2)?
2. Which of the two FICO HELOC sources to keep, once the comparison runs on the real downloads?

# Brainstorming: the datasets of `xainam.datasets`

The goal is to decide what `xainam.datasets` contains and how a user loads a dataset: from the
disk, and by downloading it when it is not there, as `sklearn.datasets.fetch_california_housing`
does. This document lists ideas with their pros and cons. This change only adds this document.

Decided:

- **The goal is to reproduce papers.** A dataset is added because a paper to reproduce uses it.
- **`xainam` owns no copy of the data.** It downloads it from a third party, and states the license
  of each dataset.
- **Categorical features are integer codes**, and they must be easy to separate from the numerical
  ones (section 4.1 proposes how).

Statements about `main` come from reading the code (`ee1cb0b`). The licenses of section 6 say how
they were checked (2026-12-26). The other statements about external sources and libraries are from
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

### E. A + C + a small registry (recommended)

Keep the classes as the implementation and the `fetch_*` functions as the easy API. Add only the
listing and the access by name:

```python
list_datasets()                       # names
get_dataset("fico_heloc").fetch()     # a BaseDataset, for scripts that choose by name
```

- Pros: nothing to break; typed functions for interactive use; the name-based access returns a
  typed object, without a `**kwargs` funnel for the whole loading.
- Cons: two ways to load the same dataset; the registry must be kept complete (a test can check
  that every `BaseDataset` subclass of the package is registered).

## 3. What a loader returns

| Idea                                    | Pros                                               | Cons                                                                  |
| --------------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------- |
| `(features, targets)` tuple             | Shortest to use                                    | Loses the names, which interpretability needs                         |
| `TabularData` (current)                 | Typed, named, validated, `summary()`               | No method to move or split the data                                   |
| Dict or `Bunch` (sklearn)               | Flexible                                           | Untyped, keys differ between datasets                                 |
| `pandas` / `polars` frame               | Familiar, keeps the categories                     | New optional dependency; the user converts to tensors                 |
| `TabularData` with a feature schema     | Plots, penalties and scalers can use the types     | A schema concept to design and to keep useful for user data           |

Recommendation: keep `TabularData` and add fields with defaults when a dataset needs them. The
first candidates:

- the description of the categorical features (section 4.1);
- `to(device=..., dtype=...)` and `select(indices)`, which return a new `TabularData`;
- the target units or a description, for the reports.

A field for the task is less useful: `class_names` and `num_outputs` mostly say it.

## 4. Raw data or ready-to-train data

| Idea                                                  | Pros                                                       | Cons                                                                        |
| ----------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------- |
| P1. Raw values, only parsed                           | No hidden choice; shape functions in original units        | Categories and missing values are left to the user                          |
| P2. Ready to train (scaled, one-hot, imputed)         | One line to a model                                        | Leaks statistics of the test split; curves lose their units; many variants  |
| P3. Raw by default, a few explicit keyword options    | Honest default, common variants are easy                   | Each option is code and tests                                               |
| P4. Raw, plus a "recipe" object that builds the scaler and imputer | Reproducible preprocessing, fitted on train only | A new abstraction over `MinMaxScaler` and `MissingIndicatorImputer`         |

Recommendation: P3, as `special_as_nan` does. A rule to write down: a loader may apply
**row-independent** transformations (parse, encode a category as a code, map a sentinel to NaN),
never a transformation **fitted on the data** (scaling, imputation, target standardization).

### 4.1 Separating numerical and categorical features

Categorical features are integer codes `0`, `1`, ..., so each one stays one column and one term.
What exists on `main` already works with column indices:

- `NATT(categorical_features={1: 3, 3: 5})` takes the number of categories of each categorical
  column, treats a NaN or a code out of range as unknown, and exposes `numerical_features`;
- `MinMaxScaler(num_features, features=[0, 2])` scales only the given columns.

The other models treat a code as a number, so the order of the codes matters to them.

| Idea                                                       | Pros                                                                 | Cons                                                                           |
| ---------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| C1. `categories` on `TabularData`, indices derived         | One source of truth; labels for the plots; fits `NATT` and the scaler | One more field to validate                                                     |
| C2. `categorical_features: Mapping[int, int]` field        | Same form as the `NATT` argument                                     | No labels: the plots show codes                                                |
| C3. `feature_types: tuple[str, ...]`, one per feature      | Can also say binary or ordinal                                       | Strings to check; cardinality and labels still needed                          |
| C4. Two tensors, `numerical` and `categorical` (`int64`)   | Nothing to index; right dtype for embeddings                         | Models take one `(batch_size, num_features)` tensor; `int64` cannot hold NaN   |
| C5. Column order convention, numerical first               | Slicing is enough                                                    | Implicit; reorders the columns of the source                                   |

**C1, recommended.** The loader states only the labels, keyed by column index, and the rest is
derived:

```python
data = fetch_compas()  # does not exist yet, the values are illustrative
data.categories  # {0: ("Female", "Male"), 3: ("F", "M")}
data.categorical_features  # {0: 2, 3: 2}, the number of categories
data.numerical_features  # (1, 2, 4)

model = NATT(data.features.shape[1], categorical_features=data.categorical_features)
scaler = MinMaxScaler(data.features.shape[1], features=data.numerical_features)
```

To get the two groups as tensors:

```python
numerical = data.features[:, list(data.numerical_features)]
codes = data.features[:, list(data.categorical_features)]
```

A method such as `data.split_by_type()` could do it, but it adds little over the two lines.

- The features stay one floating point tensor, and a missing category is NaN.
- `categories` defaults to an empty mapping, so existing code does not change.
- `__post_init__` checks that the keys are column indices. Checking that every code is in range
  costs a pass over the data, and is better done in the tests of each loader.
- Binary columns coded `0`/`1` are categorical if the source gives them as labels, numerical
  otherwise. Each loader documents its choice, as a paper may make another one.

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
record next to the published value, as `california_housing.py` does.

## 6. Which datasets

The datasets are those of the papers to reproduce, starting with the NAM paper (Agarwal et al.) and
`review/implementation_plan.md`:

| Dataset             | Task               | Size (approx.) | Candidate source               | License                                                                                          | Points to check                                                  |
| ------------------- | ------------------ | -------------- | ------------------------------ | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| FICO HELOC (done)   | binary             | 10k x 23       | GitHub copy                    | None declared by the copy (GitHub API). The terms of FICO were not found                         | The knowledge notes call the FICO benchmark of NAM a regression  |
| California Housing  | regression         | 20k x 8        | StatLib, figshare (as sklearn) | None declared by StatLib (web search). Tags of mirrors (CC0, CC BY) are not from the authors     | A `.tar.gz`; derive the same 8 features as scikit-learn          |
| Credit Card Fraud   | binary, imbalanced | 285k x 30      | OpenML, TensorFlow mirror      | ODbL 1.0, contents under DbCL 1.0 (Kaggle page of the ULB Machine Learning Group)                | 150 MB; that the other hosts give the same data                  |
| COMPAS              | binary, multitask  | 7k             | ProPublica repository          | None declared (no license file in `propublica/compas-analysis`)                                  | Filtering rules; sensitive attributes, a warning in docstrings   |
| MIMIC-II            | binary             |                | PhysioNet                      | Credentialed access under a data use agreement (from memory)                                                 | It cannot be downloaded for the user                             |

The plan orders them: California Housing and Credit Card Fraud, then COMPAS (FICO is done).
California Housing also removes scikit-learn from the benchmark. The datasets of later papers are
added with their reproduction.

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

## 7. Where the files come from

| Idea                                              | Pros                                                  | Cons                                                                                  |
| ------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------- |
| R1. Original source, pinned by SHA-256 (current)  | No redistribution, so fewer license problems          | Hosts move or change files, and the hash then fails                                   |
| R2. Several URLs per file, tried in order         | Survives a dead host                                  | More code; mirrors must be byte-identical                                             |
| R3. Delegate to scikit-learn, OpenML or `datasets`| No URL to maintain, many datasets                     | Heavy optional dependency; their processing can change between versions               |

A mirror that we host is ruled out, since `xainam` keeps no copy of the data.

Recommendation: R1, plus R2 (`url: str` becomes `urls: tuple[str, ...]`, or an extra `mirrors`
field) with third-party hosts when a source first breaks. R3 is a possible separate feature, for
example `fetch_openml`, not the base of the named loaders: the request is an API like
scikit-learn's, not a dependency on it.

## 8. Download policy and cache

**When to download.**

- Automatically on first use (current, sklearn style): the easiest. A surprise on a metered or
  offline machine, mitigated by `download=False`.
- Only on request (`download=False` by default, torchvision style): explicit, but the first call of
  every new user fails.
- Ask on the terminal: breaks notebooks, CI and scripts.

Keep the automatic download. Two small additions to consider: a log message before a download (and
`progress=True` for large files), and an environment variable such as `XAINAM_OFFLINE=1` to forbid
the network without changing code. The variable is redundant with `download=False` unless the calls
are inside code the user does not own.

**What to cache.**

| Idea                                   | Pros                                              | Cons                                                             |
| -------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------- |
| Raw files only, parsed each time       | One source of truth; options apply at read time   | Slow parsing of large CSV files                                  |
| Raw files plus a `.pt` of the tensors  | Fast reload                                       | Invalidation when the parser or the options change; more disk    |

Start with raw files only, and measure the loading time of Credit Card Fraud before adding a cache.

**Integrity.** Options: hash at every `load` (current, safe), hash only after a download and trust
the disk after (fast, misses a corrupted or edited file), or a marker file with the size and
modification time (fast and mostly safe, more code). Keep the current one until a measurement says
otherwise.

**Archives.** California Housing comes in an archive. Hash the archive and read the
member in memory in `_read` (`tarfile`, `zipfile`): nothing is extracted to the disk, so no path
traversal to guard against. Extracting once is faster but needs its own integrity check.

**Robustness of the download.** `download_url_to_file` has no timeout argument and no retry, and it
identifies itself as `torch.hub`; some hosts may refuse that. It is enough until a source shows the
problem; `urllib` with a timeout is the replacement.

## 9. Testing

- Unit tests: a tiny file written in `tmp_path`, the download patched. This is what
  `tests/unit/datasets` does.
- `CLAUDE.md` asks for an integration test of every patched behaviour: download a local
  `file://` URL through the real `download_url_to_file`, without network.
- Real URLs: a scheduled workflow that fetches every dataset, so that a broken link or a changed
  file is seen by us first. Not on pull requests, which would become flaky.
- Never commit a copy of a dataset to the repository.

## 10. Proposed steps

Each step is one pull request.

1. A `license` attribute on `BaseDataset`, set for FICO HELOC.
2. `fetch_california_housing` (reads a `.tar.gz`), used by the benchmark instead of scikit-learn.
   Check that the values equal those of scikit-learn.
3. `list_datasets` and `get_dataset`, once there are two datasets.
4. A scheduled workflow that checks the real downloads.
5. `fetch_credit_card_fraud`; measure the loading time and decide on the cache.
6. `categories` in `TabularData`, with `fetch_compas`.

## 11. Open questions

1. Is C1 the right way to describe categorical features?
2. Is the FICO benchmark of the NAM paper the HELOC classification that is implemented, or a
   regression on another file?
3. Are `torch` tensors enough, or is a `pandas` output wanted as an optional extra?
4. Is loading by name (`get_dataset`) needed, or are the `fetch_*` functions enough?

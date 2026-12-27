# Datasets

`xainam.datasets` downloads real-world datasets. A `fetch_*` function downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values
in a [`polars`](https://pola.rs) DataFrame (`frame`), the names of the target columns
(`target_names`) and the license (`license`). It needs the `datasets` extra.

The files are stored in `~/.cache/xainam/datasets`. To use another directory, set the argument
`data_dir`, the environment variable `XAINAM_DATA_DIR`, or this variable in a `.env` file of the
current working directory (the parent directories are not searched):

```text
XAINAM_DATA_DIR=~/data/xainam
```

The argument has the priority over the environment variable, which has the priority over the
`.env` file. A file downloaded from a URL is
checked against its SHA-256 digest, and `download=False` prevents any download.

## Licenses and terms of use

:warning: The information that `xainam` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xainam`.

This applies to the sections below and to the `license` field of a `RawData`. A dataset with no
declared license is not free to use by default.

## Loading a dataset

`fetch_dataset` loads a dataset by its name, and `list_datasets` gives the names. The options of a
dataset are keyword arguments:

```pycon
>>> from xainam.datasets import fetch_dataset, list_datasets
>>> "fico_heloc" in list_datasets()
True
>>> raw = fetch_dataset("fico_heloc", source="github")  # doctest: +SKIP

```

Each dataset also has a typed function, such as `fetch_fico_heloc`, and a class, such as
`FicoHelocDataset`.

## California Housing

The block groups of the 1990 California census, used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). It has 20640 rows and 8 numerical features, and the
target `MedHouseVal` is the median house value in units of 100,000 dollars. It is downloaded with
[scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset),
which derives some features from the census values.

StatLib, the original host, declares no license, which does not mean that the data is free to use
or to redistribute.

```pycon
>>> from xainam.datasets import fetch_california_housing, to_tensors
>>> raw = fetch_california_housing()  # doctest: +SKIP
>>> data = to_tensors(raw.frame, targets=raw.target_names)  # doctest: +SKIP
>>> data.features.shape  # doctest: +SKIP
torch.Size([20640, 8])

```

## COMPAS

The defendants of Broward County (Florida) that ProPublica studied in
["Machine Bias"](https://github.com/propublica/compas-analysis), used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). The frame has the 7214 rows and the columns of
`compas-scores-two-years.csv`, and the target is `two_year_recid`. No row is filtered and no
feature is selected, and some columns, such as `is_recid`, give the target away.

:warning: The data has sensitive attributes (`sex`, `race`) and the names and dates of birth of
real people, and it is known to be biased. Do not use a model trained on it to make decisions about
people.

ProPublica declares no license, which does not mean that the data is free to use or to
redistribute.

```pycon
>>> from xainam.datasets import fetch_compas, to_tensors
>>> raw = fetch_compas()  # doctest: +SKIP
>>> data = to_tensors(
...     raw.frame, targets=raw.target_names, features=("age", "sex", "priors_count")
... )  # doctest: +SKIP
>>> data.categorical_features  # doctest: +SKIP
{1: 2}

```

## Credit Card Fraud

The card transactions of European cardholders collected by the
[Machine Learning Group of ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), used for
example by the [NAM paper](https://arxiv.org/pdf/2004.13912). It has 284807 transactions, of which
492 are frauds, and 30 features: `Time`, `V1` to `V28` and `Amount`. The target `Class` is 1 for a
fraud. The file, about 150 MB, is downloaded from the
[copy that TensorFlow hosts](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

The data is under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/),
and its contents under the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

```pycon
>>> from xainam.datasets import fetch_credit_card_fraud, to_tensors
>>> raw = fetch_credit_card_fraud()  # doctest: +SKIP
>>> data = to_tensors(raw.frame, targets=raw.target_names)  # doctest: +SKIP
>>> data.features.shape  # doctest: +SKIP
torch.Size([284807, 30])

```

## FICO HELOC

The credit score dataset of the
[FICO Explainable Machine Learning Challenge](https://community.fico.com/s/explainable-machine-learning-challenge),
used for example by [Chen and Zhang (2023)](https://arxiv.org/pdf/2301.07060). It has 10459
applications and 23 features. The target `RiskPerformance` is `Bad` or `Good`.

The data is downloaded from [OpenML](https://www.openml.org/d/46932), or with `source="github"`
from a [public copy of the challenge data](https://github.com/5teffen/FICO-xML-Challenge), not from
FICO. Both give the same frame: the rows are sorted by all the columns, so their order is not the
one of the published file.

No license is declared by the authors, which does not mean that the data is free to use or to
redistribute: check the terms of FICO.

```pycon
>>> from xainam.datasets import fetch_fico_heloc, to_tensors
>>> raw = fetch_fico_heloc()  # doctest: +SKIP
>>> data = to_tensors(raw.frame, targets=raw.target_names)  # doctest: +SKIP
>>> data.features.shape, data.class_names  # doctest: +SKIP
(torch.Size([10459, 23]), ('Good', 'Bad'))

```

The features use the special values -7, -8 and -9 to say why a value is not available. To treat
them as missing, which the [missing indicator method](data.md) and the models handle, replace them
by nulls before the conversion:

```pycon
>>> import polars.selectors as cs  # doctest: +SKIP
>>> frame = raw.frame.with_columns(cs.integer().replace([-9, -8, -7], None))  # doctest: +SKIP

```

## From a DataFrame to tensors

`to_tensors` converts the columns of a [`polars`](https://pola.rs) DataFrame to the tensors of a
`TabularData`. It needs the `datasets` extra.

```shell
uv pip install "xainam[datasets] @ git+https://github.com/durandtibo/xai-nam.git"
```

| Column              | Tensor                                                    |
| ------------------- | --------------------------------------------------------- |
| integer, float      | the value as `float32`                                    |
| enum                | the position of the value in the enum                     |
| boolean             | 0 for false, 1 for true                                   |
| string, categorical | an error, unless its categories are given by `categories` |
| null, in any column | NaN                                                       |

```pycon
>>> from xainam.datasets import to_tensors
>>> from xainam.utils.imports import is_polars_available
>>> if is_polars_available():
...     import polars as pl
...
...     frame = pl.DataFrame({"age": [20, 30], "sex": ["Male", "Female"], "label": [0, 1]})
...     data = to_tensors(frame, targets=("label",), categories={"sex": ("Female", "Male")})
...     print(data.categorical_features, data.numerical_features)
{1: 2} (0,)

```

`categorical_features` is the argument of `NATT`, and `numerical_features` the `features`
argument of `MinMaxScaler`. The other models treat a code as a number, so the order of the
categories matters to them. One-hot encode such a column on the frame (`to_dummies`) if it has no
order.

## Common interface

Each dataset is a `BaseDataset` with the methods `download`, `is_downloaded`, `load` (from the
disk only) and `fetch` (download if needed, then load), which return a `RawData`.

To add a dataset, derive from `BaseDataset`, set `name`, `license`, `target_names` and `files`,
and implement `_read`, which builds the frame from the downloaded files:

```pycon
>>> from xainam.datasets import BaseDataset, RemoteFile
>>> class MyDataset(BaseDataset):
...     name = "my_dataset"
...     license = "CC BY 4.0"
...     target_names = ("target",)
...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
...
...     def _read(self, paths):
...         import polars as pl
...
...         return pl.read_csv(paths["data.csv"])

```

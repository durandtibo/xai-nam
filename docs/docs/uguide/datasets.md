# Datasets

`xainam.datasets` downloads real-world datasets and loads them into tensors. A `fetch_*` function
downloads the files the first time, then reads them from the disk.

The files are stored in `~/.cache/xainam/datasets`. To use another directory, set the argument
`data_dir`, the environment variable `XAINAM_DATA_DIR`, or this variable in a `.env` file of the
current working directory (the parent directories are not searched):

```text
XAINAM_DATA_DIR=~/data/xainam
```

The argument has the priority over the environment variable, which has the priority over the
`.env` file. Each file is checked
against its SHA-256 digest, and `download=False` prevents any download.

## FICO HELOC

The credit score dataset of the
[FICO Explainable Machine Learning Challenge](https://community.fico.com/s/explainable-machine-learning-challenge),
used for example by [Chen and Zhang (2023)](https://arxiv.org/pdf/2301.07060). It has 10459
applications and 23 features. The target is 1 for a `Bad` risk performance and 0 for a `Good` one.

The file is downloaded from a
[public copy of the challenge data](https://github.com/5teffen/FICO-xML-Challenge), not from FICO.
This copy has no license: check the terms of FICO before you redistribute the data.

```pycon
>>> from xainam.datasets import fetch_fico_heloc
>>> data = fetch_fico_heloc()  # doctest: +SKIP
>>> data.features.shape, data.targets.shape  # doctest: +SKIP
(torch.Size([10459, 23]), torch.Size([10459, 1]))

```

The features use the special values -7, -8 and -9 to say why a value is not available. They are
kept by default. With `special_as_nan=True` they are replaced by NaN, which the
[missing indicator method](data.md) and the models handle.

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
disk only) and `fetch` (download if needed, then load). All of them return a `TabularData` with
`features`, `targets`, `feature_names`, `target_names`, `class_names` and `categories`.

To add a dataset, derive from `BaseDataset`, set `name` and `files`, and implement `_read`:

```pycon
>>> import torch
>>> from xainam.datasets import BaseDataset, RemoteFile, TabularData
>>> class MyDataset(BaseDataset):
...     name = "my_dataset"
...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
...
...     def _read(self, paths):
...         rows = [line.split(",") for line in paths["data.csv"].read_text().splitlines()]
...         values = torch.tensor([[float(value) for value in row] for row in rows])
...         return TabularData(
...             features=values[:, :-1],
...             targets=values[:, -1:],
...             feature_names=("first", "second"),
...             target_names=("target",),
...         )

```

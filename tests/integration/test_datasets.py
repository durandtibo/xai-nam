r"""Test the datasets without patching, from local ``file://`` URLs."""

from __future__ import annotations

import hashlib
import inspect
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from tests.conftest import pandas_available, polars_available, pyarrow_available
from xainam import datasets
from xainam.datasets import (
    BaseDataset,
    FicoHelocDataset,
    RemoteFile,
    list_datasets,
    to_tensors,
)
from xainam.datasets.fico import COLUMNS, FILENAME
from xainam.utils.imports import is_polars_available, is_pyarrow_available

if TYPE_CHECKING:
    from pathlib import Path

if is_polars_available():
    import polars as pl

if is_pyarrow_available():
    import pyarrow as pa

CONTENT = "\n".join(
    [
        ",".join(COLUMNS),
        ",".join(["Bad"] + ["55"] * 23),
        ",".join(["Good"] + ["-9"] * 23),
    ]
).encode()

NOTICE = (
    "The license and the other information given here may be inaccurate or out of date: "
    "check the original source, and that its terms allow your use case."
)
DATASET_CLASSES = [
    obj
    for obj in (getattr(datasets, name) for name in datasets.__all__)
    if inspect.isclass(obj) and issubclass(obj, BaseDataset) and obj is not BaseDataset
]


def get_docstring(obj: object) -> str:
    # The line breaks depend on the indentation of the docstring.
    return " ".join((obj.__doc__ or "").split())


def make_dataset(tmp_path: Path, sha256: str) -> FicoHelocDataset:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)

    class LocalDataset(FicoHelocDataset):
        files = (RemoteFile(FILENAME, url=source.as_uri(), sha256=sha256),)

    return LocalDataset(data_dir=tmp_path / "data", source="github")


##############################
#     Tests for datasets     #
##############################


@polars_available
def test_fetch_downloads_and_loads(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    raw = dataset.fetch()
    data = to_tensors(raw.frame, targets=raw.target_names)
    assert objects_are_equal(data.targets, torch.tensor([[0.0], [1.0]]))
    assert data.class_names == ("Good", "Bad")
    assert data.features.shape == (2, 23)
    assert dataset.fetch(download=False).frame.equals(raw.frame)


@polars_available
def test_fetch_incorrect_digest(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, "0" * 64)
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        dataset.fetch()
    assert list(dataset.path.iterdir()) == []


@polars_available
@pandas_available
@pyarrow_available
def test_pandas_categorical_column_can_become_an_enum() -> None:
    # The conversion that the frames of OpenML go through.
    pandas_frame = pa.table({"y": pa.array(["b", "a"]).dictionary_encode()}).to_pandas()
    frame = pl.from_pandas(pandas_frame).with_columns(pl.col("y").cast(pl.String))
    assert frame.cast({"y": pl.Enum(["a", "b"])})["y"].to_physical().to_list() == [1, 0]


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(cls)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_module_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(inspect.getmodule(cls))


@pytest.mark.parametrize("name", list_datasets())
def test_fetch_function_has_the_license_notice(name: str) -> None:
    assert NOTICE in get_docstring(getattr(datasets, f"fetch_{name}"))

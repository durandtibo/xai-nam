from __future__ import annotations

import inspect
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

import xainam.datasets
from xainam.datasets import BaseDataset, fetch_dataset, list_datasets
from xainam.datasets.registry import _FETCHERS

if TYPE_CHECKING:
    from pathlib import Path

DATASETS = tuple(
    cls
    for cls in (getattr(xainam.datasets, name) for name in xainam.datasets.__all__)
    if inspect.isclass(cls) and issubclass(cls, BaseDataset) and cls is not BaseDataset
)

###################################
#     Tests for list_datasets     #
###################################


def test_list_datasets_has_every_dataset() -> None:
    assert list_datasets() == tuple(sorted(cls.name for cls in DATASETS))


###################################
#     Tests for fetch_dataset     #
###################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_dataset_calls_the_function(tmp_path: Path, download: bool) -> None:
    fetch = Mock()
    with patch.dict(_FETCHERS, {"fico_heloc": fetch}):
        raw = fetch_dataset("fico_heloc", data_dir=tmp_path, download=download, source="github")
    assert raw is fetch.return_value
    fetch.assert_called_once_with(data_dir=tmp_path, download=download, source="github")


def test_fetch_dataset_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"name"):
        fetch_dataset("iris")


def test_fetch_dataset_unknown_option() -> None:
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'sauce'"):
        fetch_dataset("fico_heloc", sauce="github")


@pytest.mark.parametrize("cls", DATASETS)
def test_fetch_function_accepts_the_options_of_the_class(cls: type[BaseDataset]) -> None:
    options = set(inspect.signature(cls).parameters)
    function = inspect.signature(_FETCHERS[cls.name]).parameters
    assert set(function) == options | {"download"}

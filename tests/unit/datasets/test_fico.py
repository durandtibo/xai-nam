from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.datasets import FicoHelocDataset, fetch_fico_heloc

if TYPE_CHECKING:
    from pathlib import Path

CSV = "RiskPerformance,first,second\nBad,55,-8\nGood,-7,-9\nGood,0,-1\n"


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "heloc_dataset_v1.csv"
    path.write_text(CSV)
    return path


def read(path: Path, *, special_as_nan: bool = False) -> torch.Tensor:
    return FicoHelocDataset(special_as_nan=special_as_nan)._read({path.name: path}).features


######################################
#     Tests for FicoHelocDataset     #
######################################


def test_fico_heloc_dataset_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).path == tmp_path / "fico_heloc"


def test_fico_heloc_dataset_read_features(path: Path) -> None:
    assert objects_are_equal(read(path), torch.tensor([[55.0, -8.0], [-7.0, -9.0], [0.0, -1.0]]))


def test_fico_heloc_dataset_read_special_as_nan(path: Path) -> None:
    nan = float("nan")
    assert objects_are_equal(
        read(path, special_as_nan=True),
        torch.tensor([[55.0, nan], [nan, nan], [0.0, -1.0]]),
        equal_nan=True,
    )


def test_fico_heloc_dataset_read_targets(path: Path) -> None:
    data = FicoHelocDataset()._read({path.name: path})
    assert objects_are_equal(data.targets, torch.tensor([[1.0], [0.0], [0.0]]))


def test_fico_heloc_dataset_read_names(path: Path) -> None:
    data = FicoHelocDataset()._read({path.name: path})
    assert data.feature_names == ("first", "second")
    assert data.target_names == ("RiskPerformance",)
    assert data.class_names == ("Good", "Bad")


######################################
#     Tests for fetch_fico_heloc     #
######################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_fico_heloc_download(tmp_path: Path, download: bool) -> None:
    with patch.object(FicoHelocDataset, "fetch", autospec=True) as fetch:
        fetch_fico_heloc(data_dir=tmp_path, download=download, special_as_nan=True)
    assert fetch.call_args.args[0].path == tmp_path / "fico_heloc"
    assert fetch.call_args.args[0].special_as_nan
    assert fetch.call_args.kwargs == {"download": download}


def test_fetch_fico_heloc_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"missing or corrupted"):
        fetch_fico_heloc(data_dir=tmp_path, download=False)

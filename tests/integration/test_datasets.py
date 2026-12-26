r"""Test the download of the datasets without patching, from local
``file://`` URLs."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.datasets import FicoHelocDataset, RemoteFile

if TYPE_CHECKING:
    from pathlib import Path

CONTENT = b"RiskPerformance,first\nBad,55\nGood,-9\n"


def make_dataset(tmp_path: Path, sha256: str) -> FicoHelocDataset:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)

    class LocalDataset(FicoHelocDataset):
        files = (RemoteFile("heloc_dataset_v1.csv", url=source.as_uri(), sha256=sha256),)

    return LocalDataset(data_dir=tmp_path / "data")


##############################
#     Tests for datasets     #
##############################


def test_fetch_downloads_and_loads(tmp_path: Path) -> None:
    data = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest()).fetch()
    assert objects_are_equal(data.features, torch.tensor([[55.0], [-9.0]]))


def test_fetch_incorrect_digest(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, "0" * 64)
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        dataset.fetch()
    assert list(dataset.path.iterdir()) == []

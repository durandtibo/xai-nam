r"""Test the loading of a dataset by name, without patching, from the
disk."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.conftest import polars_available
from xainam.datasets import FicoHelocDataset, fetch_dataset
from xainam.utils.imports import is_polars_available

if TYPE_CHECKING:
    from pathlib import Path

if is_polars_available():
    import polars as pl

###################################
#     Tests for fetch_dataset     #
###################################


@polars_available
def test_fetch_dataset_from_the_disk(tmp_path: Path) -> None:
    dataset = FicoHelocDataset(data_dir=tmp_path, source="github")
    dataset.path.mkdir()
    frame = pl.DataFrame({"RiskPerformance": ["Good"]})
    frame.write_parquet(dataset.cache_path)
    raw = fetch_dataset("fico_heloc", data_dir=tmp_path, download=False, source="github")
    assert raw.frame.equals(frame)

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from tests.conftest import polars_available
from xainam.datasets import FicoHelocDataset, fetch_fico_heloc
from xainam.datasets.fico import COLUMNS, FILENAME
from xainam.utils.imports import is_polars_available

if TYPE_CHECKING:
    from pathlib import Path

if is_polars_available():
    import polars as pl


def make_rows() -> list[dict[str, object]]:
    # The three rows are in the reverse of the sorted order.
    return [
        dict.fromkeys(COLUMNS, value) | {"RiskPerformance": label}
        for label, value in [("Bad", 2), ("Good", 5), ("Good", -9)]
    ]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / FILENAME
    rows = [",".join(str(row[name]) for name in COLUMNS) for row in make_rows()]
    lines = [",".join(COLUMNS), *rows]
    path.write_text("\n".join(lines))
    return path


######################################
#     Tests for FicoHelocDataset     #
######################################


def test_fico_heloc_dataset_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).path == tmp_path / "fico_heloc"


def test_fico_heloc_dataset_incorrect_source() -> None:
    with pytest.raises(ValueError, match=r"source"):
        FicoHelocDataset(source="kaggle")


@pytest.mark.parametrize("source", ["openml", "github"])
def test_fico_heloc_dataset_cache_filename(source: str) -> None:
    assert FicoHelocDataset(source=source)._cache_filename() == f"data-{source}-v1.parquet"


def test_fico_heloc_dataset_remote_files_openml() -> None:
    assert FicoHelocDataset()._remote_files() == ()


def test_fico_heloc_dataset_remote_files_github() -> None:
    files = FicoHelocDataset(source="github")._remote_files()
    assert [file.filename for file in files] == [FILENAME]


@polars_available
def test_fico_heloc_dataset_read_github(path: Path) -> None:
    frame = FicoHelocDataset(source="github")._read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame["RiskPerformance"].to_list() == ["Good", "Good", "Bad"]
    assert frame["ExternalRiskEstimate"].to_list() == [-9, 5, 2]
    assert frame.schema["RiskPerformance"] == pl.Enum(["Good", "Bad"])
    assert frame.schema["ExternalRiskEstimate"] == pl.Int64


@polars_available
def test_fico_heloc_dataset_read_openml_equals_github(path: Path, tmp_path: Path) -> None:
    # OpenML gives a categorical target, and here another order of rows and columns.
    source = pl.DataFrame(make_rows()[::-1]).select(COLUMNS[::-1])
    source = source.with_columns(pl.col("RiskPerformance").cast(pl.Categorical))
    with patch("xainam.datasets.fico.load_openml_frame", return_value=source) as load:
        frame = FicoHelocDataset(data_dir=tmp_path)._read({})
    load.assert_called_once_with(46932, data_dir=tmp_path / "fico_heloc")
    assert frame.equals(FicoHelocDataset(source="github")._read({FILENAME: path}))


######################################
#     Tests for fetch_fico_heloc     #
######################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_fico_heloc_arguments(tmp_path: Path, download: bool) -> None:
    with patch.object(FicoHelocDataset, "fetch", autospec=True) as fetch:
        fetch_fico_heloc(data_dir=tmp_path, download=download, source="github")
    assert fetch.call_args.args[0].path == tmp_path / "fico_heloc"
    assert fetch.call_args.args[0].source == "github"
    assert fetch.call_args.kwargs == {"download": download}


@polars_available
def test_fetch_fico_heloc_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        fetch_fico_heloc(data_dir=tmp_path, download=False)

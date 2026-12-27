from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from tests.conftest import polars_available
from xainam.datasets import CompasDataset, fetch_compas
from xainam.datasets.compas import CATEGORIES, FILENAME
from xainam.utils.imports import is_polars_available

if TYPE_CHECKING:
    from pathlib import Path

if is_polars_available():
    import polars as pl

HEADER = (
    "sex,race,age_cat,c_charge_degree,score_text,v_score_text,"
    "priors_count,violent_recid,priors_count,two_year_recid"
)
CONTENT = (
    f"{HEADER}\nMale,Other,25 - 45,F,Low,High,2,,2,1\nFemale,Asian,Less than 25,M,High,Low,0,,0,0\n"
)

###################################
#     Tests for CompasDataset     #
###################################


def test_compas_dataset_path(tmp_path: Path) -> None:
    assert CompasDataset(data_dir=tmp_path).path == tmp_path / "compas"


@polars_available
def test_compas_dataset_read_values(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.rows() == [
        ("Male", "Other", "25 - 45", "F", "Low", "High", 2, None, 2, 1),
        ("Female", "Asian", "Less than 25", "M", "High", "Low", 0, None, 0, 0),
    ]
    assert frame.columns[8] == "priors_count_duplicated_0"


@polars_available
@pytest.mark.parametrize("name", list(CATEGORIES))
def test_compas_dataset_read_enum(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.schema[name] == pl.Enum(CATEGORIES[name])


@polars_available
def test_compas_dataset_read_unknown_category(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT.replace("Other", "Martian"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        CompasDataset()._read({FILENAME: path})


##################################
#     Tests for fetch_compas     #
##################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_compas_arguments(tmp_path: Path, download: bool) -> None:
    with patch.object(CompasDataset, "fetch", autospec=True) as fetch:
        fetch_compas(data_dir=tmp_path, download=download)
    assert fetch.call_args.args[0].path == tmp_path / "compas"
    assert fetch.call_args.kwargs == {"download": download}


@polars_available
def test_fetch_compas_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        fetch_compas(data_dir=tmp_path, download=False)

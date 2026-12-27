from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from coola.utils.imports import MissingPackageError, clear_availability_caches

from tests.conftest import (
    pandas_available,
    polars_available,
    pyarrow_available,
    sklearn_available,
)
from xainam.datasets.openml import load_openml_frame
from xainam.utils.imports import (
    is_polars_available,
    is_pyarrow_available,
    is_sklearn_available,
)

if is_sklearn_available():
    import sklearn.datasets

if is_polars_available():
    import polars as pl

if is_pyarrow_available():
    import pyarrow as pa

#######################################
#     Tests for load_openml_frame     #
#######################################


@sklearn_available
@pandas_available
@polars_available
@pyarrow_available
def test_load_openml_frame(tmp_path: Path) -> None:
    bunch = SimpleNamespace(frame=pa.table({"x": [1.0], "y": ["a"]}).to_pandas())
    with patch.object(sklearn.datasets, "fetch_openml", return_value=bunch):
        frame = load_openml_frame(12, data_dir=tmp_path)
    assert frame.equals(pl.DataFrame({"x": [1.0], "y": ["a"]}))


@sklearn_available
@pandas_available
@polars_available
@pyarrow_available
def test_load_openml_frame_temporary_cache(tmp_path: Path) -> None:
    homes: list[Path] = []

    def fetch(**kwargs: Any) -> SimpleNamespace:
        homes.append(Path(kwargs["data_home"]))
        return SimpleNamespace(frame=pa.table({"x": [1]}).to_pandas())

    with patch.object(sklearn.datasets, "fetch_openml", side_effect=fetch):
        load_openml_frame(12, data_dir=tmp_path)
    assert homes[0].parent == tmp_path
    assert not homes[0].exists()


@pytest.mark.parametrize("package", ["sklearn", "polars", "pyarrow"])
def test_load_openml_frame_missing_package(tmp_path: Path, package: str) -> None:
    clear_availability_caches()
    with (
        patch("xainam.utils.imports.is_sklearn_available", return_value=True),
        patch("xainam.utils.imports.is_polars_available", return_value=True),
        patch("xainam.utils.imports.is_pyarrow_available", return_value=True),
        patch("xainam.datasets.openml.check_pandas"),
        patch(f"xainam.utils.imports.is_{package}_available", return_value=False),
        pytest.raises(MissingPackageError, match=rf"'{package}' package is required"),
    ):
        load_openml_frame(12, data_dir=tmp_path)

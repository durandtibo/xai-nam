from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from coola.utils.imports import (
    MissingPackageError,
    clear_availability_caches,
    is_numpy_available,
    is_polars_available,
)

from tests.conftest import numpy_available, polars_available, sklearn_available
from xainam.datasets.openml import _to_series, load_openml_frame
from xainam.utils.imports import is_sklearn_available

if is_numpy_available():
    import numpy as np

if is_sklearn_available():
    import sklearn.datasets

if is_polars_available():
    import polars as pl


def make_bunch(
    target: Any = None,
    target_names: list[str] | None = None,
    categories: dict[str, list[str]] | None = None,
) -> SimpleNamespace:
    r"""Make a result of ``fetch_openml`` with ``as_frame=False``."""
    return SimpleNamespace(
        data=np.array([[1.0, 0.0], [np.nan, 1.0]]),
        target=target,
        feature_names=["x", "c"],
        target_names=target_names or [],
        categories=categories or {},
    )


#######################################
#     Tests for load_openml_frame     #
#######################################


@numpy_available
@sklearn_available
@polars_available
def test_load_openml_frame(tmp_path: Path) -> None:
    bunch = make_bunch(
        target=np.array(["a", "b"], dtype=object),
        target_names=["y"],
        categories={"c": ["u", "v"]},
    )
    with patch.object(sklearn.datasets, "fetch_openml", return_value=bunch):
        frame = load_openml_frame(12, data_dir=tmp_path)
    assert frame.equals(pl.DataFrame({"x": [1.0, None], "c": ["u", "v"], "y": ["a", "b"]}))


@numpy_available
@sklearn_available
@polars_available
def test_load_openml_frame_several_targets(tmp_path: Path) -> None:
    bunch = make_bunch(target=np.array([[2.0, 3.0], [4.0, 5.0]]), target_names=["y", "z"])
    with patch.object(sklearn.datasets, "fetch_openml", return_value=bunch):
        frame = load_openml_frame(12, data_dir=tmp_path)
    assert frame.equals(
        pl.DataFrame({"x": [1.0, None], "c": [0.0, 1.0], "y": [2.0, 4.0], "z": [3.0, 5.0]})
    )


@numpy_available
@sklearn_available
@polars_available
def test_load_openml_frame_no_target(tmp_path: Path) -> None:
    with patch.object(sklearn.datasets, "fetch_openml", return_value=make_bunch()):
        frame = load_openml_frame(12, data_dir=tmp_path)
    assert frame.equals(pl.DataFrame({"x": [1.0, None], "c": [0.0, 1.0]}))


@numpy_available
@sklearn_available
@polars_available
def test_load_openml_frame_parser_without_pandas(tmp_path: Path) -> None:
    with patch.object(sklearn.datasets, "fetch_openml", return_value=make_bunch()) as fetch:
        load_openml_frame(12, data_dir=tmp_path)
    assert fetch.call_args.kwargs["as_frame"] is False
    assert fetch.call_args.kwargs["parser"] == "liac-arff"


@numpy_available
@sklearn_available
@polars_available
def test_load_openml_frame_temporary_cache(tmp_path: Path) -> None:
    homes: list[Path] = []

    def fetch(**kwargs: Any) -> SimpleNamespace:
        homes.append(Path(kwargs["data_home"]))
        return make_bunch()

    with patch.object(sklearn.datasets, "fetch_openml", side_effect=fetch):
        load_openml_frame(12, data_dir=tmp_path)
    assert homes[0].parent == tmp_path
    assert not homes[0].exists()


@pytest.mark.parametrize(
    ("package", "target"),
    [
        ("sklearn", "xainam.utils.imports.is_sklearn_available"),
        ("polars", "coola.utils.imports.optional.is_polars_available"),
    ],
)
def test_load_openml_frame_missing_package(tmp_path: Path, package: str, target: str) -> None:
    clear_availability_caches()
    with (
        patch("xainam.utils.imports.is_sklearn_available", return_value=True),
        patch("coola.utils.imports.optional.is_polars_available", return_value=True),
        patch(target, return_value=False),
        pytest.raises(MissingPackageError, match=rf"'{package}' package is required"),
    ):
        load_openml_frame(12, data_dir=tmp_path)


################################
#     Tests for _to_series     #
################################


@numpy_available
@polars_available
def test_to_series_numbers() -> None:
    series = _to_series("x", np.array([1.0, np.nan]), categories=None)
    assert series.equals(pl.Series("x", [1.0, None]), check_names=True)


@numpy_available
@polars_available
def test_to_series_strings() -> None:
    series = _to_series("x", np.array(["a", None], dtype=object), categories=None)
    assert series.equals(pl.Series("x", ["a", None]), check_names=True)


@numpy_available
@polars_available
def test_to_series_categories() -> None:
    series = _to_series("x", np.array([1.0, np.nan, 0.0]), categories=["a", "b"])
    assert series.equals(pl.Series("x", ["b", None, "a"]), check_names=True)


@numpy_available
@polars_available
def test_to_series_empty_categorical() -> None:
    series = _to_series("x", np.array([]), categories=["a"])
    assert series.equals(pl.Series("x", [], dtype=pl.String), check_names=True)

from __future__ import annotations

from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import MissingPackageError, is_polars_available

from tests.conftest import polars_available
from xainam.data import TabularData, to_tensors
from xainam.data.tensors import _encode_column, _has_nan, _null_mask

if is_polars_available():
    import polars as pl

NAN = float("nan")


def make_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"age": [20, 30, None], "sex": ["Male", "Female", None], "label": [0, 1, 1]},
        schema_overrides={"sex": pl.Enum(["Female", "Male"])},
    )


def make_data(**kwargs: Any) -> TabularData:
    arguments: dict[str, Any] = {
        "features": torch.zeros(3, 2),
        "target": torch.zeros(3, 1),
        "feature_names": ("a", "b"),
        "target_names": ("y",),
    }
    return TabularData(**(arguments | kwargs))


################################
#     Tests for to_tensors     #
################################


@polars_available
def test_to_tensors_features() -> None:
    data = to_tensors(make_frame(), target=("label",))
    assert objects_are_equal(
        data.features, torch.tensor([[20.0, 1.0], [30.0, 0.0], [NAN, NAN]]), equal_nan=True
    )


@polars_available
def test_to_tensors_missing() -> None:
    data = to_tensors(make_frame(), target=("label",))
    assert objects_are_equal(
        data.missing, torch.tensor([[False, False], [False, False], [True, True]])
    )


@polars_available
def test_to_tensors_complete_features_have_no_mask() -> None:
    assert to_tensors(make_frame()[:2], target=("label",)).missing is None


@polars_available
def test_to_tensors_nan_feature() -> None:
    frame = pl.DataFrame({"x": [1.0, NAN], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"column 'x' has NaN values"):
        to_tensors(frame, target=("y",))


@polars_available
def test_to_tensors_nan_converted_to_null() -> None:
    frame = pl.DataFrame({"x": [1.0, NAN], "y": [0, 1]}).fill_nan(None)
    data = to_tensors(frame, target=("y",))
    assert objects_are_equal(data.missing, torch.tensor([[False], [True]]))


@polars_available
@pytest.mark.parametrize("value", [None, NAN, float("inf"), -float("inf")])
def test_to_tensors_bad_target(value: float | None) -> None:
    frame = pl.DataFrame({"x": [1.0, 2.0], "y": [0.0, value]})
    with pytest.raises(ValueError, match=r"target column 'y' has a null, NaN or infinite value"):
        to_tensors(frame, target=("y",))


@polars_available
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_to_tensors_dtype(dtype: torch.dtype) -> None:
    data = to_tensors(make_frame()[:2], target=("label",), dtype=dtype)
    assert data.features.dtype == dtype
    assert data.target.dtype == dtype


@polars_available
def test_to_tensors_float64_keeps_large_values() -> None:
    frame = pl.DataFrame({"x": [2**24 + 1], "y": [1_700_000_000.5]})
    data = to_tensors(frame, target=("y",), dtype=torch.float64)
    assert data.features.item() == 16_777_217.0
    assert data.target.item() == 1_700_000_000.5


@polars_available
def test_to_tensors_dtype_not_floating_point() -> None:
    with pytest.raises(ValueError, match=r"dtype torch.int64 is floating point"):
        to_tensors(make_frame()[:2], target=("label",), dtype=torch.int64)


@polars_available
def test_to_tensors_nan_in_unused_column() -> None:
    frame = pl.DataFrame({"x": [1.0], "z": [NAN], "y": [0]})
    assert to_tensors(frame, target=("y",), features=("x",)).missing is None


@polars_available
def test_to_tensors_targets() -> None:
    data = to_tensors(make_frame(), target=("label",))
    assert objects_are_equal(data.target, torch.tensor([[0.0], [1.0], [1.0]]))


@polars_available
def test_to_tensors_metadata() -> None:
    data = to_tensors(make_frame(), target=("label",))
    assert data.feature_names == ("age", "sex")
    assert data.target_names == ("label",)
    assert data.class_names == ()
    assert data.categories == {1: ("Female", "Male")}


@polars_available
def test_to_tensors_selected_features_in_order() -> None:
    data = to_tensors(make_frame(), target=["label"], features=["sex", "age"])
    assert data.feature_names == ("sex", "age")
    assert data.categories == {0: ("Female", "Male")}


@polars_available
def test_to_tensors_class_names() -> None:
    data = to_tensors(make_frame()[:2], target=("sex",), features=("age",))
    assert data.class_names == ("Female", "Male")


@polars_available
def test_to_tensors_class_names_same_categories() -> None:
    frame = pl.DataFrame({"x": [1.0], "a": [True], "b": [False]})
    data = to_tensors(frame, target=("a", "b"))
    assert data.class_names == ("False", "True")


@polars_available
def test_to_tensors_class_names_different_categories() -> None:
    frame = pl.DataFrame({"x": [1.0], "a": [True], "b": [1]})
    assert to_tensors(frame, target=("a", "b")).class_names == ()


@polars_available
def test_to_tensors_categories() -> None:
    frame = pl.DataFrame({"x": ["b", "a"], "y": [1, 0]})
    data = to_tensors(frame, target=("y",), categories={"x": ("a", "b")})
    assert objects_are_equal(data.features, torch.tensor([[1.0], [0.0]]))


@polars_available
def test_to_tensors_same_codes_on_subsets() -> None:
    frame = make_frame()
    first = to_tensors(frame[:1], target=("label",), features=("sex",))
    second = to_tensors(frame[1:2], target=("label",), features=("sex",))
    assert objects_are_equal(first.features, torch.tensor([[1.0]]))
    assert objects_are_equal(second.features, torch.tensor([[0.0]]))


@polars_available
def test_to_tensors_empty_frame() -> None:
    data = to_tensors(make_frame().clear(), target=("label",))
    assert data.features.shape == (0, 2)
    assert data.target.shape == (0, 1)


@polars_available
def test_to_tensors_does_not_change_the_frame() -> None:
    frame = make_frame()
    to_tensors(frame, target=("label",))
    assert frame.equals(make_frame())


@polars_available
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"target": ()}, r"target"),
        ({"target": ("missing",)}, r"target"),
        ({"target": ("label",), "features": ()}, r"features"),
        ({"target": ("label",), "features": ("missing",)}, r"feature"),
        ({"target": ("label",), "features": ("label",)}, r"feature"),
        ({"target": ("label",), "categories": {"missing": ("a",)}}, r"column of categories"),
        ({"target": ("label",), "categories": {"age": ("a",)}}, r"column 'age' has categories"),
    ],
)
def test_to_tensors_incorrect_argument(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        to_tensors(make_frame(), **kwargs)


def test_to_tensors_without_polars() -> None:
    with (
        patch("coola.utils.imports.optional.is_polars_available", return_value=False),
        pytest.raises(MissingPackageError, match=r"'polars' package is required"),
    ):
        to_tensors(Mock(), target=("label",))


####################################
#     Tests for _encode_column     #
####################################


@polars_available
@pytest.mark.parametrize("dtype", ["Int8", "Int64", "UInt32", "Float32", "Float64"])
def test_encode_column_numerical(dtype: str) -> None:
    values, labels = _encode_column(pl.Series("x", [1, None], dtype=getattr(pl, dtype)))
    assert objects_are_equal(values, torch.tensor([1.0, NAN]), equal_nan=True)
    assert labels is None


@polars_available
def test_encode_column_null() -> None:
    values, labels = _encode_column(pl.Series("x", [None, None]))
    assert objects_are_equal(values, torch.tensor([NAN, NAN]), equal_nan=True)
    assert labels is None


@polars_available
def test_encode_column_boolean() -> None:
    values, labels = _encode_column(pl.Series("x", [True, False, None]))
    assert objects_are_equal(values, torch.tensor([1.0, 0.0, NAN]), equal_nan=True)
    assert labels == ("False", "True")


@polars_available
def test_encode_column_enum() -> None:
    series = pl.Series("x", ["b", "b"], dtype=pl.Enum(["a", "b", "c"]))
    values, labels = _encode_column(series)
    assert objects_are_equal(values, torch.tensor([1.0, 1.0]))
    assert labels == ("a", "b", "c")


@polars_available
@pytest.mark.parametrize("dtype", ["String", "Categorical"])
def test_encode_column_textual_with_categories(dtype: str) -> None:
    series = pl.Series("x", ["b", "a", None], dtype=getattr(pl, dtype))
    values, labels = _encode_column(series, ["a", "b"])
    assert objects_are_equal(values, torch.tensor([1.0, 0.0, NAN]), equal_nan=True)
    assert labels == ("a", "b")


@polars_available
def test_encode_column_categories_replace_enum() -> None:
    series = pl.Series("x", ["a"], dtype=pl.Enum(["a", "b"]))
    values, labels = _encode_column(series, ["b", "a"])
    assert objects_are_equal(values, torch.tensor([1.0]))
    assert labels == ("b", "a")


@polars_available
def test_encode_column_value_not_in_categories() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        _encode_column(pl.Series("x", ["a", "z"]), ["a"])


@polars_available
@pytest.mark.parametrize("dtype", ["String", "Categorical", "Date"])
def test_encode_column_unsupported_type(dtype: str) -> None:
    series = pl.Series("x", [None], dtype=getattr(pl, dtype))
    with pytest.raises(ValueError, match=r"column 'x' of type"):
        _encode_column(series)


@polars_available
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_encode_column_dtype(dtype: torch.dtype) -> None:
    values, _ = _encode_column(pl.Series("x", [1, 2]), dtype=dtype)
    assert objects_are_equal(values, torch.tensor([1.0, 2.0], dtype=dtype))


##############################
#     Tests for _has_nan     #
##############################


@polars_available
@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
def test_has_nan_float_with_nan(dtype: str) -> None:
    assert _has_nan(pl.Series("x", [1.0, NAN], dtype=getattr(pl, dtype)))


@polars_available
@pytest.mark.parametrize("values", [[1.0, None], [None], [], [1, 2], ["a"]])
def test_has_nan_without_nan(values: list) -> None:
    assert not _has_nan(pl.Series("x", values))


################################
#     Tests for _null_mask     #
################################


@polars_available
def test_null_mask() -> None:
    assert objects_are_equal(
        _null_mask(pl.Series("x", [1.0, None, NAN])), torch.tensor([False, True, False])
    )


@polars_available
def test_null_mask_empty() -> None:
    assert objects_are_equal(
        _null_mask(pl.Series("x", [], dtype=pl.Float32)), torch.zeros(0, dtype=torch.bool)
    )

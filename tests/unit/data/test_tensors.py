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
        "targets": torch.zeros(3, 1),
        "feature_names": ("a", "b"),
        "target_names": ("y",),
    }
    return TabularData(**(arguments | kwargs))


################################
#     Tests for to_tensors     #
################################


@polars_available
def test_to_tensors_features() -> None:
    data = to_tensors(make_frame(), targets=("label",))
    assert objects_are_equal(
        data.features, torch.tensor([[20.0, 1.0], [30.0, 0.0], [NAN, NAN]]), equal_nan=True
    )


@polars_available
def test_to_tensors_missing() -> None:
    data = to_tensors(make_frame(), targets=("label",))
    assert objects_are_equal(
        data.missing, torch.tensor([[False, False], [False, False], [True, True]])
    )


@polars_available
def test_to_tensors_complete_features_have_no_mask() -> None:
    assert to_tensors(make_frame()[:2], targets=("label",)).missing is None


@polars_available
def test_to_tensors_null_target_has_no_mask() -> None:
    frame = pl.DataFrame({"x": [1.0], "y": [None]})
    assert to_tensors(frame, targets=("y",)).missing is None


@polars_available
def test_to_tensors_nan_feature() -> None:
    frame = pl.DataFrame({"x": [1.0, NAN], "y": [0, 1]})
    with pytest.raises(ValueError, match=r"column 'x' has NaN values"):
        to_tensors(frame, targets=("y",))


@polars_available
def test_to_tensors_nan_converted_to_null() -> None:
    frame = pl.DataFrame({"x": [1.0, NAN], "y": [0, 1]}).fill_nan(None)
    data = to_tensors(frame, targets=("y",))
    assert objects_are_equal(data.missing, torch.tensor([[False], [True]]))


@polars_available
def test_to_tensors_nan_target() -> None:
    frame = pl.DataFrame({"x": [1.0], "y": [NAN]})
    data = to_tensors(frame, targets=("y",))
    assert objects_are_equal(data.targets, torch.tensor([[NAN]]), equal_nan=True)


@polars_available
def test_to_tensors_nan_in_unused_column() -> None:
    frame = pl.DataFrame({"x": [1.0], "z": [NAN], "y": [0]})
    assert to_tensors(frame, targets=("y",), features=("x",)).missing is None


@polars_available
def test_to_tensors_targets() -> None:
    data = to_tensors(make_frame(), targets=("label",))
    assert objects_are_equal(data.targets, torch.tensor([[0.0], [1.0], [1.0]]))


@polars_available
def test_to_tensors_metadata() -> None:
    data = to_tensors(make_frame(), targets=("label",))
    assert data.feature_names == ("age", "sex")
    assert data.target_names == ("label",)
    assert data.class_names == ()
    assert data.categories == {1: ("Female", "Male")}


@polars_available
def test_to_tensors_selected_features_in_order() -> None:
    data = to_tensors(make_frame(), targets=["label"], features=["sex", "age"])
    assert data.feature_names == ("sex", "age")
    assert data.categories == {0: ("Female", "Male")}


@polars_available
def test_to_tensors_class_names() -> None:
    data = to_tensors(make_frame(), targets=("sex",), features=("age",))
    assert data.class_names == ("Female", "Male")


@polars_available
def test_to_tensors_class_names_same_categories() -> None:
    frame = pl.DataFrame({"x": [1.0], "a": [True], "b": [False]})
    data = to_tensors(frame, targets=("a", "b"))
    assert data.class_names == ("False", "True")


@polars_available
def test_to_tensors_class_names_different_categories() -> None:
    frame = pl.DataFrame({"x": [1.0], "a": [True], "b": [1]})
    assert to_tensors(frame, targets=("a", "b")).class_names == ()


@polars_available
def test_to_tensors_categories() -> None:
    frame = pl.DataFrame({"x": ["b", "a"], "y": [1, 0]})
    data = to_tensors(frame, targets=("y",), categories={"x": ("a", "b")})
    assert objects_are_equal(data.features, torch.tensor([[1.0], [0.0]]))


@polars_available
def test_to_tensors_same_codes_on_subsets() -> None:
    frame = make_frame()
    first = to_tensors(frame[:1], targets=("label",), features=("sex",))
    second = to_tensors(frame[1:2], targets=("label",), features=("sex",))
    assert objects_are_equal(first.features, torch.tensor([[1.0]]))
    assert objects_are_equal(second.features, torch.tensor([[0.0]]))


@polars_available
def test_to_tensors_empty_frame() -> None:
    data = to_tensors(make_frame().clear(), targets=("label",))
    assert data.features.shape == (0, 2)
    assert data.targets.shape == (0, 1)


@polars_available
def test_to_tensors_does_not_change_the_frame() -> None:
    frame = make_frame()
    to_tensors(frame, targets=("label",))
    assert frame.equals(make_frame())


@polars_available
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"targets": ()}, r"targets"),
        ({"targets": ("missing",)}, r"target"),
        ({"targets": ("label",), "features": ()}, r"features"),
        ({"targets": ("label",), "features": ("missing",)}, r"feature"),
        ({"targets": ("label",), "features": ("label",)}, r"feature"),
        ({"targets": ("label",), "categories": {"missing": ("a",)}}, r"column of categories"),
        ({"targets": ("label",), "categories": {"age": ("a",)}}, r"column 'age' has categories"),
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
        to_tensors(Mock(), targets=("label",))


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


#################################
#     Tests for TabularData     #
#################################


def test_tabular_data_class_names_default() -> None:
    assert make_data().class_names == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"features": torch.zeros(3)}, r"features.ndim"),
        ({"targets": torch.zeros(3)}, r"targets.ndim"),
        ({"targets": torch.zeros(2, 1)}, r"number of targets"),
        ({"feature_names": ("a",)}, r"number of feature names"),
        ({"target_names": ()}, r"number of target names"),
        ({"categories": {2: ("a",)}}, r"column of categories"),
        ({"categories": {-1: ("a",)}}, r"column of categories"),
        ({"features": torch.full((3, 2), NAN)}, r"no mask"),
        ({"missing": torch.ones(3, 2, dtype=torch.bool)}, r"must be NaN"),
        ({"missing": torch.zeros(3, 1, dtype=torch.bool)}, r"missing.shape"),
        ({"missing": torch.zeros(3, 2)}, r"missing.dtype"),
        ({"contributions": torch.zeros(3, 2)}, r"contributions.shape"),
        ({"contributions": torch.zeros(2, 2, 1)}, r"contributions.shape"),
        ({"contributions": torch.zeros(3, 1, 1)}, r"contributions.shape"),
        ({"contributions": torch.zeros(3, 2, 2)}, r"contributions.shape"),
    ],
)
def test_tabular_data_incorrect_shape(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_data(**kwargs)


def test_tabular_data_contributions_default() -> None:
    assert make_data().contributions is None


def test_tabular_data_contributions() -> None:
    contributions = torch.ones(3, 2, 1)
    assert make_data(contributions=contributions).contributions is contributions


def test_tabular_data_missing_default() -> None:
    assert make_data().missing is None


def test_tabular_data_missing() -> None:
    features = torch.tensor([[NAN, 0.0], [0.0, 0.0], [0.0, 0.0]])
    missing = torch.isnan(features)
    assert make_data(features=features, missing=missing).missing is missing


def test_tabular_data_categories_default() -> None:
    assert make_data().categories == {}


def test_tabular_data_categorical_features_default() -> None:
    assert make_data().categorical_features == {}


def test_tabular_data_categorical_features() -> None:
    data = make_data(categories={1: ("a", "b", "c"), 0: ("d",)})
    assert list(data.categorical_features.items()) == [(0, 1), (1, 3)]


def test_tabular_data_numerical_features_default() -> None:
    assert make_data().numerical_features == (0, 1)


def test_tabular_data_numerical_features() -> None:
    assert make_data(categories={0: ("a",)}).numerical_features == (1,)


def test_tabular_data_summary() -> None:
    assert make_data(class_names=("n", "p")).summary() == (
        "TabularData(\n"
        "  (num_examples): 3\n"
        "  (num_features): 2\n"
        "  (num_outputs): 1\n"
        "  (target_names): ('y',)\n"
        "  (class_names): ('n', 'p')\n"
        "  (dtype): torch.float32\n"
        "  (device): cpu\n"
        ")"
    )

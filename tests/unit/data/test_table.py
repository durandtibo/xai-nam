from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import is_polars_available

from tests.conftest import polars_available
from tests.helpers import make_generator
from xainam.data import Categorical, Numeric, Schema, TableData
from xainam.data.table import _read_feature, _read_value, _validate_features

if is_polars_available():
    import polars as pl

NAN = float("nan")
SCHEMA = Schema([Numeric("age", nullable=True), Categorical("city", ("a", "b"))])


def _data(**kwargs: Any) -> TableData:
    arguments: dict[str, Any] = {
        "schema": SCHEMA,
        "features": torch.tensor([[1.0, 0.0], [NAN, 1.0], [3.0, 0.0]]),
        "target": torch.tensor([[0.0], [1.0], [2.0]]),
        "weight": torch.tensor([1.0, 2.0, 3.0]),
    }
    return TableData(**(arguments | kwargs))


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"city": ["b", "a"], "age": [20, None], "churn": [True, False], "w": [1.0, 2.0]}
    )


###############################
#     Tests for TableData     #
###############################


def test_table_data_len() -> None:
    assert len(_data()) == 3


def test_table_data_without_target_and_weight() -> None:
    data = TableData(SCHEMA, torch.zeros(2, 2))
    assert data.target is None
    assert data.weight is None


def test_table_data_schema_not_a_schema() -> None:
    with pytest.raises(TypeError, match=r"schema must be an instance"):
        _data(schema=["age", "city"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target": torch.zeros(3)}, r"target.ndim"),
        ({"target": torch.zeros(2, 1)}, r"number of targets"),
        ({"target": torch.full((3, 1), NAN)}, r"target is finite"),
        ({"weight": torch.ones(2)}, r"weight.shape"),
        ({"weight": torch.tensor([1.0, -1.0, 1.0])}, r"weight is finite and not negative"),
        ({"weight": torch.tensor([1.0, NAN, 1.0])}, r"weight is finite and not negative"),
    ],
)
def test_table_data_invalid_target_or_weight(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _data(**kwargs)


########################################
#     Tests for _validate_features     #
########################################


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (torch.zeros(2), r"features.ndim"),
        (torch.zeros(2, 3), r"number of features"),
        (torch.zeros(2, 2, dtype=torch.long), r"features are floating point"),
        (torch.tensor([[float("inf"), 0.0]]), r"features have infinite values"),
        (torch.tensor([[0.0, NAN]]), r"feature 'city' with NaN is nullable"),
        (torch.tensor([[0.0, 2.0]]), r"values of 'city' are category codes"),
        (torch.tensor([[0.0, -1.0]]), r"values of 'city' are category codes"),
        (torch.tensor([[0.0, 0.5]]), r"values of 'city' are category codes"),
    ],
)
def test_validate_features_invalid(features: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_features(SCHEMA, features)


def test_validate_features_nullable_categorical_with_nan() -> None:
    schema = Schema([Categorical("city", ("a",), nullable=True)])
    _validate_features(schema, torch.tensor([[NAN], [0.0]]))


##########################################
#     Tests for TableData.from_frame     #
##########################################


@polars_available
def test_from_frame() -> None:
    data = TableData.from_frame(_frame(), SCHEMA, target="churn", weight="w")
    assert objects_are_equal(data.features, torch.tensor([[20.0, 1.0], [NAN, 0.0]]), equal_nan=True)
    assert objects_are_equal(data.target, torch.tensor([[1.0], [0.0]]))
    assert objects_are_equal(data.weight, torch.tensor([1.0, 2.0]))
    assert data.schema == SCHEMA


@polars_available
def test_from_frame_several_targets() -> None:
    data = TableData.from_frame(_frame(), SCHEMA, target=["churn", "w"])
    assert objects_are_equal(data.target, torch.tensor([[1.0, 1.0], [0.0, 2.0]]))


@polars_available
def test_from_frame_without_target() -> None:
    assert TableData.from_frame(_frame(), SCHEMA).target is None


@polars_available
def test_from_frame_dtype() -> None:
    data = TableData.from_frame(_frame(), SCHEMA, target="churn", dtype=torch.float64)
    assert data.features.dtype == torch.float64
    assert objects_are_equal(data.target, torch.tensor([[1.0], [0.0]], dtype=torch.float64))


@polars_available
def test_from_frame_uses_the_codes_of_the_schema() -> None:
    schema = Schema([Categorical("city", ("b", "a"))])
    data = TableData.from_frame(_frame(), schema)
    assert objects_are_equal(data.features, torch.tensor([[0.0], [1.0]]))


@polars_available
def test_from_frame_unseen_category_of_a_nullable_feature() -> None:
    schema = Schema([Categorical("city", ("a",), nullable=True)])
    data = TableData.from_frame(_frame(), schema)
    assert objects_are_equal(data.features, torch.tensor([[NAN], [0.0]]), equal_nan=True)


@polars_available
def test_from_frame_unseen_category_of_a_feature_that_is_not_nullable() -> None:
    schema = Schema([Categorical("city", ("a",))])
    with pytest.raises(ValueError, match=r"feature 'city' with NaN is nullable"):
        TableData.from_frame(_frame(), schema)


@polars_available
def test_from_frame_null_of_a_feature_that_is_not_nullable() -> None:
    with pytest.raises(ValueError, match=r"feature 'age' with NaN is nullable"):
        TableData.from_frame(_frame(), Schema([Numeric("age")]))


@polars_available
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target": "zip"}, r"target or weight column"),
        ({"target": "city"}, r"target or weight column"),
        ({"weight": "zip"}, r"target or weight column"),
        ({"target": []}, r"target"),
        ({"dtype": torch.long}, r"is floating point"),
    ],
)
def test_from_frame_invalid_argument(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TableData.from_frame(_frame(), SCHEMA, **kwargs)


@polars_available
def test_from_frame_missing_feature_column() -> None:
    with pytest.raises(ValueError, match=r"feature"):
        TableData.from_frame(_frame(), Schema([Numeric("zip")]))


#####################################
#     Tests for TableData.split     #
#####################################


def test_split_consecutive() -> None:
    first, second = _data().split([2, 1])
    assert objects_are_equal(first.target, torch.tensor([[0.0], [1.0]]))
    assert objects_are_equal(second.weight, torch.tensor([3.0]))


def test_split_without_target_and_weight() -> None:
    first, _ = TableData(SCHEMA, torch.zeros(3, 2)).split([2, 1])
    assert first.target is None
    assert first.weight is None


def test_split_shuffled_keeps_the_rows_together() -> None:
    (data,) = _data().split([3], generator=make_generator())
    target = data.target
    assert target is not None
    assert objects_are_equal(data.weight, target[:, 0] + 1)


def test_split_wrong_sizes() -> None:
    with pytest.raises(RuntimeError, match=r"split_with_sizes"):
        _data().split([1, 1])


#####################################
#     Tests for TableData._take     #
#####################################


def test_take() -> None:
    data = _data()._take(torch.tensor([2, 0]))
    assert objects_are_equal(data.target, torch.tensor([[2.0], [0.0]]))
    assert objects_are_equal(data.weight, torch.tensor([3.0, 1.0]))


#################################
#     Tests for _read_value     #
#################################


@polars_available
def test_read_value_enum() -> None:
    series = pl.Series("y", ["b", "a"], dtype=pl.Enum(["a", "b"]))
    assert objects_are_equal(_read_value(series, torch.float32), torch.tensor([1.0, 0.0]))


@polars_available
def test_read_value_null() -> None:
    with pytest.raises(ValueError, match=r"number of nulls of column 'y'"):
        _read_value(pl.Series("y", [1, None]), torch.float32)


@polars_available
def test_read_value_string() -> None:
    with pytest.raises(ValueError, match=r"is numerical, boolean or enum"):
        _read_value(pl.Series("y", ["a"]), torch.float32)


###################################
#     Tests for _read_feature     #
###################################


@polars_available
def test_read_feature_boolean_categorical() -> None:
    values = _read_feature(
        pl.Series("x", [True, False, None]), Categorical("x", ("False", "True")), torch.float32
    )
    assert objects_are_equal(values, torch.tensor([1.0, 0.0, NAN]), equal_nan=True)


@polars_available
def test_read_feature_integer_categorical() -> None:
    values = _read_feature(pl.Series("x", [7, 3]), Categorical("x", ("3", "7")), torch.float32)
    assert objects_are_equal(values, torch.tensor([1.0, 0.0]))


@polars_available
def test_read_feature_float_categorical() -> None:
    with pytest.raises(ValueError, match=r"has categories"):
        _read_feature(pl.Series("x", [1.0]), Categorical("x", ("1",)), torch.float32)


@polars_available
def test_read_feature_textual_numeric() -> None:
    with pytest.raises(ValueError, match=r"is numerical"):
        _read_feature(pl.Series("x", ["a"]), Numeric("x"), torch.float32)

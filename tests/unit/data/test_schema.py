from __future__ import annotations

from typing import Any

import pytest
from coola.utils.imports import MissingPackageError, is_polars_available

from tests.conftest import polars_available
from xainam.data import Categorical, Numeric, Schema
from xainam.data.schema import _infer_feature

if is_polars_available():
    import polars as pl


def _schema() -> Schema:
    return Schema(
        [Numeric("age"), Categorical("city", ("a", "b"), nullable=True), Numeric("income")]
    )


#############################
#     Tests for Numeric     #
#############################


def test_numeric_defaults_to_not_nullable() -> None:
    assert Numeric("age").nullable is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"name": 1}, r"name must be an instance"),
        ({"name": "age", "nullable": 1}, r"nullable must be an instance"),
    ],
)
def test_numeric_invalid(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        Numeric(**kwargs)


#################################
#     Tests for Categorical     #
#################################


def test_categorical_categories_are_a_tuple() -> None:
    assert Categorical("city", ["a", "b"]).categories == ("a", "b")


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"name": 1, "categories": ("a",)}, TypeError, r"name must be an instance"),
        ({"name": "c", "categories": ()}, ValueError, r"categories"),
        ({"name": "c", "categories": (1,)}, TypeError, r"category must be an instance"),
        ({"name": "c", "categories": ("a", "a")}, ValueError, r"categories of 'c' must be unique"),
        (
            {"name": "c", "categories": ("a",), "nullable": 1},
            TypeError,
            r"nullable must be an instance",
        ),
    ],
)
def test_categorical_invalid(kwargs: dict[str, Any], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        Categorical(**kwargs)


############################
#     Tests for Schema     #
############################


def test_schema_names() -> None:
    assert _schema().names == ("age", "city", "income")


def test_schema_numerical() -> None:
    assert _schema().numerical == (0, 2)


def test_schema_categorical() -> None:
    assert _schema().categorical == (1,)


def test_schema_nullable() -> None:
    assert _schema().nullable == (1,)


def test_schema_len() -> None:
    assert len(_schema()) == 3


def test_schema_iter() -> None:
    assert [feature.name for feature in _schema()] == ["age", "city", "income"]


@pytest.mark.parametrize("key", [1, "city"])
def test_schema_getitem(key: int | str) -> None:
    assert _schema()[key] == Categorical("city", ("a", "b"), nullable=True)


def test_schema_index() -> None:
    assert _schema().index("income") == 2


def test_schema_index_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"feature"):
        _schema().index("zip")


def test_schema_equal() -> None:
    assert _schema() == _schema()


def test_schema_different_order_is_not_equal() -> None:
    assert Schema([Numeric("a"), Numeric("b")]) != Schema([Numeric("b"), Numeric("a")])


def test_schema_empty() -> None:
    with pytest.raises(ValueError, match=r"features"):
        Schema([])


def test_schema_not_a_feature() -> None:
    features: list[Any] = ["age"]
    with pytest.raises(TypeError, match=r"feature must be an instance"):
        Schema(features)


def test_schema_duplicate_names() -> None:
    with pytest.raises(ValueError, match=r"names of the features must be unique"):
        Schema([Numeric("a"), Numeric("a")])


##################################
#     Tests for Schema.infer     #
##################################


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "age": [20, None],
            "city": ["b", "a"],
            "flag": [True, False],
            "kind": pl.Series(["y", "x"], dtype=pl.Enum(["y", "x"])),
        }
    )


@polars_available
def test_schema_infer() -> None:
    assert Schema.infer(_frame()) == Schema(
        [
            Numeric("age", nullable=True),
            Categorical("city", ("a", "b")),
            Categorical("flag", ("False", "True")),
            Categorical("kind", ("y", "x")),
        ]
    )


@polars_available
def test_schema_infer_selects_and_orders_the_features() -> None:
    assert Schema.infer(_frame(), features=["city", "age"]).names == ("city", "age")


@polars_available
def test_schema_infer_categories() -> None:
    schema = Schema.infer(_frame(), features=["age"], categories={"age": ("20", "30")})
    assert schema["age"] == Categorical("age", ("20", "30"), nullable=True)


@polars_available
def test_schema_infer_unknown_feature() -> None:
    with pytest.raises(ValueError, match=r"feature"):
        Schema.infer(_frame(), features=["zip"])


@polars_available
def test_schema_infer_categories_of_another_column() -> None:
    with pytest.raises(ValueError, match=r"column of categories"):
        Schema.infer(_frame(), features=["age"], categories={"city": ("a",)})


def test_schema_infer_without_polars(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_missing() -> None:
        msg = "'polars' package is required"
        raise MissingPackageError(msg)

    monkeypatch.setattr("xainam.data.schema.check_polars", raise_missing)
    frame: Any = None
    with pytest.raises(MissingPackageError, match=r"'polars' package is required"):
        Schema.infer(frame)


####################################
#     Tests for _infer_feature     #
####################################


@polars_available
def test_infer_feature_float() -> None:
    assert _infer_feature(pl.Series("x", [1.0])) == Numeric("x")


@polars_available
def test_infer_feature_polars_categorical() -> None:
    series = pl.Series("x", ["b", "a", None], dtype=pl.Categorical)
    assert _infer_feature(series) == Categorical("x", ("a", "b"), nullable=True)


@polars_available
def test_infer_feature_nan() -> None:
    with pytest.raises(ValueError, match=r"has NaN values"):
        _infer_feature(pl.Series("x", [float("nan")]))


@polars_available
def test_infer_feature_unsupported_type() -> None:
    with pytest.raises(ValueError, match=r"is not supported"):
        _infer_feature(pl.Series("x", [[1]]))


####################################
#     Tests for Schema.numeric     #
####################################


def test_schema_numeric() -> None:
    assert Schema.numeric(2) == Schema([Numeric("x0"), Numeric("x1")])


def test_schema_numeric_nullable() -> None:
    assert Schema.numeric(1, nullable=True) == Schema([Numeric("x0", nullable=True)])


@pytest.mark.parametrize("num_features", [0, -1])
def test_schema_numeric_too_small(num_features: int) -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        Schema.numeric(num_features)


def test_schema_numeric_not_an_integer() -> None:
    num_features: Any = 2.0
    with pytest.raises(TypeError, match=r"num_features"):
        Schema.numeric(num_features)

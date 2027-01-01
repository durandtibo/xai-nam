from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import as_table
from xainam.data import Schema
from xainam.explain import PatternGAM, ShapeCurve
from xainam.models import NAM
from xainam.report import importance_table, missing_table, model_table, pattern_table
from xainam.report.tables import _format_term, _validate_names
from xainam.tasks import Regression

if TYPE_CHECKING:
    from rich.table import Table


def _cells(table: Table) -> list[list[str]]:
    r"""Return the cells of a table, row by row."""
    columns = [[str(cell) for cell in column.cells] for column in table.columns]
    return [list(row) for row in zip(*columns, strict=True)]


def _headers(table: Table) -> list[str]:
    return [str(column.header) for column in table.columns]


def _pattern() -> PatternGAM:
    return PatternGAM(
        pattern=torch.tensor([1.0, 2.0]),
        slope=torch.tensor([0.5, 1.0]),
        intercept=torch.tensor([0.0, -1.0]),
        model_std=torch.tensor([2.0, 4.0]),
        pattern_std=torch.tensor([0.5, 0.25]),
    )


#################################
#     Tests for model_table     #
#################################


def test_model_table_rows() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.switch_off([1], as_table(model, torch.zeros(3, 2)))
    assert _cells(model_table(model)) == [
        ["0", "1", "yes"],
        ["1", "1", "no"],
        ["0 x 1", "2", "yes"],
    ]


def test_model_table_headers() -> None:
    assert _headers(model_table(NAM(Schema.numeric(2), Regression()))) == [
        "term",
        "order",
        "active",
    ]


def test_model_table_title_and_caption() -> None:
    table = model_table(NAM(Schema.numeric(1), Regression(), hidden_sizes=(4,)))
    assert str(table.title) == "NAM"
    # The hidden layer (4 weights, 4 biases), the output weights (4) and the bias of the model.
    assert table.caption == "13 parameters"


def test_model_table_feature_names() -> None:
    table = model_table(NAM(Schema.numeric(2), Regression()), feature_names=["age", "income"])
    assert [row[0] for row in _cells(table)] == ["age", "income"]


def test_model_table_wrong_number_of_names() -> None:
    with pytest.raises(ValueError, match=r"Expected 2 feature names but received 3"):
        model_table(NAM(Schema.numeric(2), Regression()), feature_names=["a", "b", "c"])


######################################
#     Tests for importance_table     #
######################################


def test_importance_table_is_sorted() -> None:
    table = importance_table(torch.tensor([1.0, 3.0, 2.0]), [(0,), (1,), (0, 1)])
    assert _cells(table) == [["1", "3"], ["0 x 1", "2"], ["0", "1"]]


def test_importance_table_of_one_output() -> None:
    table = importance_table(torch.tensor([[0.5]]), [(0,)])
    assert _headers(table) == ["term", "importance"]


def test_importance_table_of_several_outputs_is_sorted_by_the_mean() -> None:
    table = importance_table(torch.tensor([[1.0, 1.0], [0.0, 4.0]]), [(0,), (1,)])
    assert _headers(table) == ["term", "output 0", "output 1"]
    assert _cells(table) == [["1", "0", "4"], ["0", "1", "1"]]


def test_importance_table_feature_names() -> None:
    table = importance_table(torch.tensor([1.0]), [(1,)], feature_names=["age", "income"])
    assert _cells(table) == [["income", "1"]]


def test_importance_table_without_term() -> None:
    assert importance_table(torch.zeros(0), []).row_count == 0


@pytest.mark.parametrize("shape", [(3,), (2, 1, 1), ()])
def test_importance_table_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected importances of shape"):
        importance_table(torch.zeros(shape), [(0,), (1,)])


def test_importance_table_missing_name() -> None:
    with pytest.raises(ValueError, match=r"at least 2 feature names"):
        importance_table(torch.zeros(1), [(1,)], feature_names=["a"])


###################################
#     Tests for pattern_table     #
###################################


def test_pattern_table_rows() -> None:
    table = pattern_table(_pattern(), [(0,), (1,)])
    assert _cells(table) == [
        ["0", "1", "0.5", "0", "2", "0.5", "1"],
        ["1", "2", "1", "-1", "4", "0.25", "1"],
    ]


def test_pattern_table_headers() -> None:
    assert _headers(pattern_table(_pattern(), [(0,), (1,)])) == [
        "term",
        "pattern",
        "slope",
        "intercept",
        "model_std",
        "pattern_std",
        "importance",
    ]


def test_pattern_table_wrong_number_of_terms() -> None:
    with pytest.raises(ValueError, match=r"Expected an explanation of 1 terms"):
        pattern_table(_pattern(), [(0,)])


def test_pattern_table_missing_name() -> None:
    with pytest.raises(ValueError, match=r"at least 2 feature names"):
        pattern_table(_pattern(), [(0,), (1,)], feature_names=["a"])


#####################################
#     Tests for _validate_names     #
#####################################


@pytest.mark.parametrize("names", [None, ["a", "b"], ["a", "b", "c"]])
def test_validate_names(names: list[str] | None) -> None:
    assert _validate_names([(0, 1)], names) is None


def test_validate_names_without_term() -> None:
    assert _validate_names([], []) is None


def test_validate_names_too_few() -> None:
    with pytest.raises(ValueError, match=r"at least 3 feature names but received 1"):
        _validate_names([(0,), (2,)], ["a"])


##################################
#     Tests for _format_term     #
##################################


def test_format_term_indices() -> None:
    assert _format_term((2, 0), None).plain == "2 x 0"


def test_format_term_names() -> None:
    assert _format_term((1,), ["a", "[b]"]).plain == "[b]"


def test_model_table_title_of_a_nested_class() -> None:
    class Nested(NAM):
        pass

    title = str(model_table(Nested(Schema.numeric(1), Regression(), hidden_sizes=(4,))).title)
    assert title == "test_model_table_title_of_a_nested_class.<locals>.Nested"


###################################
#     Tests for missing_table     #
###################################


def _curve(missing: torch.Tensor | None, num_outputs: int = 1) -> ShapeCurve:
    return ShapeCurve(
        feature=1, x=torch.zeros(2), y=torch.zeros(2, num_outputs), missing_effect=missing
    )


def test_missing_table_values() -> None:
    table = missing_table([_curve(torch.tensor([0.5]))])
    assert [next(iter(column.cells)) for column in table.columns][1] == "0.5"


def test_missing_table_not_handled() -> None:
    table = missing_table([_curve(None, num_outputs=2)])
    assert [str(next(iter(column.cells))) for column in table.columns] == ["1", "-", "-"]


def test_missing_table_headers_with_several_outputs() -> None:
    table = missing_table([_curve(torch.zeros(2), num_outputs=2)])
    assert [column.header for column in table.columns] == ["feature", "output 0", "output 1"]


def test_missing_table_feature_names() -> None:
    table = missing_table([_curve(None)], feature_names=["age", "income"])
    assert str(next(iter(table.columns[0].cells))) == "income"


def test_missing_table_without_curve() -> None:
    assert missing_table([]).row_count == 0


def test_missing_table_too_few_feature_names() -> None:
    with pytest.raises(ValueError, match=r"feature names"):
        missing_table([_curve(None)], feature_names=["age"])

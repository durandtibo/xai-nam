from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import as_table, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import SplineNAM
from xainam.shapes import SplineShapeModule
from xainam.tasks import Regression


def _make(num_outputs: int = 1) -> SplineNAM:
    torch.manual_seed(0)
    return SplineNAM(Schema.numeric(2), Regression(num_outputs), num_knots=3)


###############################
#     Tests for SplineNAM     #
###############################


def test_spline_nam_terms() -> None:
    assert _make().terms == ((0,), (1,))


def test_spline_nam_contributions_equal_the_shape_module() -> None:
    model = _make(num_outputs=2)
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_equal(
        model(x).contributions, get_shape_module(model, SplineShapeModule)(x.unsqueeze(-1))
    )


def test_spline_nam_initialize_uses_quantiles() -> None:
    model = _make()
    data = torch.tensor([[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [10.0, 8.0]])
    model.initialize(as_table(model, data))
    assert objects_are_equal(
        get_shape_module(model, SplineShapeModule).knots.detach(),
        torch.tensor([[-1.0, -0.6, 1.0], [-1.0, 0.0, 1.0]]),
    )


def test_spline_nam_initialize_ignores_missing_values() -> None:
    model = SplineNAM(Schema.numeric(2, nullable=True), Regression(), num_knots=3)
    data = torch.tensor([[0.0, 1.0], [float("nan"), 2.0], [2.0, 3.0]])
    model.initialize(as_table(model, data))
    assert objects_are_equal(
        get_shape_module(model, SplineShapeModule).knots[0].detach(), torch.tensor([-1.0, 0.0, 1.0])
    )


def test_spline_nam_initialize_does_not_change_the_data() -> None:
    data = torch.rand(10, 2, generator=make_generator())
    expected = data.clone()
    _make().initialize(as_table(_make(), data))
    assert objects_are_equal(data, expected)


@pytest.mark.parametrize(
    "data",
    [torch.zeros(3), torch.zeros(3, 3), torch.zeros(0, 2), torch.full((3, 2), float("nan"))],
)
def test_spline_nam_initialize_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(
        ValueError,
        match=r"features.ndim|number of features|Expected features of shape|not nullable",
    ):
        _make().initialize(as_table(_make(), data))


def test_spline_nam_weights() -> None:
    groups = _make().weights()
    assert [terms.tolist() for _, terms in groups] == [[0, 1]]


def test_spline_nam_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        SplineNAM(Schema.numeric(0), Regression())

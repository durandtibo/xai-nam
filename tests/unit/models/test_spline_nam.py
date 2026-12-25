from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.models import SplineNAM


def _make(num_outputs: int = 1) -> SplineNAM:
    torch.manual_seed(0)
    return SplineNAM(2, num_outputs, num_knots=3)


###############################
#     Tests for SplineNAM     #
###############################


def test_spline_nam_terms() -> None:
    assert _make().terms == ((0,), (1,))


def test_spline_nam_contributions_equal_the_shape_module() -> None:
    model = _make(num_outputs=2)
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_equal(model(x).contributions, model.shape_module(x.unsqueeze(-1)))


def test_spline_nam_initialize_knots_uses_quantiles() -> None:
    model = _make()
    data = torch.tensor([[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [10.0, 8.0]])
    model.initialize_knots(data)
    assert objects_are_equal(
        model.shape_module.knots.detach(), torch.tensor([[0.0, 2.0, 10.0], [4.0, 6.0, 8.0]])
    )


def test_spline_nam_initialize_knots_ignores_missing_values() -> None:
    model = _make()
    data = torch.tensor([[0.0, 1.0], [float("nan"), 2.0], [2.0, 3.0]])
    model.initialize_knots(data)
    assert objects_are_equal(model.shape_module.knots[0].detach(), torch.tensor([0.0, 1.0, 2.0]))


def test_spline_nam_initialize_knots_does_not_change_the_data() -> None:
    data = torch.rand(10, 2, generator=make_generator())
    expected = data.clone()
    _make().initialize_knots(data)
    assert objects_are_equal(data, expected)


@pytest.mark.parametrize(
    "data",
    [torch.zeros(3), torch.zeros(3, 3), torch.zeros(0, 2), torch.full((3, 2), float("nan"))],
)
def test_spline_nam_initialize_knots_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _make().initialize_knots(data)


def test_spline_nam_compute_roughness() -> None:
    model = _make(num_outputs=2)
    assert objects_are_allclose(model.compute_roughness(), model.shape_module.compute_roughness())


def test_spline_nam_term_parameters() -> None:
    groups = _make().term_parameters()
    assert [terms.tolist() for _, terms in groups] == [[0, 1], [0, 1]]


def test_spline_nam_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        SplineNAM(0)

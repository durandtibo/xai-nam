from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import as_table, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import GPNAM
from xainam.shapes import FourierShapeModule
from xainam.tasks import Regression


def _make(num_outputs: int = 1) -> GPNAM:
    torch.manual_seed(0)
    return GPNAM(Schema.numeric(2), Regression(num_outputs), num_frequencies=3).double()


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    x = torch.rand(20, 2, generator=generator, dtype=torch.double)
    return x, torch.rand(20, 1, generator=generator, dtype=torch.double)


###########################
#     Tests for GPNAM     #
###########################


def test_gp_nam_contributions_equal_the_shape_module() -> None:
    model = _make(num_outputs=2)
    x, _ = _data()
    assert objects_are_equal(
        model(x).contributions, get_shape_module(model, FourierShapeModule)(x.unsqueeze(-1))
    )


def test_gp_nam_weights() -> None:
    [(parameter, terms)] = _make().weights()
    assert parameter.shape == (2, 3, 1)
    assert terms.tolist() == [0, 1]


def test_gp_nam_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        GPNAM(Schema.numeric(0), Regression())


def test_gp_nam_fourier_module() -> None:
    model = _make()
    assert model._fourier_module() is model.get_submodule("blocks.0.shape_module")


def test_gp_nam_compute_linear_features() -> None:
    model = _make()
    x, _ = _data()
    expected = get_shape_module(model, FourierShapeModule).compute_features(x.unsqueeze(-1))
    assert objects_are_equal(model.compute_linear_features(x), expected)


def test_gp_nam_compute_linear_features_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make().compute_linear_features(torch.zeros(4, 3))


def test_gp_nam_linear_weight() -> None:
    model = _make()
    assert model.linear_weight() is get_shape_module(model, FourierShapeModule).weight


def test_gp_nam_compute_linear_features_scales_the_input() -> None:
    model = GPNAM(Schema.numeric(1), Regression(), num_frequencies=3)
    expected = model.compute_linear_features(torch.tensor([[1.0]]))
    model.initialize(as_table(model, torch.tensor([[0.0], [10.0]])))
    assert objects_are_allclose(model.compute_linear_features(torch.tensor([[10.0]])), expected)

from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import get_shape_module
from xainam.data import Schema
from xainam.models import NAM, SplineNAM
from xainam.penalties import SmoothnessPenalty
from xainam.shapes import SplineShapeModule
from xainam.tasks import Regression

#######################################
#     Tests for SmoothnessPenalty     #
#######################################


def test_smoothness_penalty_is_the_weighted_sum_of_roughness() -> None:
    torch.manual_seed(0)
    model = SplineNAM(Schema.numeric(2), Regression(3), num_knots=4)
    output = SmoothnessPenalty(weight=0.5)(model, torch.zeros(4, 2, 3))
    assert objects_are_allclose(
        output, 0.5 * get_shape_module(model, SplineShapeModule).roughness().sum()
    )


def test_smoothness_penalty_gradient_reaches_the_coefficients() -> None:
    torch.manual_seed(0)
    model = SplineNAM(Schema.numeric(2), Regression(), num_knots=4)
    SmoothnessPenalty()(model, torch.zeros(4, 2, 1)).backward()
    gradient = get_shape_module(model, SplineShapeModule).coefficients.grad
    assert gradient is not None
    assert gradient.abs().sum() > 0


def test_smoothness_penalty_model_without_roughness() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(SmoothnessPenalty()(model, torch.zeros(4, 2, 1)), torch.tensor(0.0))


def test_smoothness_penalty_model_that_is_not_additive() -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        SmoothnessPenalty()(nn.Linear(2, 1), torch.zeros(4, 2, 1))

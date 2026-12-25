from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from xainam.models import NAM, SplineNAM
from xainam.penalties import SmoothnessPenalty

#######################################
#     Tests for SmoothnessPenalty     #
#######################################


def test_smoothness_penalty_is_the_weighted_sum_of_roughness() -> None:
    torch.manual_seed(0)
    model = SplineNAM(2, 3, num_knots=4)
    output = SmoothnessPenalty(weight=0.5)(model, torch.zeros(4, 2, 3))
    assert objects_are_allclose(output, 0.5 * model.shape_module.compute_roughness().sum())


def test_smoothness_penalty_gradient_reaches_the_coefficients() -> None:
    torch.manual_seed(0)
    model = SplineNAM(2, num_knots=4)
    SmoothnessPenalty()(model, torch.zeros(4, 2, 1)).backward()
    assert model.shape_module.coefficients.grad is not None
    assert model.shape_module.coefficients.grad.abs().sum() > 0


def test_smoothness_penalty_model_without_roughness() -> None:
    with pytest.raises(
        TypeError, match=r"NAM does not have .*it has no module with a compute_roughness method"
    ):
        SmoothnessPenalty()(NAM(2, hidden_sizes=(4,)), torch.zeros(4, 2, 1))

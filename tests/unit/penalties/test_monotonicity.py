from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import ComputedModel, as_table, get_shape_module
from xainam.data import Schema
from xainam.models import NAM, DNAMite
from xainam.penalties import MonotonicityPenalty
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


class _Linear(ComputedModel):
    r"""A model whose main effects are ``slope * x`` with slopes 2 and
    -3."""

    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,), (0, 1)])
        self.slopes = torch.nn.Parameter(torch.tensor([2.0, -3.0]))

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        mains = input * self.slopes
        return torch.cat([mains, -input.prod(dim=1, keepdim=True)], dim=1).unsqueeze(-1)


CONTRIBUTIONS = torch.zeros(1, 3, 1)

#########################################
#     Tests for MonotonicityPenalty     #
#########################################


@pytest.mark.parametrize(
    ("directions", "expected"),
    [
        ({0: 1}, 0.0),
        ({0: -1}, 4.0),
        ({1: 1}, 9.0),
        ({1: -1}, 0.0),
        ({1: 1, 0: -1}, 13.0),
    ],
)
def test_monotonicity_penalty_value(directions: dict[int, int], expected: float) -> None:
    output = MonotonicityPenalty(directions)(_Linear(), CONTRIBUTIONS)
    assert objects_are_equal(output, torch.tensor(expected))


def test_monotonicity_penalty_weight() -> None:
    output = MonotonicityPenalty({0: -1}, weight=0.5)(_Linear(), CONTRIBUTIONS)
    assert objects_are_equal(output, torch.tensor(2.0))


def test_monotonicity_penalty_gradient() -> None:
    model = _Linear()
    MonotonicityPenalty({0: -1})(model, CONTRIBUTIONS).backward()
    assert model.slopes.grad is not None
    assert objects_are_allclose(model.slopes.grad, torch.tensor([4.0, 0.0]))


def test_monotonicity_penalty_without_grad_mode() -> None:
    with torch.no_grad():
        output = MonotonicityPenalty({0: -1})(_Linear(), CONTRIBUTIONS)
    assert objects_are_equal(output.detach(), torch.tensor(4.0))


def test_monotonicity_penalty_uses_the_bounds() -> None:
    model = NAM(Schema.numeric(1), Regression(), hidden_sizes=(1,))
    with torch.no_grad():
        # The main effect is -relu(x), decreasing only for positive values.
        for name, parameter in get_shape_module(model, MLPShapeModule).named_parameters():
            parameter.fill_(0.0 if name.endswith("bias") else 1.0)
        list(get_shape_module(model, MLPShapeModule).parameters())[-2].fill_(-1.0)
    penalty = MonotonicityPenalty({0: 1}, bounds=(-2.0, -1.0))
    assert objects_are_equal(penalty(model, torch.zeros(1, 1, 1)), torch.tensor(0.0))


def test_monotonicity_penalty_multiple_outputs() -> None:
    model = NAM(Schema.numeric(2), task=Regression(3), hidden_sizes=(4,))
    output = MonotonicityPenalty({0: 1})(model, torch.zeros(1, 2, 3))
    assert output.shape == ()


@pytest.mark.parametrize("training", [True, False])
def test_monotonicity_penalty_restores_the_mode(training: bool) -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), dropout=0.5).train(training)
    MonotonicityPenalty({0: 1})(model, torch.zeros(1, 2, 1))
    assert model.training is training


@pytest.mark.parametrize("device", get_available_devices())
def test_monotonicity_penalty_device(device: str) -> None:
    model = _Linear().to(device)
    output = MonotonicityPenalty({0: -1})(model, CONTRIBUTIONS.to(device))
    assert output.device == model.slopes.device


def test_monotonicity_penalty_repr() -> None:
    assert repr(MonotonicityPenalty({1: -1, 0: 1}, num_points=5)) == (
        "MonotonicityPenalty(weight=1.0, directions={0: 1, 1: -1}, bounds=(-1.0, 1.0), "
        "num_points=5)"
    )


def test_monotonicity_penalty_empty_directions() -> None:
    with pytest.raises(ValueError, match=r"at least one constrained feature"):
        MonotonicityPenalty({})


def test_monotonicity_penalty_negative_feature() -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        MonotonicityPenalty({-1: 1})


@pytest.mark.parametrize("direction", [0, 2])
def test_monotonicity_penalty_invalid_direction(direction: int) -> None:
    with pytest.raises(ValueError, match=r"direction"):
        MonotonicityPenalty({0: direction})


@pytest.mark.parametrize("bounds", [(1.0, 1.0), (1.0, 0.0), (0.0, float("inf"))])
def test_monotonicity_penalty_invalid_bounds(bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match=r"bounds"):
        MonotonicityPenalty({0: 1}, bounds=bounds)


def test_monotonicity_penalty_invalid_num_points() -> None:
    with pytest.raises(ValueError, match=r"num_points"):
        MonotonicityPenalty({0: 1}, num_points=1)


def test_monotonicity_penalty_feature_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        MonotonicityPenalty({2: 1})(_Linear(), CONTRIBUTIONS)


def test_monotonicity_penalty_feature_without_main_effect() -> None:
    model = _Linear()
    model.terms = ((0,), (0, 1), (0, 1))
    with pytest.raises(TypeError, match=r"_Linear has no main effect for the features \[1\]"):
        MonotonicityPenalty({1: 1})(model, CONTRIBUTIONS)


def test_monotonicity_penalty_model_without_input_derivative() -> None:
    model = DNAMite(Schema.numeric(2), Regression(), num_bins=4, embedding_dim=3, hidden_sizes=(4,))
    with pytest.raises(TypeError, match=r"DNAMite has no derivative with respect to its input"):
        MonotonicityPenalty({0: 1})(model, torch.zeros(2, 2, 1))


def test_monotonicity_penalty_is_in_scaled_units() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(1), Regression(), hidden_sizes=(8,))
    penalty = MonotonicityPenalty({0: 1})
    contributions = model(torch.zeros(2, 1)).contributions
    expected = penalty(model, contributions)
    model.initialize(as_table(model, torch.tensor([[0.0], [1000.0]])))
    assert objects_are_allclose(penalty(model, contributions), expected)


def test_monotonicity_penalty_with_a_large_offset() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(1), Regression(), hidden_sizes=(8,))
    shifted = NAM(Schema.numeric(1), Regression(), hidden_sizes=(8,))
    shifted.load_state_dict(model.state_dict())
    x = torch.tensor([[0.0], [100.0]], dtype=torch.float64)
    model.initialize(as_table(model, x))
    shifted.initialize(as_table(shifted, x + 1.7e9))
    contributions = torch.zeros(2, 1, 1)
    penalty = MonotonicityPenalty({0: 1})
    assert objects_are_allclose(penalty(shifted, contributions), penalty(model, contributions))

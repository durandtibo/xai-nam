from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.penalties import BasePenalty


class _Constant(BasePenalty):
    def compute_penalty(
        self,
        model: nn.Module,  # noqa: ARG002
        contributions: torch.Tensor,
    ) -> torch.Tensor:
        return contributions.new_tensor(3.0)


#################################
#     Tests for BasePenalty     #
#################################


def test_base_penalty_repr() -> None:
    assert repr(_Constant(0.5)) == "_Constant(weight=0.5)"


def test_base_penalty_forward_multiplies_by_weight() -> None:
    assert objects_are_equal(_Constant(2.0)(nn.Identity(), torch.zeros(1, 1, 1)), torch.tensor(6.0))


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_base_penalty_invalid_weight(weight: float) -> None:
    with pytest.raises(ValueError, match=r"weight"):
        _Constant(weight)


@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 1, 1)])
def test_base_penalty_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        _Constant()(nn.Identity(), torch.zeros(shape))


def test_base_penalty_proximal_step_does_nothing() -> None:
    model = nn.Linear(2, 1)
    before = model.weight.detach().clone()
    _Constant().proximal_step(model, step_size=1.0)
    assert objects_are_equal(model.weight.detach(), before)

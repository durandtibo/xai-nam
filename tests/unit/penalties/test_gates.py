from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from xainam.penalties import GateEntropyPenalty, GateSelectionPenalty


class _Gated(nn.Module):
    def __init__(self, gates: list[float]) -> None:
        super().__init__()
        self.terms = ((0,), (1,), (0, 1))
        self.values = nn.Parameter(torch.tensor(gates))

    def gates(self) -> torch.Tensor:
        return self.values


CONTRIBUTIONS = torch.zeros(1, 3, 1)

##########################################
#     Tests for GateSelectionPenalty     #
##########################################


@pytest.mark.parametrize(("alpha", "expected"), [(1.0, 1.0), (3.0, 1.75)])
def test_gate_selection_penalty_value(alpha: float, expected: float) -> None:
    # 0.5 * (0.5 + 0.75 + alpha * 0.75) for the values below.
    penalty = GateSelectionPenalty(0.5, alpha=alpha)
    value = penalty(_Gated([0.5, 0.75, 0.75]), CONTRIBUTIONS)
    assert objects_are_allclose(value, torch.tensor(expected))


def test_gate_selection_penalty_repr() -> None:
    assert repr(GateSelectionPenalty(0.5, alpha=2)) == (
        "GateSelectionPenalty(weight=0.5, alpha=2.0)"
    )


@pytest.mark.parametrize("alpha", [0.5, float("nan")])
def test_gate_selection_penalty_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match=r"alpha"):
        GateSelectionPenalty(alpha=alpha)


########################################
#     Tests for GateEntropyPenalty     #
########################################


def test_gate_entropy_penalty_value() -> None:
    # Only the gate at 0.5 has an entropy: log(2).
    value = GateEntropyPenalty(2.0)(_Gated([0.0, 0.5, 1.0]), CONTRIBUTIONS)
    assert objects_are_allclose(value, torch.tensor(1.3862943611), atol=1e-5)


def test_gate_entropy_penalty_of_binary_gates_has_finite_gradient() -> None:
    model = _Gated([0.0, 1.0, 0.0])
    (gradient,) = torch.autograd.grad(GateEntropyPenalty()(model, CONTRIBUTIONS), model.values)
    assert torch.isfinite(gradient).all()

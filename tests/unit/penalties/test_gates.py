from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from xainam.data import Schema
from xainam.models import NAM, AdditiveModel, FeatureTerms
from xainam.penalties import GateEntropyPenalty, GateSelectionPenalty
from xainam.penalties.gates import _model_gates
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


class _Gated(AdditiveModel):
    def __init__(self, gates: list[float]) -> None:
        blocks = [
            FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1, hidden_sizes=(4,))),
            FeatureTerms([(0, 1)], MLPShapeModule(1, 2, 1, hidden_sizes=(4,))),
        ]
        super().__init__(Schema.numeric(2), blocks, Regression())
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


##################################
#     Tests for _model_gates     #
##################################


def test_model_gates_returns_the_model() -> None:
    model = _Gated([0.0, 0.5, 1.0])
    additive, _ = _model_gates(model)
    assert additive is model


def test_model_gates_returns_the_gates() -> None:
    _, gates = _model_gates(_Gated([0.0, 0.5, 1.0]))
    assert objects_are_allclose(gates.detach(), torch.tensor([0.0, 0.5, 1.0]))


def test_model_gates_model_without_gates() -> None:
    with pytest.raises(TypeError, match=r"NAM has no gates"):
        _model_gates(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)))


def test_model_gates_model_that_is_not_additive() -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        _model_gates(nn.Linear(2, 2))

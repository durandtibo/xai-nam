from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.helpers import as_table, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import Schema
from xainam.explain import shape_curves
from xainam.models import NAM, AdditiveModel
from xainam.penalties import MonotonicityPenalty
from xainam.tasks import Regression

#############################################
#     Tests for the monotonicity of NAM     #
#############################################


def _smallest_step(weight: float) -> float:
    r"""Train a NAM on a target that is not monotonic and return the
    smallest step of its curve."""
    torch.manual_seed(0)
    x = torch.rand(256, 1, generator=make_generator()) * 2 - 1
    target = x + 0.5 * torch.sin(6 * x)
    model = NAM(schema=Schema.numeric(1), task=Regression(), hidden_sizes=(16, 16))
    loss, penalty = nn.MSELoss(), MonotonicityPenalty({0: 1}, weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        output = model(x)
        objective = loss(output.outputs, target) + penalty(model, output.contributions)
        objective.backward()
        optimizer.step()
    return shape_curves(model, as_table(model, x))[0].y.diff(dim=0).min().item()


def test_monotonicity_penalty_gives_a_monotonic_curve() -> None:
    assert _smallest_step(0.0) < -0.01
    assert _smallest_step(100.0) > -1e-3


# The grid with an odd number of points contains zero, where some functions are not smooth.
@pytest.mark.parametrize(
    "case",
    [
        case
        for case in MODEL_CASES
        # TimeNAM has no main effect to constrain: its terms depend on a feature and the time.
        if not case.name.startswith(("Ensemble", "TimeNAM")) and case.differentiable_input
    ],
    ids=repr,
)
def test_monotonicity_penalty_gradients_are_finite(case: ModuleCase) -> None:
    torch.manual_seed(0)
    model = case.build()
    assert isinstance(model, AdditiveModel)
    contributions = model(case.make_input()).contributions
    MonotonicityPenalty({0: 1, 1: -1}, num_points=11)(model, contributions).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

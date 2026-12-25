from __future__ import annotations

import pytest
import torch

from tests.helpers import make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.explain import shape_curves
from xainam.losses import MSELoss
from xainam.models import NAM, BaseAdditiveModel
from xainam.penalties import MonotonicityPenalty

#############################################
#     Tests for the monotonicity of NAM     #
#############################################


def _smallest_step(weight: float) -> float:
    r"""Train a NAM on a target that is not monotonic and return the
    smallest step of its curve."""
    torch.manual_seed(0)
    x = torch.rand(256, 1, generator=make_generator()) * 2 - 1
    target = x + 0.5 * torch.sin(6 * x)
    model = NAM(num_features=1, hidden_sizes=(16, 16))
    loss, penalty = MSELoss(), MonotonicityPenalty({0: 1}, weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        output = model(x)
        objective = loss(output.prediction, target) + penalty(model, output.contributions)
        objective.backward()
        optimizer.step()
    model.center(x)
    return shape_curves(model, x)[0].y.diff(dim=0).min().item()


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
    assert isinstance(model, BaseAdditiveModel)
    contributions = model(case.make_input()).contributions
    MonotonicityPenalty({0: 1, 1: -1}, num_points=11)(model, contributions).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

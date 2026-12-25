from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.losses import MSELoss
from xainam.metrics import concurvity
from xainam.models import NAM
from xainam.penalties import ConcurvityPenalty

###########################################
#     Tests for the concurvity of NAM     #
###########################################


def _train(weight: float) -> float:
    r"""Train a NAM on two identical features and return its
    concurvity."""
    torch.manual_seed(0)
    x = torch.rand(256, 1, generator=make_generator()) * 2 - 1
    features = torch.cat([x, x], dim=1)
    target = x**2
    model = NAM(num_features=2, hidden_sizes=(16,))
    loss, penalty = MSELoss(), ConcurvityPenalty(weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(200):
        optimizer.zero_grad()
        output = model(features)
        objective = loss(output.prediction, target) + penalty(model, output.contributions)
        objective.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return concurvity(model(features).contributions).item()


def test_concurvity_penalty_decorrelates_identical_features() -> None:
    assert _train(0.0) > 0.5
    assert _train(1.0) < 0.2

from __future__ import annotations

import torch
from torch import nn

from tests.helpers import make_generator
from xainam.data import Schema
from xainam.models import BayesNAM
from xainam.penalties import KLDivergencePenalty
from xainam.tasks import Regression

NUM_SAMPLES = 200

######################################
#     Tests for BayesNAM fitting     #
######################################


def test_bayes_nam_is_more_uncertain_without_data() -> None:
    torch.manual_seed(0)
    x = torch.rand(NUM_SAMPLES, 1, generator=make_generator()) - 1
    target = 2 * x + 1 + 0.1 * torch.randn(NUM_SAMPLES, 1, generator=make_generator(1))
    model = BayesNAM(Schema.numeric(1), Regression(), hidden_sizes=(16,), initial_std=0.05)
    loss, penalty = nn.MSELoss(), KLDivergencePenalty(weight=0.02 / NUM_SAMPLES)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(500):
        optimizer.zero_grad()
        output = model(x)
        (loss(output.outputs, target) + penalty(model, output.contributions)).backward()
        optimizer.step()

    model.eval()
    assert nn.MSELoss()(model(x).outputs, target) < 0.05
    # The data are in [-1, 0).
    samples = model.sample_contributions(torch.tensor([[-0.5], [2.0]]), num_samples=200)
    std = samples.std(dim=0)[:, 0, 0]
    assert std[1] > 3 * std[0]

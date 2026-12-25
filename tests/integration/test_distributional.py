from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.losses import NormalNLLLoss
from xainam.models import NAM

###############################################
#     Tests for distributional regression     #
###############################################


def test_namlss_recovers_the_mean_and_the_variance() -> None:
    torch.manual_seed(0)
    x = torch.rand(2000, 2, generator=make_generator()) * 2 - 1
    # The mean depends on the first feature, the standard deviation on the second one.
    mean = x[:, :1]
    std = 0.1 + 0.4 * (x[:, 1:] > 0)
    target = mean + std * torch.randn(2000, 1, generator=make_generator(1))
    loss = NormalNLLLoss()
    model = NAM(2, loss.num_parameters, hidden_sizes=(16, 16))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        loss(model(x).prediction, target).backward()
        optimizer.step()

    predicted_mean, predicted_variance = loss.compute_parameters(model.eval()(x).prediction)
    assert (predicted_mean - mean).abs().mean() < 0.1
    assert (predicted_variance.sqrt() - std).abs().mean() < 0.1

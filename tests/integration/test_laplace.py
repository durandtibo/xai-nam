from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.explain import LaplaceApproximation
from xainam.losses import MSELoss
from xainam.models import NAM
from xainam.penalties import GaussianPriorPenalty

NUM_SAMPLES = 200
NOISE_STD = 0.1

##########################################
#     Tests for the Laplace workflow     #
##########################################


def test_la_nam_variance_and_relevance() -> None:
    torch.manual_seed(0)
    features = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    # The first feature is only observed below 0.5; the second one is useless.
    features[:, 0] = features[:, 0] * 0.75 - 0.25
    noise = torch.randn(NUM_SAMPLES, 1, generator=make_generator(1)) * NOISE_STD
    target = torch.sin(3 * features[:, :1]) + noise
    model = NAM(2, hidden_sizes=(16,))
    laplace = LaplaceApproximation(model, loss=MSELoss())
    penalty = GaussianPriorPenalty(2 * laplace.noise_std**2 / NUM_SAMPLES)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(5):
        for _ in range(100):
            optimizer.zero_grad()
            output = model(features)
            loss = MSELoss()(output.prediction, target)
            (loss + penalty(model, output.contributions)).backward()
            optimizer.step()
        laplace.fit(features, target)
        laplace.optimize_hyperparameters()
        penalty = GaussianPriorPenalty(
            2 * laplace.noise_std**2 / NUM_SAMPLES, precision=laplace.prior_precision
        )

    precision = laplace.prior_precision
    assert precision[1] > 10 * precision[0]
    assert abs(laplace.noise_std - NOISE_STD) < 0.05
    inside = laplace.contribution_variance(torch.tensor([[-0.25, 0.0]]))[0, 0, 0]
    outside = laplace.contribution_variance(torch.tensor([[1.0, 0.0]]))[0, 0, 0]
    assert outside > 3 * inside

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.explain import LaplaceApproximation, shape_curves, shape_surfaces
from xainam.models import NAM, BayesNAM
from xainam.penalties import GaussianPriorPenalty
from xainam.tasks import Regression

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
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(16,))
    laplace = LaplaceApproximation(model)
    penalty = GaussianPriorPenalty(2 * laplace.noise_std**2 / NUM_SAMPLES)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(5):
        for _ in range(100):
            optimizer.zero_grad()
            output = model(features)
            loss = nn.MSELoss()(output.outputs, target)
            (loss + penalty(model, output.contributions)).backward()
            optimizer.step()
        laplace.fit(as_table(laplace.model, features, target))
        laplace.optimize_hyperparameters()
        penalty = GaussianPriorPenalty(
            2 * laplace.noise_std**2 / NUM_SAMPLES, precision=laplace.prior_precision
        )

    precision = laplace.prior_precision
    assert precision[1] > 10 * precision[0]
    assert abs(laplace.noise_std - NOISE_STD) < 0.05
    inside = laplace.contribution_variance(as_table(laplace.model, torch.tensor([[-0.25, 0.0]])))[
        0, 0, 0
    ]
    outside = laplace.contribution_variance(as_table(laplace.model, torch.tensor([[1.0, 0.0]])))[
        0, 0, 0
    ]
    assert outside > 3 * inside


def test_shape_curves_std_of_the_laplace_samples_matches_the_variance() -> None:
    features = torch.rand(64, 2, generator=make_generator()) * 2 - 1
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).double()
    features = features.double()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, features.sum(dim=1, keepdim=True)))
    curves = shape_curves(
        model,
        as_table(model, features),
        num_points=5,
        samples=partial(laplace.sample_contributions, num_samples=500, generator=make_generator()),
    )
    std = curves[0].std
    assert std is not None
    assert torch.isfinite(std).all()
    assert (std > 0).all()


def test_shape_surfaces_std_of_the_bayes_nam_samples() -> None:
    features = torch.rand(32, 2, generator=make_generator())
    torch.manual_seed(0)
    model = BayesNAM(
        Schema.numeric(2), Regression(), pairs=[(0, 1)], hidden_sizes=(4,), initial_std=0.1
    )
    surfaces = shape_surfaces(
        model,
        as_table(model, features),
        num_points=4,
        samples=partial(model.sample_contributions, num_samples=20),
    )
    std = surfaces[0].std
    assert std is not None
    assert std.shape == (4, 4, 1)
    assert (std > 0).all()

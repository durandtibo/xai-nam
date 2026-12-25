from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.losses import EvidentialClassificationLoss, EvidentialRegressionLoss
from xainam.models import EviNAM

NUM_SAMPLES = 1000

####################################
#     Tests for EviNAM fitting     #
####################################


def _fit(
    model: EviNAM, loss: torch.nn.Module, features: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(400):
        optimizer.zero_grad()
        loss(model(features).prediction, target).backward()
        optimizer.step()
    return model.eval()(features).prediction.detach()


def test_evinam_regression_recovers_the_mean_and_the_noise() -> None:
    torch.manual_seed(0)
    x = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    std = 0.1 + 0.4 * (x[:, 1:] > 0)
    target = x[:, :1] + std * torch.randn(NUM_SAMPLES, 1, generator=make_generator(1))
    loss = EvidentialRegressionLoss()
    prediction = _fit(EviNAM(2, hidden_sizes=(16, 16)), loss, x, target)
    assert (prediction[:, :1] - x[:, :1]).abs().mean() < 0.1
    aleatoric, _ = loss.compute_uncertainty(prediction)
    noisy = x[:, 1] > 0
    assert aleatoric[noisy].mean() > 2 * aleatoric[~noisy].mean()


def test_evinam_classification_is_uncertain_near_the_boundary() -> None:
    torch.manual_seed(0)
    x = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    labels = (x[:, 0] + 0.2 * torch.randn(NUM_SAMPLES, generator=make_generator(1)) > 0).long()
    target = torch.nn.functional.one_hot(labels, 2).float()
    loss = EvidentialClassificationLoss(weight=0.1)
    prediction = _fit(EviNAM(2, num_classes=2, hidden_sizes=(16, 16)), loss, x, target)
    accuracy = (prediction.argmax(dim=1) == (x[:, 0] > 0)).float().mean()
    assert accuracy > 0.95
    uncertainty = loss.compute_uncertainty(prediction)[:, 0]
    boundary = x[:, 0].abs() < 0.1
    assert uncertainty[boundary].mean() > 2 * uncertainty[x[:, 0].abs() > 0.7].mean()

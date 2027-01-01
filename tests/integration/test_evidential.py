from __future__ import annotations

import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NAM
from xainam.tasks import EvidentialClassification, EvidentialRegression
from xainam.training import fit

NUM_SAMPLES = 1000

########################################
#     Tests for evidential fitting     #
########################################


def test_evidential_regression_recovers_the_mean_and_the_noise() -> None:
    torch.manual_seed(0)
    x = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    std = 0.1 + 0.4 * (x[:, 1:] > 0)
    target = x[:, :1] + std * torch.randn(NUM_SAMPLES, 1, generator=make_generator(1))
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(16, 16))
    fit(
        model,
        as_table(model, x, target),
        learning_rate=0.01,
        max_epochs=400,
        batch_size=NUM_SAMPLES,
    )
    assert (model.predict(as_table(model, x)) - x[:, :1]).abs().mean() < 0.1
    aleatoric = model.task.uncertainty(model.compute_outputs(as_table(model, x)))["aleatoric"][:, 0]
    noisy = x[:, 1] > 0
    assert aleatoric[noisy].mean() > 2 * aleatoric[~noisy].mean()


def test_evidential_classification_is_uncertain_near_the_boundary() -> None:
    torch.manual_seed(0)
    x = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    labels = x[:, :1] + 0.2 * torch.randn(NUM_SAMPLES, 1, generator=make_generator(1)) > 0
    model = NAM(Schema.numeric(2), EvidentialClassification(2, weight=0.1), hidden_sizes=(16, 16))
    fit(
        model,
        as_table(model, x, labels.float()),
        learning_rate=0.01,
        max_epochs=400,
        batch_size=NUM_SAMPLES,
    )
    accuracy = (model.predict(as_table(model, x)).argmax(dim=1) == (x[:, 0] > 0)).float().mean()
    assert accuracy > 0.95
    uncertainty = model.task.uncertainty(model.compute_outputs(as_table(model, x)))["epistemic"][
        :, 0
    ]
    boundary = x[:, 0].abs() < 0.1
    assert uncertainty[boundary].mean() > 2 * uncertainty[x[:, 0].abs() > 0.7].mean()

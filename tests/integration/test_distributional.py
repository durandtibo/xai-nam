from __future__ import annotations

import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NAM
from xainam.tasks import Gaussian
from xainam.training import fit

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
    model = NAM(Schema.numeric(2), Gaussian(), hidden_sizes=(16, 16))
    fit(model, as_table(model, x, target), learning_rate=0.01, max_epochs=300, batch_size=2000)

    predicted_mean = model.predict(as_table(model, x))
    variance = model.task.uncertainty(model.compute_outputs(as_table(model, x)))["aleatoric"]
    assert (predicted_mean - mean).abs().mean() < 0.1
    assert (variance - std).abs().mean() < 0.1

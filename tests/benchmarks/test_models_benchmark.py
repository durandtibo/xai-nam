r"""Benchmarks for the forward pass and the training step of the models.

They exist to catch performance regressions of the computation of the
contributions. Run them explicitly with:

inv test.benchmark
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from xainam.data import Schema
from xainam.models import NAM, NBM, SPAM
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_benchmark.fixture import BenchmarkFixture

    from xainam.models import AdditiveModel

BATCH_SIZE = 256
NUM_FEATURES = 16

MODELS = [
    pytest.param(lambda: NAM(schema=Schema.numeric(NUM_FEATURES), task=Regression()), id="nam"),
    pytest.param(lambda: NBM(schema=Schema.numeric(NUM_FEATURES), task=Regression()), id="nbm"),
    pytest.param(lambda: SPAM(schema=Schema.numeric(NUM_FEATURES), task=Regression()), id="spam"),
]


def make_batch() -> torch.Tensor:
    r"""Create a seeded batch of features."""
    return torch.rand(BATCH_SIZE, NUM_FEATURES, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("make_model", MODELS)
def test_forward_benchmark(
    benchmark: BenchmarkFixture, make_model: Callable[[], AdditiveModel]
) -> None:
    torch.manual_seed(0)
    model = make_model().eval()
    features = make_batch()
    with torch.inference_mode():
        output = benchmark(model, features)
    assert output.outputs.shape == (BATCH_SIZE, 1)


@pytest.mark.parametrize("make_model", MODELS)
def test_training_step_benchmark(
    benchmark: BenchmarkFixture, make_model: Callable[[], AdditiveModel]
) -> None:
    torch.manual_seed(0)
    model = make_model().train()
    features = make_batch()
    target = features.sum(dim=1, keepdim=True)
    optimizer = torch.optim.Adam(model.parameters())

    def step() -> torch.Tensor:
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(features).outputs, target)
        loss.backward()
        optimizer.step()
        return loss

    assert benchmark(step).isfinite()

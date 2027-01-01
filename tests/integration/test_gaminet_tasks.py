r"""Test that ``train_gaminet`` trains with each task that has
residuals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NAM, AdditiveModel
from xainam.tasks import (
    Binary,
    EvidentialClassification,
    EvidentialRegression,
    Gaussian,
    InverseGamma,
    Multiclass,
    Regression,
    Task,
)
from xainam.training import train_gaminet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.penalties import BasePenalty


def _features() -> torch.Tensor:
    return torch.rand(128, 3, generator=make_generator())


def _values() -> torch.Tensor:
    x = _features()
    return x[:, :1] * x[:, 1:2] + 0.5


def _classes() -> torch.Tensor:
    return (_features()[:, :1] > 0.5).float()


# Regression test: train_gaminet rejected the distributional and evidential objectives.
@pytest.mark.parametrize(
    ("task", "target"),
    [
        (Regression(), _values()),
        (Binary(), _classes()),
        (Multiclass(2), _classes()),
        (Gaussian(), _values()),
        (InverseGamma(), _values()),
        (EvidentialRegression(), _values()),
        (EvidentialClassification(2), _classes()),
    ],
    ids=lambda value: type(value).__qualname__,
)
def test_train_gaminet_reduces_the_loss(task: Task, target: torch.Tensor) -> None:
    features = _features()
    losses: list[float] = []

    def fit(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(30):
            optimizer.zero_grad()
            output = model(features)
            value = model.task.loss(output.outputs, target).mean()
            losses.append(value.item())
            for penalty in penalties:
                value = value + penalty(model, output.contributions)
            value.backward()
            optimizer.step()

    torch.manual_seed(0)

    def build(pairs: list[tuple[int, int]]) -> NAM:
        return NAM(Schema.numeric(3), task, pairs=pairs, hidden_sizes=(8,))

    model = train_gaminet(
        build,
        as_table(Schema.numeric(features.shape[1]), features, target),
        as_table(Schema.numeric(features.shape[1]), features, target),
        fit=fit,
        max_pairs=1,
    )
    with torch.no_grad():
        assert task.loss(model.eval()(features).outputs, target).mean() < losses[0]

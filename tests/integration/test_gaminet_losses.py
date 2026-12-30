r"""Test that ``train_gaminet`` trains with each loss that has a
mean."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import make_generator
from xainam.losses import (
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    EvidentialClassificationLoss,
    EvidentialRegressionLoss,
    InverseGammaNLLLoss,
    MSELoss,
    NormalNLLLoss,
)
from xainam.models import NAM, AdditiveModel, EviNAM
from xainam.training import train_gaminet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.losses import BaseLoss
    from xainam.penalties import BasePenalty


def _features() -> torch.Tensor:
    return torch.rand(128, 3, generator=make_generator())


def _values() -> torch.Tensor:
    x = _features()
    return x[:, :1] * x[:, 1:2] + 0.5


def _classes() -> torch.Tensor:
    return torch.nn.functional.one_hot((_features()[:, 0] > 0.5).long()).float()


# Regression test: train_gaminet rejected the distributional and evidential losses.
@pytest.mark.parametrize(
    ("loss", "target"),
    [
        (MSELoss(), _values()),
        (BCEWithLogitsLoss(), _classes()),
        (CrossEntropyLoss(), _classes()),
        (NormalNLLLoss(), _values()),
        (InverseGammaNLLLoss(), _values()),
        (EvidentialRegressionLoss(), _values()),
        (EvidentialClassificationLoss(), _classes()),
    ],
    ids=lambda value: type(value).__qualname__,
)
def test_train_gaminet_reduces_the_loss(loss: BaseLoss, target: torch.Tensor) -> None:
    features = _features()
    losses: list[float] = []

    def fit(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(30):
            optimizer.zero_grad()
            output = model(features)
            value = loss(output.prediction, target)
            losses.append(value.item())
            for penalty in penalties:
                value = value + penalty(model, output.contributions)
            value.backward()
            optimizer.step()

    torch.manual_seed(0)

    def build(pairs: list[tuple[int, int]]) -> NAM:
        if isinstance(loss, EvidentialRegressionLoss):
            return EviNAM(3, pairs=pairs, hidden_sizes=(8,))
        if isinstance(loss, EvidentialClassificationLoss):
            return EviNAM(3, num_classes=2, pairs=pairs, hidden_sizes=(8,))
        num_outputs = target.shape[1] if loss.num_outputs is None else loss.num_outputs
        return NAM(3, num_outputs, pairs=pairs, hidden_sizes=(8,))

    model = train_gaminet(
        build,
        features,
        target,
        features,
        target,
        fit=fit,
        loss=loss,
        max_pairs=1,
    )
    with torch.no_grad():
        assert loss(model.eval()(features).prediction, target) < losses[0]

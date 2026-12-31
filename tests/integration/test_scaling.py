r"""Test that a model takes features in their raw units, and holds
everything that the prediction needs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import make_generator
from xainam.losses import MSELoss
from xainam.models import GPNAM, NAM, SplineNAM
from xainam.training import fit, fit_ridge, train_gaminet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.models import AdditiveModel
    from xainam.penalties import BasePenalty

SCALE = torch.tensor([100.0, 8.0])
SHIFT = torch.tensor([1000.0, -3.0])


def _features() -> torch.Tensor:
    return torch.rand(256, 2, generator=make_generator())


def _target(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :1] - 0.5).square() * 4 + x[:, 1:]


def _train(model: NAM | SplineNAM, x: torch.Tensor, y: torch.Tensor) -> float:
    history = fit(
        model,
        x,
        y,
        loss=MSELoss(),
        learning_rate=0.02,
        max_epochs=20,
        batch_size=64,
        generator=make_generator(1),
    )
    return history[-1]["train_loss"]


@pytest.mark.parametrize("model_class", [NAM, SplineNAM])
def test_training_on_affine_features_gives_the_same_predictions(
    model_class: type[NAM | SplineNAM],
) -> None:
    x = _features()
    predictions = []
    for features in (x, SCALE * x + SHIFT):
        torch.manual_seed(0)
        model = model_class(2)
        _train(model, features, _target(x))
        predictions.append(model.eval()(features).prediction.detach())
    assert objects_are_allclose(predictions[1], predictions[0], atol=1e-2)


# Regression test: a NAM trained on a feature far from [-1, 1] learned a constant.
def test_nam_learns_from_raw_features() -> None:
    torch.manual_seed(0)
    x = _features()
    assert _train(NAM(2), 100 * x + 1000, _target(x)) < 0.01


def test_fit_ridge_learns_from_raw_features() -> None:
    torch.manual_seed(0)
    x = _features()
    model = GPNAM(2, num_frequencies=20, kernel_width=0.5)
    fit_ridge(model, 100 * x + 1000, _target(x), regularization=0.1)
    assert (model(100 * x + 1000).prediction - _target(x)).abs().mean().item() < 0.02


def test_state_dict_holds_the_scaling() -> None:
    torch.manual_seed(0)
    x = 100 * _features() + 1000
    source, target = NAM(2, hidden_sizes=(8,)), NAM(2, hidden_sizes=(8,))
    source.initialize(x)
    target.load_state_dict(source.state_dict())
    assert target.initialized
    assert objects_are_allclose(target.eval()(x).prediction, source.eval()(x).prediction)


def test_train_gaminet_initializes_the_pairs() -> None:
    torch.manual_seed(0)
    x = 100 * _features() + 1000
    y = _features().prod(dim=1, keepdim=True)

    def train(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        fit(model, x, y, loss=MSELoss(), penalties=penalties, max_epochs=1)

    model = train_gaminet(
        lambda pairs: NAM(2, pairs=pairs, hidden_sizes=(8,)),
        x,
        y,
        x,
        y,
        fit=train,
        loss=MSELoss(),
        max_pairs=1,
        heredity="none",
    )
    assert objects_are_allclose(model.scaler.data_max, x.amax(dim=0))

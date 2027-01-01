r"""Test that a model takes features in their raw units, and holds
everything that the prediction needs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.explain import purify
from xainam.models import GPNAM, NAM, SplineNAM
from xainam.tasks import Regression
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
        as_table(model, x, y),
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
        model = model_class(Schema.numeric(2), Regression())
        _train(model, features, _target(x))
        predictions.append(model.eval()(features).outputs.detach())
    assert objects_are_allclose(predictions[1], predictions[0], atol=1e-2)


# Regression test: a NAM trained on a feature far from [-1, 1] learned a constant.
def test_nam_learns_from_raw_features() -> None:
    torch.manual_seed(0)
    x = _features()
    assert _train(NAM(Schema.numeric(2), Regression()), 100 * x + 1000, _target(x)) < 0.01


def test_fit_ridge_learns_from_raw_features() -> None:
    torch.manual_seed(0)
    x = _features()
    model = GPNAM(Schema.numeric(2), Regression(), num_frequencies=20, kernel_width=0.5)
    fit_ridge(model, as_table(model, 100 * x + 1000, _target(x)), regularization=0.1)
    assert (model(100 * x + 1000).outputs - _target(x)).abs().mean().item() < 0.02


def test_state_dict_holds_the_scaling() -> None:
    torch.manual_seed(0)
    x = 100 * _features() + 1000
    source, target = (
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(8,)),
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(8,)),
    )
    source.initialize(as_table(source, x))
    target.load_state_dict(source.state_dict())
    assert target.initialized
    assert objects_are_allclose(target.eval()(x).outputs, source.eval()(x).outputs)


def test_train_gaminet_initializes_the_pairs() -> None:
    torch.manual_seed(0)
    x = 100 * _features() + 1000
    y = _features().prod(dim=1, keepdim=True)

    def train(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        fit(model, as_table(model, x, y), penalties=penalties, max_epochs=1)

    model = train_gaminet(
        lambda pairs: NAM(Schema.numeric(2), Regression(), pairs=pairs, hidden_sizes=(8,)),
        as_table(Schema.numeric(x.shape[1]), x, y),
        as_table(Schema.numeric(x.shape[1]), x, y),
        fit=train,
        max_pairs=1,
        heredity="none",
    )
    assert objects_are_allclose(model.scaler.data_range, x.amax(dim=0) - x.amin(dim=0))


@pytest.mark.parametrize("device", get_available_devices())
def test_fit_recovers_the_shape_of_a_feature_with_a_large_offset(device: str) -> None:
    x = 100 * torch.rand(400, 1, generator=make_generator(), dtype=torch.float64)
    y = torch.sin(x / 15).float()

    def contributions(offset: float) -> torch.Tensor:
        torch.manual_seed(0)
        model = NAM(Schema.numeric(1), Regression(), hidden_sizes=(32, 32)).to(device)
        fit(
            model,
            as_table(model, x + offset, y),
            learning_rate=0.01,
            max_epochs=30,
            generator=make_generator(),
        )
        return model.compute_contributions(as_table(model, x + offset))

    shifted = contributions(1.7e9)
    assert objects_are_allclose(shifted, contributions(0.0), atol=1e-2)
    assert (shifted[:, 0] - y).var().item() < 0.01


@pytest.mark.parametrize("device", get_available_devices())
def test_purify_with_a_large_offset(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(8,)).to(device)
    x = 100 * _features().double()
    shifted = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(8,)).to(device)
    shifted.load_state_dict(model.state_dict())
    model.initialize(as_table(model, x))
    shifted.initialize(as_table(shifted, x + 1.7e9))
    expected = purify(model, as_table(model, x), num_bins=8).compute_contributions(
        as_table(model, x)
    )
    actual = purify(shifted, as_table(shifted, x + 1.7e9), num_bins=8).compute_contributions(
        as_table(shifted, x + 1.7e9)
    )
    assert objects_are_allclose(actual, expected, atol=1e-4)

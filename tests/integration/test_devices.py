from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.explain import (
    LaplaceApproximation,
    feature_importance,
    group_importance,
    local_contributions,
    pattern_gam,
    purify,
    shape_curves,
    shape_surfaces,
)
from xainam.interactions import interaction_strength, select_pairs
from xainam.losses import MSELoss
from xainam.metrics import auroc, concurvity, rmse
from xainam.models import NAM, Ensemble
from xainam.penalties import BasePenalty, ConcurvityPenalty, WeightDecayPenalty
from xainam.report import importance_table, model_table, pattern_table
from xainam.training import prune_terms, train_gaminet

if TYPE_CHECKING:
    from torch import nn

#################################################
#     Tests for the tools on every device     #
#################################################

DEVICES = get_available_devices()


def _data(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.rand(64, 3, generator=make_generator()) * 2 - 1
    target = features[:, :1] * features[:, 1:2] + features[:, 2:]
    return features.to(device), target.to(device)


def _model(device: str) -> tuple[NAM, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    model = NAM(3, pairs="all", hidden_sizes=(8,)).to(device).eval()
    features, target = _data(device)
    return model, features, target


@pytest.mark.parametrize("device", DEVICES)
def test_shape_curves(device: str) -> None:
    model, features, _ = _model(device)
    assert shape_curves(model, features, num_points=5)[0].y.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_local_contributions(device: str) -> None:
    model, features, _ = _model(device)
    output = local_contributions(model, features, features)
    assert output.contributions.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_switch_off(device: str) -> None:
    model, features, _ = _model(device)
    model.switch_off([0], features)
    assert model(features).contributions.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_feature_importance(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(feature_importance(model, features)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_group_importance(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(group_importance(model, features, [[0, 1], [2]])).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_pattern_gam(device: str, task: str) -> None:
    model, features, _ = _model(device)
    target = (features[:, :1] > 0).float()
    explanation = pattern_gam(model, features, target, task=task)
    assert torch.isfinite(explanation.importance).all()
    assert explanation.importance.device == features.device
    assert explanation.importance.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_purify(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(purify(model, features)(features).prediction).all()


@pytest.mark.parametrize("device", DEVICES)
def test_laplace_approximation(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(3, hidden_sizes=(8,)).to(device).eval()
    features, target = _data(device)
    laplace = LaplaceApproximation(model)
    laplace.fit(features, target)
    laplace.optimize_hyperparameters(num_steps=2)
    assert torch.isfinite(laplace.variance(features)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_interaction_screening(device: str) -> None:
    features, target = _data(device)
    pairs = [(0, 1), (0, 2)]
    strengths = interaction_strength(features, target, pairs=pairs)
    assert len(select_pairs(pairs, strengths, num_pairs=1)) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_prune_terms(device: str) -> None:
    model, features, target = _model(device)
    active = prune_terms(model, features, features, target, loss=MSELoss())
    assert set(active) <= set(range(model.num_terms))


@pytest.mark.parametrize("device", DEVICES)
def test_train_gaminet(device: str) -> None:
    features, target = _data(device)

    def fit(model: nn.Module, penalties: object) -> None:  # noqa: ARG001
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
        optimizer.zero_grad()
        MSELoss()(model(features).prediction, target).backward()
        optimizer.step()

    torch.manual_seed(0)
    model = train_gaminet(
        lambda pairs: NAM(features.shape[1], pairs=pairs, hidden_sizes=(8,)),
        features,
        target,
        features,
        target,
        fit=fit,
        loss=MSELoss(),
        max_pairs=1,
    )
    assert model(features).prediction.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_rmse(device: str) -> None:
    features, target = _data(device)
    assert torch.isfinite(rmse(features[:, :1], target))


@pytest.mark.parametrize("device", DEVICES)
def test_auroc(device: str) -> None:
    features, _ = _data(device)
    assert torch.isfinite(auroc(features[:, :1], (features[:, 1:2] > 0).float()))


@pytest.mark.parametrize("device", DEVICES)
def test_concurvity(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(concurvity(model(features).contributions)).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("penalty", [ConcurvityPenalty(1.0), WeightDecayPenalty(1.0)])
def test_penalty(device: str, penalty: BasePenalty) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(penalty(model, model(features).contributions))


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble(device: str) -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(3, hidden_sizes=(4,)) for _ in range(2)]).to(device).eval()
    features, _ = _data(device)
    assert torch.isfinite(feature_importance(ensemble, features)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_shape_surfaces(device: str) -> None:
    model, features, _ = _model(device)
    surface = shape_surfaces(model, features, num_points=5)[0]
    assert surface.z.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_report_tables(device: str) -> None:
    model, features, target = _model(device)
    assert model_table(model).row_count == 6
    assert importance_table(feature_importance(model, features), model.terms).row_count == 6
    assert pattern_table(pattern_gam(model, features, target), model.terms).row_count == 6


def _float64_model() -> tuple[NAM, torch.Tensor, torch.Tensor]:
    model, features, target = _model("cpu")
    return model.double(), features.double(), target.double()


def _float64_outputs() -> dict[str, torch.Tensor]:
    r"""Run each tool on a ``float64`` model and data."""
    model, features, target = _float64_model()
    laplace = LaplaceApproximation(model)
    laplace.fit(features, target)
    return {
        "shape_curves": shape_curves(model, features, num_points=3)[0].y,
        "shape_surfaces": shape_surfaces(model, features, num_points=3)[0].z,
        "local_contributions": local_contributions(model, features, features).contributions,
        "feature_importance": feature_importance(model, features),
        "group_importance": group_importance(model, features, [[0, 1]]),
        "pattern_gam": pattern_gam(model, features, target).pattern,
        "purify": purify(model, features)(features).prediction,
        "laplace": laplace.variance(features),
        "interaction_strength": interaction_strength(features, target),
        "concurvity": concurvity(model(features).contributions),
        "rmse": rmse(model(features).prediction, target),
    }


@pytest.mark.parametrize("name", sorted(_float64_outputs()))
def test_float64_on_request(name: str) -> None:
    assert _float64_outputs()[name].dtype == torch.float64

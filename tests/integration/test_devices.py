from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.conftest import matplotlib_available
from tests.helpers import as_table, categorical_schema, make_codes, make_generator
from xainam.data import Schema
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
from xainam.metrics import auroc, concurvity, rmse
from xainam.models import NAM, NATT, AdditiveModel, Ensemble
from xainam.penalties import BasePenalty, ConcurvityPenalty, WeightDecayPenalty
from xainam.plot import plot_shape_curves, plot_shape_surfaces
from xainam.report import importance_table, model_table, pattern_table
from xainam.tasks import Binary, Regression
from xainam.training import fit, prune_terms, train_gaminet
from xainam.utils.imports import is_matplotlib_available

if is_matplotlib_available():
    from matplotlib import pyplot as plt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.figure import Figure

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
    model = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(8,)).to(device).eval()
    features, target = _data(device)
    return model, features, target


@pytest.mark.parametrize("device", DEVICES)
def test_shape_curves(device: str) -> None:
    model, features, _ = _model(device)
    assert (
        shape_curves(model, as_table(model, features), num_points=5)[0].y.device == features.device
    )


@pytest.mark.parametrize("device", DEVICES)
def test_local_contributions(device: str) -> None:
    model, features, _ = _model(device)
    output = local_contributions(model, as_table(model, features), as_table(model, features))
    assert output.contributions.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_switch_off(device: str) -> None:
    model, features, _ = _model(device)
    model.switch_off([0], as_table(model, features))
    assert model(features).contributions.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_feature_importance(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(feature_importance(model, as_table(model, features))).all()


@pytest.mark.parametrize("device", DEVICES)
def test_group_importance(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(group_importance(model, as_table(model, features), [[0, 1], [2]])).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("task", [Regression(), Binary()], ids=repr)
def test_pattern_gam(device: str, task: Regression | Binary) -> None:
    model, features, _ = _model(device)
    model.task = task
    target = (features[:, :1] > 0).float()
    explanation = pattern_gam(model, as_table(model, features, target))
    assert torch.isfinite(explanation.importance).all()
    assert explanation.importance.device == features.device
    assert explanation.importance.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_purify(device: str) -> None:
    model, features, _ = _model(device)
    assert torch.isfinite(purify(model, as_table(model, features))(features).outputs).all()


@pytest.mark.parametrize("device", DEVICES)
def test_laplace_approximation(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(8,)).to(device).eval()
    features, target = _data(device)
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    laplace.optimize_hyperparameters(num_steps=2)
    assert torch.isfinite(laplace.variance(as_table(laplace.model, features))).all()


@pytest.mark.parametrize("device", DEVICES)
def test_interaction_screening(device: str) -> None:
    features, target = _data(device)
    pairs = [(0, 1), (0, 2)]
    strengths = interaction_strength(
        as_table(Schema.numeric(features.shape[1], nullable=True), features), target, pairs=pairs
    )
    assert len(select_pairs(pairs, strengths, num_pairs=1)) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_prune_terms(device: str) -> None:
    model, features, target = _model(device)
    active = prune_terms(model, as_table(model, features), as_table(model, features, target))
    assert set(active) <= set(range(model.num_terms))


@pytest.mark.parametrize("device", DEVICES)
def test_train_gaminet(device: str) -> None:
    features, target = _data(device)

    def fit(model: nn.Module, penalties: object) -> None:  # noqa: ARG001
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
        optimizer.zero_grad()
        nn.MSELoss()(model(features).outputs, target).backward()
        optimizer.step()

    torch.manual_seed(0)
    model = train_gaminet(
        lambda pairs: NAM(
            Schema.numeric(features.shape[1]), Regression(), pairs=pairs, hidden_sizes=(8,)
        ).to(device),
        as_table(Schema.numeric(features.shape[1]), features, target),
        as_table(Schema.numeric(features.shape[1]), features, target),
        fit=fit,
        max_pairs=1,
    )
    assert model(features).outputs.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_train_gaminet_cpu_data_and_model_on_device(device: str) -> None:
    features, target = _data("cpu")

    def fit(model: nn.Module, penalties: object) -> None:  # noqa: ARG001
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
        optimizer.zero_grad()
        nn.MSELoss()(model(features.to(device)).outputs, target.to(device)).backward()
        optimizer.step()

    torch.manual_seed(0)
    model = train_gaminet(
        lambda pairs: NAM(
            Schema.numeric(features.shape[1]), Regression(), pairs=pairs, hidden_sizes=(8,)
        ).to(device),
        as_table(Schema.numeric(features.shape[1]), features, target),
        as_table(Schema.numeric(features.shape[1]), features, target),
        fit=fit,
        max_pairs=1,
    )
    assert model.bias.device.type == torch.device(device).type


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
    ensemble = (
        Ensemble([NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)) for _ in range(2)])
        .to(device)
        .eval()
    )
    features, _ = _data(device)
    assert torch.isfinite(feature_importance(ensemble, as_table(ensemble, features))).all()


@pytest.mark.parametrize("device", DEVICES)
def test_shape_surfaces(device: str) -> None:
    model, features, _ = _model(device)
    surface = shape_surfaces(model, as_table(model, features), num_points=5)[0]
    assert surface.z.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_report_tables(device: str) -> None:
    model, features, target = _model(device)
    assert model_table(model).row_count == 6
    assert (
        importance_table(
            feature_importance(model, as_table(model, features)), model.terms
        ).row_count
        == 6
    )
    assert (
        pattern_table(pattern_gam(model, as_table(model, features, target)), model.terms).row_count
        == 6
    )


def _float64_model() -> tuple[NAM, torch.Tensor, torch.Tensor]:
    model, features, target = _model("cpu")
    return model.double(), features.double(), target.double()


def _float64_outputs() -> dict[str, torch.Tensor]:
    r"""Run each tool on a ``float64`` model and data."""
    model, features, target = _float64_model()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    return {
        "shape_curves": shape_curves(model, as_table(model, features), num_points=3)[0].y,
        "shape_surfaces": shape_surfaces(model, as_table(model, features), num_points=3)[0].z,
        "local_contributions": local_contributions(
            model, as_table(model, features), as_table(model, features)
        ).contributions,
        "feature_importance": feature_importance(model, as_table(model, features)),
        "group_importance": group_importance(model, as_table(model, features), [[0, 1]]),
        "pattern_gam": pattern_gam(model, as_table(model, features, target)).pattern,
        "purify": purify(model, as_table(model, features))(features).outputs,
        "laplace": laplace.variance(as_table(laplace.model, features)),
        "interaction_strength": interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), target
        ),
        "concurvity": concurvity(model(features).contributions),
        "rmse": rmse(model(features).outputs, target),
    }


@pytest.mark.parametrize("name", sorted(_float64_outputs()))
def test_float64_on_request(name: str) -> None:
    assert _float64_outputs()[name].dtype == torch.float64


def _model_on(device: str) -> tuple[NAM, torch.Tensor, torch.Tensor]:
    r"""Create a model on a device, with data on the CPU."""
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(8,)).to(device).eval()
    features, target = _data("cpu")
    return model, features, target


CPU_DATA_TOOLS = {
    "compute_contributions": lambda m, x, _: m.compute_contributions(as_table(m, x)),
    "compute_mean_contributions": lambda m, x, _: m.compute_mean_contributions(as_table(m, x)),
    "feature_importance": lambda m, x, _: feature_importance(m, as_table(m, x)),
    "group_importance": lambda m, x, _: group_importance(m, as_table(m, x), [[0, 1], [2]]),
    "local_contributions": lambda m, x, _: (
        local_contributions(m, as_table(m, x), as_table(m, x)).contributions
    ),
    "local_contributions_prediction": lambda m, x, _: (
        local_contributions(m, as_table(m, x), as_table(m, x)).prediction
    ),
    "pattern_gam": lambda m, x, y: pattern_gam(m, as_table(m, x, y)).pattern,
    "shape_curves": lambda m, x, _: shape_curves(m, as_table(m, x), num_points=3)[0].y,
    "shape_surfaces": lambda m, x, _: shape_surfaces(m, as_table(m, x), num_points=3)[0].z,
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CPU_DATA_TOOLS)
def test_tool_returns_on_the_device_of_the_data(device: str, name: str) -> None:
    model, features, target = _model_on(device)
    assert CPU_DATA_TOOLS[name](model, features, target).device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_purify_with_cpu_data(device: str) -> None:
    model, features, _ = _model_on(device)
    purified = purify(model, as_table(model, features))
    assert torch.isfinite(purified(features.to(device)).outputs).all()


@pytest.mark.parametrize("device", DEVICES)
def test_laplace_approximation_with_cpu_data(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(8,)).to(device).eval()
    features, target = _data("cpu")
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    assert laplace.variance(as_table(laplace.model, features)).device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_prune_terms_with_cpu_data(device: str) -> None:
    model, features, target = _model_on(device)
    active = prune_terms(model, as_table(model, features), as_table(model, features, target))
    assert set(active) <= set(range(model.num_terms))


@pytest.mark.parametrize("device", DEVICES)
def test_switch_off_with_cpu_data(device: str) -> None:
    model, features, _ = _model_on(device)
    model.switch_off([0], as_table(model, features))
    assert model.active_terms == tuple(range(1, model.num_terms))


@pytest.mark.parametrize("device", DEVICES)
def test_categorical_importance_with_cpu_data(device: str) -> None:
    torch.manual_seed(0)
    model = NATT(categorical_schema(3, {1: 2}), Regression(), embedding_dim=4).to(device)
    features, _ = _data("cpu")
    features = make_codes(model, features)
    assert model.categorical_importance(as_table(model, features)).device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_fit_then_train_gaminet_stages_with_cpu_data(device: str) -> None:
    features, target = _data("cpu")

    def fit_stage(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        model.to(device)
        fit(model, as_table(model, features, target), penalties=penalties, max_epochs=1)

    torch.manual_seed(0)
    model = train_gaminet(
        lambda pairs: NAM(Schema.numeric(3), Regression(), pairs=pairs, hidden_sizes=(8,)),
        as_table(Schema.numeric(features.shape[1]), features, target),
        as_table(Schema.numeric(features.shape[1]), features, target),
        fit=fit_stage,
        max_pairs=1,
    )
    assert model.intercept.device.type == torch.device(device).type


@matplotlib_available
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plot", [plot_shape_curves, plot_shape_surfaces])
def test_plot_with_cpu_data(device: str, plot: Callable[..., Figure]) -> None:
    model, features, _ = _model_on(device)
    figure = plot(model, as_table(model, features), num_points=3)
    assert figure.axes
    plt.close(figure)


@pytest.mark.parametrize("device", DEVICES)
def test_shape_curves_std_of_an_ensemble(device: str) -> None:
    torch.manual_seed(0)
    ensemble = Ensemble(
        [NAM(Schema.numeric(3), Regression(), hidden_sizes=(8,)) for _ in range(2)]
    ).to(device)
    features, _ = _data(device)
    curve = shape_curves(
        ensemble, as_table(ensemble, features), num_points=4, samples=ensemble.member_contributions
    )[0]
    assert curve.std is not None
    assert curve.std.shape == (4, 1)
    assert curve.std.device == features.device


@pytest.mark.parametrize("device", DEVICES)
def test_shape_curves_std_of_the_laplace_approximation(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(8,)).to(device)
    features, target = _data(device)
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    samples = partial(laplace.sample_contributions, num_samples=3)
    curve = shape_curves(model, as_table(model, features), num_points=4, samples=samples)[0]
    assert curve.std is not None
    assert curve.std.shape == (4, 1)
    assert curve.std.device == features.device

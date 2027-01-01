from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.explain import feature_importance, local_contributions, shape_curves
from xainam.models import NAM, Ensemble
from xainam.penalties import GroupLassoPenalty
from xainam.tasks import Regression
from xainam.training import prune_terms


def _data() -> torch.Tensor:
    return torch.rand(64, 3, generator=make_generator()) * 2 - 1


def _train(model: NAM, data: torch.Tensor) -> None:
    r"""Take a few gradient steps towards a shifted target."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(5):
        optimizer.zero_grad()
        (model(data).outputs - 3.0).square().mean().backward()
        optimizer.step()


########################################################
#     Tests for explanations after further training    #
########################################################


# Regression test: the explanations used the centering stored before the training.
def test_local_contributions_are_centered_after_further_training() -> None:
    torch.manual_seed(0)
    model, data = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)), _data()
    local_contributions(model, as_table(model, data), as_table(model, data))
    _train(model, data)
    mean = local_contributions(
        model, as_table(model, data), as_table(model, data)
    ).contributions.mean(dim=0)
    assert objects_are_allclose(mean, torch.zeros_like(mean), atol=1e-5)


def test_feature_importance_ignores_the_history_of_the_explanations() -> None:
    torch.manual_seed(0)
    model, data = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)), _data()
    other = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,))
    other.load_state_dict(model.state_dict())
    feature_importance(model, as_table(model, data))
    _train(model, data)
    _train(other, data)
    assert objects_are_allclose(
        feature_importance(model, as_table(model, data)),
        feature_importance(other, as_table(other, data)),
    )


def test_shape_curves_are_centered_after_further_training() -> None:
    torch.manual_seed(0)
    model, data = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)), _data()
    shape_curves(model, as_table(model, data))
    _train(model, data)
    curve = shape_curves(model, as_table(model, data), num_points=5)[0]
    model.eval()
    inputs = torch.zeros(5, 3)
    inputs[:, 0] = curve.x
    expected = model(inputs).contributions[:, 0] - model(data).contributions[:, 0].mean(dim=0)
    assert objects_are_allclose(curve.y, expected.detach(), atol=1e-6)


@pytest.mark.parametrize("tolerance", [0.0, 10.0])
def test_prune_terms_keeps_the_mean_prediction(tolerance: float) -> None:
    torch.manual_seed(0)
    model, data = (
        NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)).eval(),
        _data(),
    )
    before = model(data).outputs.mean().detach()
    prune_terms(
        model, as_table(model, data), as_table(model, data, data[:, :1]), tolerance=tolerance
    )
    assert objects_are_allclose(model(data).outputs.mean().detach(), before, atol=1e-5)


# Regression test: the pruning and the group lasso failed on an ensemble with an AttributeError.
def test_ensemble_can_be_pruned_and_penalized() -> None:
    torch.manual_seed(0)
    data = _data()
    ensemble = Ensemble([NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)) for _ in range(2)])
    penalty = GroupLassoPenalty(weight=1.0)
    assert penalty(ensemble, ensemble(data).contributions) > 0
    prune_terms(ensemble, as_table(ensemble, data), as_table(ensemble, data, data[:, :1]))
    assert ensemble(data).outputs.shape == (64, 1)

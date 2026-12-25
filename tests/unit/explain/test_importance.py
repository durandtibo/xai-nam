from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.explain import feature_importance
from xainam.models import NAM, BaseAdditiveModel
from xainam.training import Ensemble

########################################
#     Tests for feature_importance     #
########################################


class _Identity(BaseAdditiveModel):
    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def _data() -> torch.Tensor:
    return torch.tensor([[-1.0, 0.0], [1.0, 6.0]])


def test_feature_importance() -> None:
    model = _Identity(2, [(0,), (1,)])
    model.center(_data())
    assert objects_are_equal(feature_importance(model, _data()), torch.tensor([[1.0], [3.0]]))


def test_feature_importance_of_an_inactive_term_is_zero() -> None:
    model = _Identity(2, [(0,), (1,)])
    model.center(_data())
    model.set_active_terms([1])
    assert objects_are_equal(feature_importance(model, _data()), torch.tensor([[0.0], [3.0]]))


def test_feature_importance_without_sample() -> None:
    model = _Identity(2, [(0,), (1,)])
    model.center(_data())
    with pytest.raises(ValueError, match=r"Expected data of shape"):
        feature_importance(model, torch.zeros(0, 2))


@pytest.mark.parametrize("training", [True, False])
def test_feature_importance_restores_the_mode(training: bool) -> None:
    model = NAM(2, hidden_sizes=(4,)).train(training)
    model.center(_data())
    feature_importance(model, _data())
    assert model.training is training


def test_feature_importance_keeps_the_members_in_eval_mode() -> None:
    torch.manual_seed(0)
    members = [NAM(2, hidden_sizes=(4,)).eval() for _ in range(2)]
    ensemble = Ensemble(members)
    ensemble.center(_data())
    feature_importance(ensemble, _data())
    assert not members[0].training
    assert not members[1].training


def test_feature_importance_not_centered() -> None:
    with pytest.raises(RuntimeError, match=r"not centered"):
        feature_importance(NAM(2), _data())

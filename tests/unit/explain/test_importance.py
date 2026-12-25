from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.explain import feature_importance, group_importance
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


######################################
#     Tests for group_importance     #
######################################


class _FirstOnly(BaseAdditiveModel):
    r"""A model without any term for its second feature."""

    def __init__(self) -> None:
        super().__init__(2, [(0,)])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input[:, :1].unsqueeze(-1)


class _Pair(BaseAdditiveModel):
    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,), (0, 1)])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.cat([input, input.prod(dim=1, keepdim=True)], dim=1).unsqueeze(-1)


def _centered_identity() -> _Identity:
    model = _Identity(2, [(0,), (1,)])
    model.center(_data())
    return model


def test_group_importance_sums_the_contributions() -> None:
    output = group_importance(_centered_identity(), _data(), [[0, 1], [1], [0]])
    assert objects_are_equal(output, torch.tensor([[4.0], [3.0], [1.0]]))


def test_group_importance_of_opposite_terms_is_zero() -> None:
    model = _Identity(2, [(0,), (1,)])
    data = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    model.center(data)
    assert objects_are_equal(group_importance(model, data, [[0, 1]]), torch.tensor([[0.0]]))


def test_group_importance_includes_the_pairs_inside_the_group() -> None:
    model = _Pair()
    data = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    model.center(data)
    # The centered contributions are x0, x1 and x0 x1: their sums are -1, 3, -1 and -1.
    output = group_importance(model, data, [[1, 0], [0]])
    assert objects_are_equal(output, torch.tensor([[1.5], [1.0]]))


def test_group_importance_group_without_term() -> None:
    model = _FirstOnly()
    model.center(_data())
    assert objects_are_equal(group_importance(model, _data(), [[1]]), torch.tensor([[0.0]]))


def test_group_importance_ensemble() -> None:
    ensemble = Ensemble([_centered_identity(), _centered_identity()])
    assert objects_are_equal(group_importance(ensemble, _data(), [[0, 1]]), torch.tensor([[4.0]]))


@pytest.mark.parametrize("training", [True, False])
def test_group_importance_restores_the_mode(training: bool) -> None:
    model = _centered_identity().train(training)
    group_importance(model, _data(), [[0]])
    assert model.training is training


def test_group_importance_not_centered() -> None:
    with pytest.raises(RuntimeError, match=r"not centered"):
        group_importance(_Identity(2, [(0,), (1,)]), _data(), [[0]])


def test_group_importance_without_group() -> None:
    with pytest.raises(ValueError, match=r"at least one group"):
        group_importance(_centered_identity(), _data(), [])


@pytest.mark.parametrize("group", [[], [0, 0]])
def test_group_importance_invalid_group(group: list[int]) -> None:
    with pytest.raises(ValueError, match=r"A group needs distinct features"):
        group_importance(_centered_identity(), _data(), [group])


@pytest.mark.parametrize("index", [-1, 2])
def test_group_importance_feature_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        group_importance(_centered_identity(), _data(), [[index]])


def test_group_importance_feature_not_an_integer() -> None:
    groups: list = [[0.5]]
    with pytest.raises(TypeError, match=r"feature index"):
        group_importance(_centered_identity(), _data(), groups)

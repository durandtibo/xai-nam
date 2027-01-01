from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import ComputedModel, make_generator, make_missing_data, make_missing_model
from xainam.data import Schema
from xainam.explain import feature_importance, group_importance
from xainam.explain.importance import _mean_absolute_deviation
from xainam.models import NAM, Ensemble
from xainam.tasks import Regression

########################################
#     Tests for feature_importance     #
########################################


class _Identity(ComputedModel):
    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def _data() -> torch.Tensor:
    return torch.tensor([[-1.0, 0.0], [1.0, 6.0]])


def test_feature_importance() -> None:
    model = _Identity(2, [(0,), (1,)])
    assert objects_are_equal(feature_importance(model, _data()), torch.tensor([[1.0], [3.0]]))


def test_feature_importance_of_an_inactive_term_is_zero() -> None:
    model = _Identity(2, [(0,), (1,)])
    model.switch_off([0], _data())
    assert objects_are_equal(feature_importance(model, _data()), torch.tensor([[0.0], [3.0]]))


def test_feature_importance_without_sample() -> None:
    model = _Identity(2, [(0,), (1,)])
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        feature_importance(model, torch.zeros(0, 2))


@pytest.mark.parametrize("training", [True, False])
def test_feature_importance_restores_the_mode(training: bool) -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).train(training)
    feature_importance(model, _data())
    assert model.training is training


def test_feature_importance_keeps_the_members_in_eval_mode() -> None:
    torch.manual_seed(0)
    members = [NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).eval() for _ in range(2)]
    ensemble = Ensemble(members)
    feature_importance(ensemble, _data())
    assert not members[0].training
    assert not members[1].training


######################################
#     Tests for group_importance     #
######################################


class _FirstOnly(ComputedModel):
    r"""A model without any term for its second feature."""

    def __init__(self) -> None:
        super().__init__(2, [(0,)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input[:, :1].unsqueeze(-1)


class _Pair(ComputedModel):
    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,), (0, 1)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.cat([input, input.prod(dim=1, keepdim=True)], dim=1).unsqueeze(-1)


def _centered_identity() -> _Identity:
    return _Identity(2, [(0,), (1,)])


def test_group_importance_sums_the_contributions() -> None:
    output = group_importance(_centered_identity(), _data(), [[0, 1], [1], [0]])
    assert objects_are_equal(output, torch.tensor([[4.0], [3.0], [1.0]]))


def test_group_importance_of_opposite_terms_is_zero() -> None:
    model = _Identity(2, [(0,), (1,)])
    data = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    assert objects_are_equal(group_importance(model, data, [[0, 1]]), torch.tensor([[0.0]]))


def test_group_importance_includes_the_pairs_inside_the_group() -> None:
    model = _Pair()
    data = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    # The centered contributions are x0, x1 and x0 x1: their sums are -1, 3, -1 and -1.
    output = group_importance(model, data, [[1, 0], [0]])
    assert objects_are_equal(output, torch.tensor([[1.5], [1.0]]))


def test_group_importance_group_without_term() -> None:
    model = _FirstOnly()
    assert objects_are_equal(group_importance(model, _data(), [[1]]), torch.tensor([[0.0]]))


def test_group_importance_ensemble() -> None:
    ensemble = Ensemble([_centered_identity(), _centered_identity()])
    assert objects_are_equal(group_importance(ensemble, _data(), [[0, 1]]), torch.tensor([[4.0]]))


@pytest.mark.parametrize("training", [True, False])
def test_group_importance_restores_the_mode(training: bool) -> None:
    model = _centered_identity().train(training)
    group_importance(model, _data(), [[0]])
    assert model.training is training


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


##############################################
#     Tests for _mean_absolute_deviation     #
##############################################


def test_mean_absolute_deviation() -> None:
    output = _mean_absolute_deviation(
        _centered_identity(), _data(), lambda centered: centered, batch_size=1, missing=None
    )
    assert objects_are_equal(output, torch.tensor([[1.0], [3.0]]))


def test_mean_absolute_deviation_combines_the_terms() -> None:
    output = _mean_absolute_deviation(
        _centered_identity(),
        _data(),
        lambda centered: centered.sum(dim=1, keepdim=True),
        batch_size=4,
        missing=None,
    )
    assert objects_are_equal(output, torch.tensor([[4.0]]))


def test_mean_absolute_deviation_evaluates_at_most_batch_size_rows() -> None:
    model = _centered_identity()
    with patch.object(model, "compute_contributions", wraps=model.compute_contributions) as compute:
        _mean_absolute_deviation(
            model, torch.zeros(5, 2), lambda centered: centered, batch_size=2, missing=None
        )
    assert [len(c.args[0]) for c in compute.call_args_list] == [2, 2, 1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_mean_absolute_deviation_keeps_the_dtype(dtype: torch.dtype) -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).to(dtype)
    output = _mean_absolute_deviation(
        model, _data().to(dtype), lambda centered: centered, batch_size=1, missing=None
    )
    assert output.dtype == dtype


#################################################
#     Tests for the masks of missing values     #
#################################################


def test_feature_importance_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    contributions = model(x, missing=missing).contributions.detach()
    assert objects_are_allclose(
        feature_importance(model, x, missing=missing),
        (contributions - contributions.mean(dim=0)).abs().mean(dim=0),
    )


def test_feature_importance_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        feature_importance(model, x, missing=torch.zeros(8, 2, dtype=torch.bool))


def test_feature_importance_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        feature_importance(model, x, missing=torch.ones(8, 2, dtype=torch.bool))


def test_group_importance_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    total = model(x, missing=missing).contributions.detach().sum(dim=1)
    assert objects_are_allclose(
        group_importance(model, x, [[0, 1]], missing=missing),
        (total - total.mean(dim=0)).abs().mean(dim=0, keepdim=True),
    )


def test_group_importance_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        group_importance(model, x, [[0, 1]], missing=torch.zeros(8, 2, dtype=torch.bool))


def test_group_importance_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        group_importance(model, x, [[0, 1]], missing=torch.ones(8, 2, dtype=torch.bool))


def test_feature_importance_nan_without_mask() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        feature_importance(make_missing_model(), x)

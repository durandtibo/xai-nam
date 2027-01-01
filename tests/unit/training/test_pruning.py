from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import ComputedModel, as_table, make_missing_data, make_missing_model
from xainam.data import Schema
from xainam.models import NAM
from xainam.tasks import EvidentialRegression
from xainam.training import prune_terms


class _Weighted(ComputedModel):
    r"""Contribution of a term: its feature multiplied by a fixed
    weight."""

    def __init__(self, weights: list[float]) -> None:
        super().__init__(len(weights), [(i,) for i in range(len(weights))])
        self.register_buffer("coefficients", torch.tensor(weights))
        self.coefficients: torch.Tensor

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return (input * self.coefficients).unsqueeze(-1)


def _data() -> torch.Tensor:
    # The features are orthogonal and have a zero mean.
    return torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])


def _model(weights: list[float]) -> _Weighted:
    return _Weighted(weights)


def _target(weights: list[float]) -> torch.Tensor:
    return (_data() * torch.tensor(weights)).sum(dim=1, keepdim=True)


#################################
#     Tests for prune_terms     #
#################################


@pytest.mark.parametrize(
    ("target", "expected"),
    [([1.0, 2.0, 3.0], (0, 1, 2)), ([0.0, 2.0, 3.0], (1, 2)), ([0.0, 0.0, 3.0], (2,))],
)
def test_prune_terms_keeps_the_useful_terms(target: list[float], expected: tuple[int, ...]) -> None:
    model = _model([1.0, 2.0, 3.0])
    result = prune_terms(model, as_table(model, _data()), as_table(model, _data(), _target(target)))
    assert result == expected
    assert model.active_terms == expected


def test_prune_terms_keeps_nothing_if_nothing_helps() -> None:
    model = _model([1.0, 2.0, 3.0])
    assert (
        prune_terms(
            model, as_table(model, _data()), as_table(model, _data(), _target([0.0, 0.0, 0.0]))
        )
        == ()
    )


@pytest.mark.parametrize(("tolerance", "expected"), [(0.01, (0, 1)), (4.01, (1,)), (100.0, ())])
def test_prune_terms_tolerance(tolerance: float, expected: tuple[int, ...]) -> None:
    data = _data()[:, :2]
    # The target has noise, so the lowest loss is not zero: the losses are 5.25, 1.25 and 0.25.
    target = (data * torch.tensor([1.0, 2.0])).sum(dim=1, keepdim=True)
    target = target + (data[:, :1] * data[:, 1:]) * 0.5
    model = _Weighted([1.0, 2.0])
    assert (
        prune_terms(
            model, as_table(model, data), as_table(model, data, target), tolerance=tolerance
        )
        == expected
    )


def test_prune_terms_only_changes_the_candidates() -> None:
    model = _model([1.0, 2.0, 3.0])
    result = prune_terms(
        model,
        as_table(model, _data()),
        as_table(model, _data(), _target([0.0, 0.0, 0.0])),
        candidates=[1, 2],
    )
    assert result == (0,)


def test_prune_terms_ignores_duplicate_candidates() -> None:
    # Counted twice, the contributions would double the predictions and the terms would be pruned.
    result = prune_terms(
        _model([1.0, 2.0, 3.0]),
        as_table(_model([1.0, 2.0, 3.0]), _data()),
        as_table(_model([1.0, 2.0, 3.0]), _data(), _target([1.0, 2.0, 3.0])),
        candidates=[0, 0, 1, 1, 2, 2],
    )
    assert result == (0, 1, 2)


def test_prune_terms_keeps_an_inactive_candidate_inactive() -> None:
    model = _model([1.0, 2.0, 3.0])
    model.switch_off([2], as_table(model, _data()))
    result = prune_terms(
        model,
        as_table(model, _data()),
        as_table(model, _data(), _target([1.0, 2.0, 3.0])),
        candidates=[1, 2],
    )
    assert result == (0, 1)


@pytest.mark.parametrize("training", [True, False])
def test_prune_terms_restores_the_mode(training: bool) -> None:
    model = _model([1.0, 2.0, 3.0]).train(training)
    prune_terms(model, as_table(model, _data()), as_table(model, _data(), _target([1.0, 2.0, 3.0])))
    assert model.training is training


def test_prune_terms_restores_the_mode_of_each_submodule() -> None:
    model = _model([1.0, 2.0, 3.0])
    model.term_dropout.eval()
    prune_terms(model, as_table(model, _data()), as_table(model, _data(), _target([1.0, 2.0, 3.0])))
    assert model.training
    assert not model.term_dropout.training


def test_prune_terms_restores_the_mode_after_an_error() -> None:
    model = _model([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match=r"number of features"):
        prune_terms(
            model, as_table(model, _data()), as_table(model, torch.zeros(4, 2), _data()[:, :1])
        )
    assert model.training


def test_prune_terms_does_not_change_the_bias() -> None:
    model = _model([1.0, 2.0, 3.0])
    prune_terms(model, as_table(model, _data()), as_table(model, _data(), _target([0.0, 0.0, 0.0])))
    assert objects_are_equal(model.bias.detach(), torch.zeros(1))


@pytest.mark.parametrize("index", [-1, 3])
def test_prune_terms_candidate_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"candidates"):
        prune_terms(
            _model([1.0, 1.0, 1.0]),
            as_table(_model([1.0, 1.0, 1.0]), _data()),
            as_table(_model([1.0, 1.0, 1.0]), _data(), _data()[:, :1]),
            candidates=[index],
        )


def test_prune_terms_candidate_not_integer() -> None:
    candidates: Any = [0.5]
    with pytest.raises(TypeError, match=r"candidates"):
        prune_terms(
            _model([1.0, 1.0, 1.0]),
            as_table(_model([1.0, 1.0, 1.0]), _data()),
            as_table(_model([1.0, 1.0, 1.0]), _data(), _data()[:, :1]),
            candidates=candidates,
        )


@pytest.mark.parametrize("tolerance", [-0.1, float("nan")])
def test_prune_terms_invalid_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError, match=r"tolerance"):
        prune_terms(
            _model([1.0, 1.0, 1.0]),
            as_table(_model([1.0, 1.0, 1.0]), _data()),
            as_table(_model([1.0, 1.0, 1.0]), _data(), _data()[:, :1]),
            tolerance=tolerance,
        )


def test_prune_terms_one_training_row() -> None:
    model = _model([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"Expected at least 2 rows in train"):
        prune_terms(
            model, as_table(model, torch.zeros(1, 3)), as_table(model, _data(), _data()[:, :1])
        )


def test_prune_terms_without_validation_sample() -> None:
    model = _model([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"the validation loss"):
        prune_terms(model, as_table(model, _data()), as_table(model, _data()[:0], _data()[:0, :1]))
    assert model.active_terms == (0, 1, 2)


def test_prune_terms_non_finite_validation_loss() -> None:
    model = _model([1.0, 1.0, 1.0])
    # The square of the error overflows.
    with pytest.raises(ValueError, match=r"the validation loss"):
        prune_terms(
            model, as_table(model, _data()), as_table(model, _data(), torch.full((4, 1), 1e30))
        )
    assert model.active_terms == (0, 1, 2)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_prune_terms_non_finite_target(value: float) -> None:
    model = _model([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        prune_terms(
            model, as_table(model, _data()), as_table(model, _data(), torch.full((4, 1), value))
        )
    assert model.active_terms == (0, 1, 2)


def test_prune_terms_wrong_target_shape() -> None:
    with pytest.raises(ValueError, match=r"target.ndim"):
        prune_terms(
            _model([1.0, 1.0, 1.0]),
            as_table(_model([1.0, 1.0, 1.0]), _data()),
            as_table(_model([1.0, 1.0, 1.0]), _data(), torch.zeros(4)),
        )


def test_prune_terms_uses_the_intercept() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,)).eval()
    features = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
    # The targets are the predicted means without terms, so no term is kept.
    target = model.intercept.detach()[:1].expand(20, 1)
    assert prune_terms(model, as_table(model, features), as_table(model, features, target)) == ()


########################################
#     Tests for the missing values     #
########################################


def test_prune_terms_with_missing_values() -> None:
    x, _ = make_missing_data()
    target = torch.ones(8, 1)
    active = prune_terms(
        make_missing_model(),
        as_table(make_missing_model(), x),
        as_table(make_missing_model(), x, target),
    )
    assert active == prune_terms(
        make_missing_model(),
        as_table(make_missing_model(), x),
        as_table(make_missing_model(), x, target),
        batch_size=3,
    )


##################################
#     Tests for the weights      #
##################################


def test_prune_terms_ignores_the_rows_of_weight_zero() -> None:
    model = _model([1.0, 2.0, 3.0])
    features = torch.cat([_data(), _data()])
    target = torch.cat([_target([1.0, 2.0, 3.0]), torch.zeros(4, 1)])
    weight = torch.cat([torch.ones(4), torch.zeros(4)])
    prune_terms(model, as_table(model, _data()), as_table(model, features, target, weight))
    assert model.active_terms == (0, 1, 2)

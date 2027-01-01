from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from xainam.data import Schema
from xainam.models import AdditiveModel, FeatureTerms
from xainam.penalties import GaussianPriorPenalty
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


class _Terms(AdditiveModel):
    r"""A model with two terms: the first one owns two rows, the second
    one owns one row."""

    def __init__(self) -> None:
        block = FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1, hidden_sizes=(4,)))
        super().__init__(Schema.numeric(2), [block], Regression())
        self.matrix = nn.Parameter(torch.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 0.0]]))

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.matrix, torch.tensor([0, 0, 1]))]


CONTRIBUTIONS = torch.zeros(1, 2, 1)

##########################################
#     Tests for GaussianPriorPenalty     #
##########################################


def test_gaussian_prior_value_with_one_precision() -> None:
    # 2 * (10 + 9) / 2, multiplied by the weight.
    penalty = GaussianPriorPenalty(0.5, precision=2.0)
    assert objects_are_equal(penalty(_Terms(), CONTRIBUTIONS), torch.tensor(9.5))


def test_gaussian_prior_value_with_one_precision_per_term() -> None:
    # (1 * 10 + 4 * 9) / 2
    penalty = GaussianPriorPenalty(1.0, precision=torch.tensor([1.0, 4.0]))
    assert objects_are_equal(penalty(_Terms(), CONTRIBUTIONS), torch.tensor(23.0))


def test_gaussian_prior_gradient() -> None:
    model = _Terms()
    GaussianPriorPenalty(1.0, precision=torch.tensor([1.0, 4.0]))(model, CONTRIBUTIONS).backward()
    assert objects_are_equal(model.matrix.grad, torch.tensor([[1.0, 2.0], [2.0, 1.0], [12.0, 0.0]]))


def test_gaussian_prior_repr() -> None:
    assert repr(GaussianPriorPenalty(0.5)) == "GaussianPriorPenalty(weight=0.5)"


def test_gaussian_prior_set_precision() -> None:
    penalty = GaussianPriorPenalty(1.0)
    penalty.set_precision(torch.tensor([1.0, 4.0], dtype=torch.float64))
    assert objects_are_equal(penalty.precision, torch.tensor([1.0, 4.0]))


def test_gaussian_prior_set_precision_copies_the_tensor() -> None:
    precision = torch.tensor([1.0, 4.0])
    penalty = GaussianPriorPenalty(1.0, precision=precision)
    precision.fill_(0.0)
    assert objects_are_equal(penalty.precision, torch.tensor([1.0, 4.0]))


def test_gaussian_prior_state_dict_has_the_precision() -> None:
    penalty = GaussianPriorPenalty(1.0, precision=3.0)
    assert objects_are_equal(penalty.state_dict()["precision"], torch.tensor(3.0))


@pytest.mark.parametrize("precision", [-1.0, float("inf"), torch.tensor([1.0, float("nan")])])
def test_gaussian_prior_incorrect_precision(precision: Any) -> None:
    with pytest.raises(ValueError, match=r"precision"):
        GaussianPriorPenalty(1.0, precision=precision)


def test_gaussian_prior_precision_with_two_dimensions() -> None:
    with pytest.raises(ValueError, match=r"Expected a precision of shape"):
        GaussianPriorPenalty(1.0, precision=torch.ones(2, 1))


def test_gaussian_prior_incorrect_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        GaussianPriorPenalty(-1.0)


def test_gaussian_prior_wrong_number_of_precisions() -> None:
    with pytest.raises(ValueError, match=r"Expected 2 precisions but received 3"):
        GaussianPriorPenalty(1.0, precision=torch.ones(3))(_Terms(), CONTRIBUTIONS)


@pytest.mark.parametrize("device", get_available_devices())
def test_gaussian_prior_device(device: str) -> None:
    penalty = GaussianPriorPenalty(1.0).to(device)
    value = penalty(_Terms().to(device), CONTRIBUTIONS.to(device))
    assert value.shape == ()
    assert value.device == torch.device(device)


def test_gaussian_prior_penalty_without_weight() -> None:
    kwargs: dict[str, Any] = {}
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'weight'"):
        GaussianPriorPenalty(**kwargs)


def test_gaussian_prior_model_that_is_not_additive() -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        GaussianPriorPenalty(1.0)(nn.Linear(2, 1), CONTRIBUTIONS)

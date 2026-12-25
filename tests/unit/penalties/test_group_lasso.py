from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from xainam.penalties import GroupLassoPenalty
from xainam.penalties.group_lasso import _get_term_parameters, _term_squared_norms


class _Terms(nn.Module):
    r"""A model with two terms: the first one owns a matrix of two rows,
    both own one row of a vector."""

    def __init__(self) -> None:
        super().__init__()
        self.terms = ((0,), (1,))
        self.matrix = nn.Parameter(torch.tensor([[1.0, 2.0], [2.0, 4.0]]))
        self.vector = nn.Parameter(torch.tensor([0.0, 3.0]))

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.matrix, torch.tensor([0, 0])), (self.vector, torch.tensor([0, 1]))]


CONTRIBUTIONS = torch.zeros(1, 2, 1)

#######################################
#     Tests for GroupLassoPenalty     #
#######################################


def test_group_lasso_value() -> None:
    # The norms are sqrt(1 + 4 + 4 + 16 + 0) = 5 and 3.
    assert objects_are_equal(GroupLassoPenalty(0.5)(_Terms(), CONTRIBUTIONS), torch.tensor(4.0))


def test_group_lasso_gradient() -> None:
    model = _Terms()
    GroupLassoPenalty()(model, CONTRIBUTIONS).backward()
    assert objects_are_allclose(model.matrix.grad, torch.tensor([[0.2, 0.4], [0.4, 0.8]]))
    assert objects_are_allclose(model.vector.grad, torch.tensor([0.0, 1.0]))


def test_group_lasso_gradient_of_a_zero_term_is_zero() -> None:
    model = _Terms()
    with torch.no_grad():
        model.matrix.zero_()
    GroupLassoPenalty()(model, CONTRIBUTIONS).backward()
    assert objects_are_equal(model.matrix.grad, torch.zeros(2, 2))


def test_group_lasso_proximal_has_no_gradient() -> None:
    value = GroupLassoPenalty(method="proximal")(_Terms(), CONTRIBUTIONS)
    assert value.item() == 8.0
    assert not value.requires_grad


def test_group_lasso_ignores_frozen_parameters() -> None:
    model = _Terms()
    model.matrix.requires_grad_(False)
    assert objects_are_equal(GroupLassoPenalty()(model, CONTRIBUTIONS), torch.tensor(3.0))


def test_group_lasso_without_trainable_parameter() -> None:
    model = _Terms().requires_grad_(False)
    assert objects_are_equal(GroupLassoPenalty()(model, CONTRIBUTIONS), torch.tensor(0.0))


def test_group_lasso_repr() -> None:
    assert repr(GroupLassoPenalty(0.5, method="proximal")) == (
        "GroupLassoPenalty(weight=0.5, method='proximal')"
    )


def test_group_lasso_unknown_method() -> None:
    with pytest.raises(ValueError, match=r"method"):
        GroupLassoPenalty(method="newton")


###################################
#     Tests for proximal_step     #
###################################


def test_proximal_step_shrinks_and_zeros_terms() -> None:
    model = _Terms()
    # The threshold is 4: the first norm (5) shrinks by 1 / 5, the second one (3) becomes 0.
    GroupLassoPenalty(2.0, method="proximal").proximal_step(model, step_size=2.0)
    assert objects_are_allclose(model.matrix.detach(), torch.tensor([[0.2, 0.4], [0.4, 0.8]]))
    assert objects_are_allclose(model.vector.detach(), torch.tensor([0.0, 0.0]))


def test_proximal_step_keeps_a_zero_term() -> None:
    model = _Terms()
    with torch.no_grad():
        model.matrix.zero_()
    GroupLassoPenalty(method="proximal").proximal_step(model, step_size=1.0)
    assert objects_are_equal(model.matrix.detach(), torch.zeros(2, 2))


def test_proximal_step_does_not_change_frozen_parameters() -> None:
    model = _Terms()
    model.matrix.requires_grad_(False)
    GroupLassoPenalty(100.0, method="proximal").proximal_step(model, step_size=1.0)
    assert objects_are_equal(model.matrix.detach(), torch.tensor([[1.0, 2.0], [2.0, 4.0]]))


def test_proximal_step_does_nothing_with_subgradient() -> None:
    model = _Terms()
    GroupLassoPenalty(100.0).proximal_step(model, step_size=1.0)
    assert objects_are_equal(model.vector.detach(), torch.tensor([0.0, 3.0]))


def test_proximal_step_negative_step_size() -> None:
    with pytest.raises(ValueError, match=r"step_size"):
        GroupLassoPenalty(method="proximal").proximal_step(_Terms(), step_size=-1.0)


#########################################
#     Tests for _term_squared_norms     #
#########################################


def test_term_squared_norms() -> None:
    assert objects_are_equal(_term_squared_norms(_Terms(), 2).detach(), torch.tensor([25.0, 9.0]))


def test_term_squared_norms_model_without_term_parameters() -> None:
    model: Any = nn.Linear(1, 1)
    with pytest.raises(AttributeError, match=r"term_parameters"):
        _term_squared_norms(model, 1)


##########################################
#     Tests for _get_term_parameters     #
##########################################


def test_get_term_parameters() -> None:
    model = _Terms()
    groups = _get_term_parameters(model)
    assert len(groups) == 2
    assert groups[0][0] is model.matrix
    assert groups[1][0] is model.vector


def test_get_term_parameters_with_missing_values() -> None:
    model = _Terms()
    model.missing_values = nn.Parameter(torch.zeros(2, 1))
    parameter, index = _get_term_parameters(model)[2]
    assert parameter is model.missing_values
    assert objects_are_equal(index, torch.tensor([0, 1]))

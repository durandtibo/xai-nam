from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.data import Schema
from xainam.models import NAM
from xainam.penalties import MarginalClarityPenalty
from xainam.tasks import Regression

############################################
#     Tests for MarginalClarityPenalty     #
############################################


def test_marginal_clarity_penalty_equals_the_sum_over_parents() -> None:
    model = NAM(Schema.numeric(3), Regression(), pairs=[(0, 2)], hidden_sizes=(4,))
    contributions = torch.randn(10, 4, 2, generator=make_generator())
    centered = contributions - contributions.mean(dim=0)
    expected = sum(
        (centered[:, main, output] * centered[:, 3, output]).mean().abs()
        for main in (0, 2)
        for output in range(2)
    )
    assert objects_are_allclose(MarginalClarityPenalty(0.5)(model, contributions), 0.5 * expected)


def test_marginal_clarity_penalty_is_zero_for_orthogonal_terms() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    contributions = torch.tensor(
        [
            [[1.0], [1.0], [1.0]],
            [[1.0], [-1.0], [-1.0]],
            [[-1.0], [1.0], [-1.0]],
            [[-1.0], [-1.0], [1.0]],
        ]
    )
    assert objects_are_equal(MarginalClarityPenalty()(model, contributions), torch.tensor(0.0))


def test_marginal_clarity_penalty_ignores_a_shift_of_the_terms() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    contributions = torch.randn(10, 3, 1, generator=make_generator())
    penalty = MarginalClarityPenalty()
    assert objects_are_allclose(
        penalty(model, contributions + 3.0), penalty(model, contributions), atol=1e-5
    )


@pytest.mark.parametrize(
    "model",
    [
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)),
        NAM(Schema.numeric(2), Regression(), pairs=[], hidden_sizes=(4,)),
    ],
)
def test_marginal_clarity_penalty_without_pair(model: NAM) -> None:
    contributions = torch.ones(3, 2, 1)
    assert objects_are_equal(MarginalClarityPenalty()(model, contributions), torch.tensor(0.0))


def test_marginal_clarity_penalty_without_parent_term() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.terms = ((0, 1),)
    assert objects_are_equal(
        MarginalClarityPenalty()(model, torch.ones(3, 1, 1)), torch.tensor(0.0)
    )


def test_marginal_clarity_penalty_has_gradient() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    contributions = torch.randn(10, 3, 1, generator=make_generator()).requires_grad_()
    (gradient,) = torch.autograd.grad(MarginalClarityPenalty()(model, contributions), contributions)
    assert gradient.abs().sum() > 0


def test_marginal_clarity_penalty_negative_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        MarginalClarityPenalty(-1.0)

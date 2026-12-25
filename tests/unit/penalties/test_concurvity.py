from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from xainam.penalties import ConcurvityPenalty

#######################################
#     Tests for ConcurvityPenalty     #
#######################################


def test_concurvity_penalty_value() -> None:
    x = torch.tensor([1.0, 2.0, 4.0])
    contributions = torch.stack([x, -x], dim=1).unsqueeze(-1)
    assert objects_are_allclose(
        ConcurvityPenalty(0.5)(nn.Identity(), contributions), torch.tensor(0.5)
    )


def test_concurvity_penalty_gradient_decreases_the_correlation() -> None:
    contributions = torch.tensor(
        [[[1.0], [1.0]], [[2.0], [3.0]], [[4.0], [2.0]]], requires_grad=True
    )
    penalty = ConcurvityPenalty()
    before = penalty(nn.Identity(), contributions)
    before.backward()
    assert contributions.grad is not None
    after = penalty(nn.Identity(), contributions - 0.1 * contributions.grad)
    assert after < before


def test_concurvity_penalty_repr() -> None:
    assert repr(ConcurvityPenalty(0.1)) == "ConcurvityPenalty(weight=0.1)"


def test_concurvity_penalty_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        ConcurvityPenalty()(nn.Identity(), torch.zeros(3, 2))


def test_concurvity_penalty_negative_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        ConcurvityPenalty(-1.0)

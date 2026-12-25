from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from xainam.nn import VariationalGroupedLinear
from xainam.penalties import KLDivergencePenalty

CONTRIBUTIONS = torch.zeros(1, 2, 1)

#########################################
#     Tests for KLDivergencePenalty     #
#########################################


def test_kl_divergence_penalty_value() -> None:
    first, second = VariationalGroupedLinear(2, 1, 3), VariationalGroupedLinear(2, 3, 1)
    model = nn.Sequential(first, second)
    expected = 0.5 * (first.kl_divergence() + second.kl_divergence())
    assert objects_are_allclose(KLDivergencePenalty(0.5)(model, CONTRIBUTIONS), expected)


def test_kl_divergence_penalty_gradient() -> None:
    model = VariationalGroupedLinear(2, 1, 3)
    KLDivergencePenalty()(model, CONTRIBUTIONS).backward()
    assert model.weight_rho.grad is not None
    assert (model.weight_rho.grad < 0).all()


def test_kl_divergence_penalty_model_without_variational_layer() -> None:
    with pytest.raises(TypeError, match=r"Linear does not have .*it has no variational layer"):
        KLDivergencePenalty()(nn.Linear(1, 1), CONTRIBUTIONS)


def test_kl_divergence_penalty_incorrect_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        KLDivergencePenalty(-1.0)

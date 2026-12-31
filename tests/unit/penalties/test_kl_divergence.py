from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from xainam.nn import VariationalGroupedLinear
from xainam.penalties import KLDivergencePenalty
from xainam.penalties.kl_divergence import _HasKLDivergence

CONTRIBUTIONS = torch.zeros(1, 2, 1)

#########################################
#     Tests for KLDivergencePenalty     #
#########################################


class _Variational(nn.Module):
    def kl_divergence(self) -> torch.Tensor:
        return torch.tensor(3.0)


def test_kl_divergence_penalty_value() -> None:
    first, second = VariationalGroupedLinear(2, 1, 3), VariationalGroupedLinear(2, 3, 1)
    model = nn.Sequential(first, second)
    expected = 0.5 * (first.kl_divergence() + second.kl_divergence())
    assert objects_are_allclose(KLDivergencePenalty(0.5)(model, CONTRIBUTIONS), expected)


def test_kl_divergence_penalty_gradient() -> None:
    model = VariationalGroupedLinear(2, 1, 3)
    KLDivergencePenalty(1.0)(model, CONTRIBUTIONS).backward()
    assert model.weight_rho.grad is not None
    assert (model.weight_rho.grad < 0).all()


def test_kl_divergence_penalty_model_without_variational_layer() -> None:
    with pytest.raises(TypeError, match=r"Linear does not have .*it has no variational layer"):
        KLDivergencePenalty(1.0)(nn.Linear(1, 1), CONTRIBUTIONS)


def test_kl_divergence_penalty_incorrect_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        KLDivergencePenalty(-1.0)


def test_kl_divergence_penalty_custom_variational_layer() -> None:
    model = nn.Sequential(_Variational())
    assert objects_are_equal(
        KLDivergencePenalty(1.0)(model, torch.zeros(1, 2, 1)), torch.tensor(3.0)
    )


def test_has_kl_divergence_true() -> None:
    assert isinstance(_Variational(), _HasKLDivergence)


def test_has_kl_divergence_false() -> None:
    assert not isinstance(nn.Linear(2, 2), _HasKLDivergence)


def test_kl_divergence_penalty_without_weight() -> None:
    kwargs: dict[str, Any] = {}
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'weight'"):
        KLDivergencePenalty(**kwargs)

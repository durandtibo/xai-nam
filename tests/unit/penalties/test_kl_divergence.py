from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from xainam.data import Schema
from xainam.models import NAM, BayesNAM
from xainam.penalties import KLDivergencePenalty
from xainam.tasks import Regression

CONTRIBUTIONS = torch.zeros(1, 2, 1)

#########################################
#     Tests for KLDivergencePenalty     #
#########################################


def _bayes() -> BayesNAM:
    torch.manual_seed(0)
    return BayesNAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))


def test_kl_divergence_penalty_value() -> None:
    model = _bayes()
    assert objects_are_allclose(KLDivergencePenalty(0.5)(model, CONTRIBUTIONS), 0.5 * model.kl())


def test_kl_divergence_penalty_gradient() -> None:
    model = _bayes()
    KLDivergencePenalty(1.0)(model, CONTRIBUTIONS).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_kl_divergence_penalty_model_without_variational_layer() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(KLDivergencePenalty(1.0)(model, CONTRIBUTIONS), torch.tensor(0.0))


def test_kl_divergence_penalty_model_that_is_not_additive() -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        KLDivergencePenalty(1.0)(nn.Linear(1, 1), CONTRIBUTIONS)


def test_kl_divergence_penalty_incorrect_weight() -> None:
    with pytest.raises(ValueError, match=r"weight"):
        KLDivergencePenalty(-1.0)


def test_kl_divergence_penalty_without_weight() -> None:
    kwargs: dict[str, Any] = {}
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'weight'"):
        KLDivergencePenalty(**kwargs)

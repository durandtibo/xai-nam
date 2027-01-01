from __future__ import annotations

from typing import cast

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from xainam.data import Schema
from xainam.models import NAM, AdditiveModel, GrandSlamin
from xainam.tasks import Regression

NAN = torch.nan


def _get_missing_values(model: AdditiveModel) -> nn.Parameter:
    assert model.missing_values is not None
    return model.missing_values


def _make_model() -> NAM:
    torch.manual_seed(0)
    model = NAM(
        schema=Schema.numeric(2),
        task=Regression(),
        pairs="all",
        hidden_sizes=(4,),
        missing_values=True,
    )
    with torch.no_grad():
        _get_missing_values(model).copy_(torch.tensor([[1.0], [2.0], [3.0]]))
    return model


####################################
#     Tests for missing_values     #
####################################


def test_missing_values_parameter() -> None:
    model = NAM(
        schema=Schema.numeric(3), task=Regression(2), hidden_sizes=(4,), missing_values=True
    )
    assert objects_are_equal(_get_missing_values(model).detach(), torch.zeros(3, 2))


def test_missing_values_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"missing_values"):
        NAM(schema=Schema.numeric(2), task=Regression(), missing_values=cast("bool", 1))


def test_model_has_no_missing_values_by_default() -> None:
    assert "missing_values" not in NAM(schema=Schema.numeric(2), task=Regression()).state_dict()


def test_missing_values_replaces_the_terms_of_a_missing_feature() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5]])
    observed = model(torch.tensor([[0.0, 0.5]])).contributions[0, 1]
    contributions = model(x, missing=x.isnan()).contributions[0]
    assert objects_are_equal(
        contributions, torch.stack([torch.tensor([1.0]), observed, torch.tensor([3.0])])
    )


def test_missing_values_keeps_the_observed_rows() -> None:
    model = _make_model()
    x = torch.tensor([[0.5, -0.5]])
    assert objects_are_equal(model(x).contributions, model._compute_contributions(x))


def test_missing_values_gradients_are_finite() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5], [0.5, NAN]])
    model(x, missing=x.isnan()).outputs.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert objects_are_equal(_get_missing_values(model).grad, torch.tensor([[1.0], [1.0], [2.0]]))


def test_missing_values_switch_off() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5], [0.5, NAN], [0.25, -0.5]])
    expected = model(x, missing=x.isnan()).contributions[:, 0].mean(dim=0).detach()
    model.switch_off([0], x, missing=x.isnan())
    assert objects_are_allclose(model(x[:1], missing=x[:1].isnan()).contributions[0, 0], expected)


def test_missing_values_state_dict_round_trip() -> None:
    model = _make_model()
    loaded = NAM(
        schema=Schema.numeric(2),
        task=Regression(),
        pairs="all",
        hidden_sizes=(4,),
        missing_values=True,
    )
    loaded.load_state_dict(model.state_dict())
    x = torch.tensor([[NAN, 0.5]])
    assert objects_are_equal(
        loaded(x, missing=x.isnan()).outputs, model(x, missing=x.isnan()).outputs
    )


####################################################
#     Tests for _compute_missing_contributions     #
####################################################


def test_private_compute_missing_contributions() -> None:
    assert objects_are_equal(
        _make_model()._compute_missing_contributions().detach(), torch.tensor([[1.0], [2.0], [3.0]])
    )


def test_private_compute_missing_contributions_not_enabled() -> None:
    with pytest.raises(RuntimeError, match=r"not enabled"):
        NAM(schema=Schema.numeric(2), task=Regression())._compute_missing_contributions()


def test_missing_contributions_of_grand_slamin_are_gated() -> None:
    model = GrandSlamin(
        schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,), missing_values=True
    )
    with torch.no_grad():
        _get_missing_values(model).fill_(4.0)
        model.gate_weight.copy_(torch.tensor([-10.0, 0.0, 10.0]))
    assert objects_are_equal(
        model(
            torch.full((1, 2), NAN), missing=torch.ones(1, 2, dtype=torch.bool)
        ).contributions.detach(),
        torch.tensor([[[0.0], [2.0], [4.0]]]),
    )

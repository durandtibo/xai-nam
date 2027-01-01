from __future__ import annotations

import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import as_table
from xainam.data import Schema
from xainam.models import NAM, AdditiveModel, GrandSlamin
from xainam.tasks import Regression

NAN = torch.nan


def _get_missing_values(model: AdditiveModel) -> nn.Parameter:
    assert model.missing_effects is not None
    return model.missing_effects


def _make_model() -> NAM:
    torch.manual_seed(0)
    model = NAM(
        schema=Schema.numeric(2, nullable=True),
        task=Regression(),
        pairs="all",
        hidden_sizes=(4,),
    )
    with torch.no_grad():
        _get_missing_values(model).copy_(torch.tensor([[1.0], [2.0], [3.0]]))
    return model


####################################
#     Tests for missing_values     #
####################################


def test_missing_values_parameter() -> None:
    model = NAM(schema=Schema.numeric(3, nullable=True), task=Regression(2), hidden_sizes=(4,))
    assert objects_are_equal(_get_missing_values(model).detach(), torch.zeros(3, 2))


def test_model_has_no_missing_values_by_default() -> None:
    assert "missing_effects" not in NAM(schema=Schema.numeric(2), task=Regression()).state_dict()


def test_missing_values_replaces_the_terms_of_a_missing_feature() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5]])
    observed = model(torch.tensor([[0.0, 0.5]])).contributions[0, 1]
    contributions = model(x).contributions[0]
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
    model(x).outputs.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert objects_are_equal(_get_missing_values(model).grad, torch.tensor([[1.0], [1.0], [2.0]]))


def test_missing_values_switch_off() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5], [0.5, NAN], [0.25, -0.5]])
    expected = model(x).contributions[:, 0].mean(dim=0).detach()
    model.switch_off([0], as_table(model, x))
    assert objects_are_allclose(model(x[:1]).contributions[0, 0], expected)


def test_missing_values_state_dict_round_trip() -> None:
    model = _make_model()
    loaded = NAM(
        schema=Schema.numeric(2, nullable=True),
        task=Regression(),
        pairs="all",
        hidden_sizes=(4,),
    )
    loaded.load_state_dict(model.state_dict())
    x = torch.tensor([[NAN, 0.5]])
    assert objects_are_equal(loaded(x).outputs, model(x).outputs)


####################################################
#     Tests for _compute_missing_contributions     #
####################################################


def test_private_compute_missing_contributions() -> None:
    assert objects_are_equal(
        _make_model()._compute_missing_contributions().detach(), torch.tensor([[1.0], [2.0], [3.0]])
    )


def test_missing_contributions_of_grand_slamin_are_gated() -> None:
    model = GrandSlamin(
        schema=Schema.numeric(2, nullable=True), task=Regression(), hidden_sizes=(4,)
    )
    with torch.no_grad():
        _get_missing_values(model).fill_(4.0)
        model.gate_weight.copy_(torch.tensor([-10.0, 0.0, 10.0]))
    assert objects_are_equal(
        model(torch.full((1, 2), NAN)).contributions.detach(),
        torch.tensor([[[0.0], [2.0], [4.0]]]),
    )

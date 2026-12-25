from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from xainam.models import NA2M, NAM, BaseAdditiveModel, GrandSlamin

NAN = torch.nan


def _get_missing_values(model: BaseAdditiveModel) -> nn.Parameter:
    assert model.missing_values is not None
    return model.missing_values


def _make_model() -> NA2M:
    torch.manual_seed(0)
    model = NA2M(num_features=2, hidden_sizes=(4,))
    model.enable_missing_values()
    with torch.no_grad():
        _get_missing_values(model).copy_(torch.tensor([[1.0], [2.0], [3.0]]))
    return model


###########################################
#     Tests for enable_missing_values     #
###########################################


def test_enable_missing_values_parameter() -> None:
    model = NAM(num_features=3, num_outputs=2, hidden_sizes=(4,))
    model.enable_missing_values()
    assert objects_are_equal(_get_missing_values(model).detach(), torch.zeros(3, 2))


def test_model_has_no_missing_values_by_default() -> None:
    assert "missing_values" not in NAM(num_features=2).state_dict()


def test_enable_missing_values_twice_keeps_the_values() -> None:
    model = _make_model()
    model.enable_missing_values()
    assert objects_are_equal(
        _get_missing_values(model).detach(), torch.tensor([[1.0], [2.0], [3.0]])
    )


def test_enable_missing_values_replaces_the_terms_of_a_missing_feature() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5]])
    observed = model.compute_contributions(torch.tensor([[0.0, 0.5]]))[0, 1]
    contributions = model(x).contributions[0]
    assert objects_are_equal(
        contributions, torch.stack([torch.tensor([1.0]), observed, torch.tensor([3.0])])
    )


def test_enable_missing_values_keeps_the_observed_rows() -> None:
    model = _make_model()
    x = torch.tensor([[0.5, -0.5]])
    assert objects_are_equal(model(x).contributions, model.compute_contributions(x))


def test_enable_missing_values_gradients_are_finite() -> None:
    model = _make_model()
    model(torch.tensor([[NAN, 0.5], [0.5, NAN]])).prediction.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert objects_are_equal(_get_missing_values(model).grad, torch.tensor([[1.0], [1.0], [2.0]]))


def test_enable_missing_values_center() -> None:
    model = _make_model()
    x = torch.tensor([[NAN, 0.5], [0.5, NAN], [0.25, -0.5]])
    before = model(x).prediction.detach()
    model.center(x)
    output = model(x)
    assert objects_are_allclose(output.prediction.detach(), before, atol=1e-5)
    assert objects_are_allclose(
        output.contributions.mean(dim=0).detach(), torch.zeros(3, 1), atol=1e-5
    )


def test_enable_missing_values_inactive_term() -> None:
    model = _make_model()
    model.set_active_terms([1, 2])
    assert model(torch.tensor([[NAN, 0.5]])).contributions[0, 0].item() == 0.0


def test_enable_missing_values_state_dict_round_trip() -> None:
    model = _make_model()
    loaded = NA2M(num_features=2, hidden_sizes=(4,))
    loaded.enable_missing_values()
    loaded.load_state_dict(model.state_dict())
    x = torch.tensor([[NAN, 0.5]])
    assert objects_are_equal(loaded(x).prediction, model(x).prediction)


###################################################
#     Tests for compute_missing_contributions     #
###################################################


def test_compute_missing_contributions() -> None:
    assert objects_are_equal(
        _make_model().compute_missing_contributions().detach(), torch.tensor([[1.0], [2.0], [3.0]])
    )


def test_compute_missing_contributions_not_enabled() -> None:
    with pytest.raises(RuntimeError, match=r"not enabled"):
        NAM(num_features=2).compute_missing_contributions()


def test_compute_missing_contributions_of_grand_slamin_are_gated() -> None:
    model = GrandSlamin(num_features=2, hidden_sizes=(4,))
    model.enable_missing_values()
    with torch.no_grad():
        _get_missing_values(model).fill_(4.0)
        model.gate_weight.copy_(torch.tensor([-10.0, 0.0, 10.0]))
    assert objects_are_equal(
        model.compute_missing_contributions().detach(), torch.tensor([[0.0], [2.0], [4.0]])
    )

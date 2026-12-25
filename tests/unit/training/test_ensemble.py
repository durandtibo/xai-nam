from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.models import NAM, EviNAM
from xainam.training import Ensemble

if TYPE_CHECKING:
    from xainam.models import BaseAdditiveModel

##############################
#     Tests for Ensemble     #
##############################


def _members(num: int = 3) -> list[BaseAdditiveModel]:
    torch.manual_seed(0)
    models = [NAM(2, hidden_sizes=(4,)) for _ in range(num)]
    with torch.no_grad():
        [model.bias.fill_(i) for i, model in enumerate(models)]
    return list(models)


def _inputs() -> torch.Tensor:
    return torch.rand(5, 2, generator=make_generator())


def test_ensemble_attributes() -> None:
    ensemble = Ensemble(_members())
    assert ensemble.num_features == 2
    assert ensemble.num_outputs == 1
    assert ensemble.num_terms == 2
    assert ensemble.terms == ((0,), (1,))


def test_ensemble_bias_is_the_mean_bias() -> None:
    assert objects_are_equal(Ensemble(_members()).bias.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("field", ["prediction", "contributions"])
def test_ensemble_forward_is_the_mean_of_the_members(field: str) -> None:
    members = _members()
    x = _inputs()
    expected = torch.stack([getattr(model(x), field) for model in members]).mean(dim=0)
    assert objects_are_allclose(getattr(Ensemble(members)(x), field), expected)


def test_ensemble_forward_is_additive() -> None:
    ensemble = Ensemble(_members())
    output = ensemble(_inputs())
    assert objects_are_allclose(output.prediction, ensemble.bias + output.contributions.sum(dim=1))


def test_ensemble_single_member_equals_it() -> None:
    members = _members(1)
    assert objects_are_equal(tuple(Ensemble(members)(_inputs())), tuple(members[0](_inputs())))


def test_ensemble_member_contributions() -> None:
    members = _members()
    x = _inputs()
    assert objects_are_equal(
        Ensemble(members).member_contributions(x),
        torch.stack([model(x).contributions for model in members]),
    )


def test_ensemble_forward_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        Ensemble(_members())(torch.zeros(2, 3))


def test_ensemble_without_model() -> None:
    with pytest.raises(ValueError, match=r"at least one model"):
        Ensemble([])


@pytest.mark.parametrize("kwargs", [{"num_features": 3}, {"num_features": 2, "num_outputs": 2}])
def test_ensemble_incompatible_models(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"same num_features, num_outputs and terms"):
        Ensemble([NAM(2), NAM(**kwargs)])


def test_ensemble_is_not_centered_by_default() -> None:
    assert not Ensemble(_members()).is_centered


def test_ensemble_center() -> None:
    ensemble = Ensemble(_members())
    ensemble.center(_inputs())
    assert ensemble.is_centered


def test_ensemble_center_keeps_predictions() -> None:
    ensemble = Ensemble(_members())
    before = ensemble(_inputs()).prediction.detach()
    ensemble.center(_inputs())
    assert objects_are_allclose(ensemble(_inputs()).prediction.detach(), before, atol=1e-6)


def test_ensemble_center_gives_zero_mean_contributions() -> None:
    ensemble = Ensemble(_members())
    ensemble.center(_inputs())
    assert objects_are_allclose(
        ensemble(_inputs()).contributions.mean(dim=0), torch.zeros(2, 1), atol=1e-6
    )


def test_ensemble_center_without_samples() -> None:
    ensemble = Ensemble(_members())
    with pytest.raises(ValueError, match=r"Expected data of shape \(num_samples >= 1, 2\)"):
        ensemble.center(torch.zeros(0, 2))
    assert not ensemble.is_centered


def test_ensemble_is_not_centered_if_a_member_is_not() -> None:
    members = _members()
    members[0].center(_inputs())
    assert not Ensemble(members).is_centered


def test_ensemble_members() -> None:
    members = _members()
    assert Ensemble(members).members == members


################################################
#     Tests for the dimensions of Ensemble     #
################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_ensemble_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        Ensemble([NAM(num_features, num_outputs, hidden_sizes=(4,)) for _ in range(2)])
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.prediction.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, num_features, num_outputs)
    assert output.prediction.dtype == torch.float32
    assert output.prediction.device == torch.device(device)


def test_ensemble_intercept_is_the_mean_intercept() -> None:
    torch.manual_seed(0)
    members = [EviNAM(2, hidden_sizes=(4,)) for _ in range(2)]
    ensemble = Ensemble(members)
    assert objects_are_allclose(
        ensemble(_inputs()).prediction,
        ensemble.intercept + ensemble(_inputs()).contributions.sum(dim=1),
    )

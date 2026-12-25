from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.models import EviNAM

# softplus(0) = log(2)
LOG2 = 0.6931471805599453


def _model(**kwargs: Any) -> EviNAM:
    torch.manual_seed(0)
    return EviNAM(3, hidden_sizes=(4,), **kwargs)


def _input() -> torch.Tensor:
    return torch.rand(5, 3, generator=make_generator()) * 2 - 1


############################
#     Tests for EviNAM     #
############################


def test_evinam_attributes() -> None:
    model = _model()
    assert model.num_classes is None
    assert model.num_outputs == 4
    assert model.terms == ((0,), (1,), (2,))


def test_evinam_num_classes() -> None:
    model = _model(num_classes=3)
    assert model.num_classes == 3
    assert model.num_outputs == 3


def test_evinam_bias_is_not_trained() -> None:
    names = [name for name, _ in _model().named_parameters()]
    assert "bias" not in names
    assert "raw_intercept" in names


def test_evinam_regression_intercept() -> None:
    assert objects_are_allclose(
        _model().intercept.detach(), torch.tensor([0.0, LOG2, 1 + LOG2, LOG2])
    )


def test_evinam_classification_intercept() -> None:
    assert objects_are_allclose(
        _model(num_classes=2).intercept.detach(), torch.tensor([1 + LOG2, 1 + LOG2])
    )


def test_evinam_regression_contributions_are_activated_per_term() -> None:
    model = _model().eval()
    raw = model.shape_module(_input().unsqueeze(-1))
    expected = torch.cat([raw[..., :1], torch.log1p(raw[..., 1:].exp())], dim=-1)
    assert objects_are_allclose(model(_input()).contributions, expected)


def test_evinam_classification_contributions_are_activated_per_term() -> None:
    model = _model(num_classes=2).eval()
    raw = model.shape_module(_input().unsqueeze(-1))
    assert objects_are_allclose(model(_input()).contributions, torch.log1p(raw.exp()))


def test_evinam_parameters_are_in_their_domain() -> None:
    model = _model().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(-5.0)
    _, nu, alpha, beta = model(_input()).prediction.unbind(dim=1)
    assert (nu > 0).all()
    assert (alpha > 1).all()
    assert (beta > 0).all()


def test_evinam_center_keeps_the_predictions() -> None:
    model = _model().eval()
    before = model(_input()).prediction.detach()
    model.center(_input())
    assert objects_are_allclose(model(_input()).prediction.detach(), before)
    assert not objects_are_equal(model.bias, torch.zeros(4))


def test_evinam_state_dict_has_the_bias() -> None:
    model = _model()
    model.center(_input())
    other = _model()
    other.load_state_dict(model.state_dict())
    assert objects_are_equal(other.bias, model.bias)


def test_evinam_missing_contributions_are_activated() -> None:
    model = _model()
    model.enable_missing_values()
    assert objects_are_allclose(
        model.compute_missing_contributions().detach(),
        torch.tensor([[0.0, LOG2, LOG2, LOG2]]).expand(3, 4),
    )


def test_evinam_missing_contributions_not_enabled() -> None:
    with pytest.raises(RuntimeError, match=r"call enable_missing_values first"):
        _model().compute_missing_contributions()


@pytest.mark.parametrize("num_classes", [0, 1])
def test_evinam_incorrect_num_classes(num_classes: int) -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        _model(num_classes=num_classes)


def test_evinam_num_classes_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"num_classes"):
        _model(num_classes=2.5)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
def test_evinam_dimensions(*, num_features: int, batch_size: int, device: str) -> None:
    model = EviNAM(num_features, hidden_sizes=(4,)).to(device)
    output = model(torch.zeros(batch_size, num_features, device=device))
    assert output.prediction.shape == (batch_size, 4)
    assert output.contributions.shape == (batch_size, num_features, 4)
    assert output.prediction.dtype == torch.float32
    assert output.prediction.device == torch.device(device)

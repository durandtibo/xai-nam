from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, get_shape_module, make_generator
from xainam.models import EviNAM
from xainam.models.evinam import _check_num_classes
from xainam.shapes import MLPShapeModule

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


def test_evinam_bias_is_trained() -> None:
    names = [name for name, _ in _model().named_parameters()]
    assert "bias" in names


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
    raw = get_shape_module(model, MLPShapeModule)(_input().unsqueeze(-1))
    expected = torch.cat([raw[..., :1], torch.log1p(raw[..., 1:].exp())], dim=-1)
    assert objects_are_allclose(model(_input()).contributions, expected)


def test_evinam_classification_contributions_are_activated_per_term() -> None:
    model = _model(num_classes=2).eval()
    raw = get_shape_module(model, MLPShapeModule)(_input().unsqueeze(-1))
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


def test_evinam_missing_contributions_are_activated() -> None:
    model = _model(missing_values=True)
    assert objects_are_allclose(
        model(
            torch.full((1, 3), float("nan")), missing=torch.ones(1, 3, dtype=torch.bool)
        ).contributions.detach(),
        torch.tensor([0.0, LOG2, LOG2, LOG2]).expand(1, 3, 4),
    )


def test_evinam_missing_contributions_not_enabled() -> None:
    with pytest.raises(RuntimeError, match=r"missing_values=True"):
        _model()._compute_missing_contributions()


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


def test_evinam_transform_contributions() -> None:
    result = _model().transform_contributions(torch.zeros(1, 3, 4))
    assert objects_are_allclose(result, torch.tensor([0.0, LOG2, LOG2, LOG2]).expand(1, 3, 4))


def test_evinam_pairs() -> None:
    model = EviNAM(3, pairs=[(0, 2)], hidden_sizes=(4,))
    assert model.terms == ((0,), (1,), (2,), (0, 2))


######################################
#     Tests for EviNAM._activate     #
######################################


def test_activate_regression_keeps_the_location() -> None:
    # softplus(0) = log(2)
    assert objects_are_allclose(
        EviNAM(1)._activate(torch.tensor([-3.0, 0.0, 0.0, 0.0])),
        torch.tensor([-3.0, 0.6931471805599453, 0.6931471805599453, 0.6931471805599453]),
    )


def test_activate_classification_activates_every_value() -> None:
    assert objects_are_allclose(
        EviNAM(1, num_classes=2)._activate(torch.tensor([0.0, 0.0])),
        torch.tensor([0.6931471805599453, 0.6931471805599453]),
    )


@pytest.mark.parametrize(("source", "target"), [(4, None), (None, 4), (2, 3)])
def test_evinam_load_state_dict_with_other_classes(source: int | None, target: int | None) -> None:
    state = EviNAM(2, num_classes=source, hidden_sizes=(4,)).state_dict()
    with pytest.raises(RuntimeError, match=r"number of classes"):
        EviNAM(2, num_classes=target, hidden_sizes=(4,)).load_state_dict(state)


########################################
#     Tests for _check_num_classes     #
########################################


def test_check_num_classes_same() -> None:
    model = _model()
    assert _check_num_classes(model, model.state_dict(), "") is None


def test_check_num_classes_other() -> None:
    with pytest.raises(RuntimeError, match=r"number of classes"):
        _check_num_classes(_model(), {"a.saved_num_classes": torch.tensor(7)}, "a.")

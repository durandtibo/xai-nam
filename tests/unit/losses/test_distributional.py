from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.losses import BaseDistributionalLoss, InverseGammaNLLLoss, NormalNLLLoss

LOSSES = [NormalNLLLoss, InverseGammaNLLLoss]


def _prediction(batch_size: int = 5) -> torch.Tensor:
    return torch.randn(batch_size, 2, generator=make_generator())


def _target(batch_size: int = 5) -> torch.Tensor:
    return torch.rand(batch_size, 1, generator=make_generator(1)) + 0.5


############################################
#     Tests for BaseDistributionalLoss     #
############################################


@pytest.mark.parametrize("cls", LOSSES)
def test_distributional_loss_repr(cls: type[BaseDistributionalLoss]) -> None:
    assert repr(cls(eps=0.5)) == f"{cls.__qualname__}(eps=0.5)"


@pytest.mark.parametrize("eps", [0.0, -1.0, float("inf"), float("nan")])
def test_distributional_loss_incorrect_eps(eps: float) -> None:
    with pytest.raises(ValueError, match=r"eps"):
        NormalNLLLoss(eps=eps)


def test_distributional_loss_eps_incorrect_type() -> None:
    kwargs: dict[str, Any] = {"eps": "small"}
    with pytest.raises(TypeError, match=r"eps"):
        NormalNLLLoss(**kwargs)


@pytest.mark.parametrize("shape", [(5,), (5, 1), (5, 3), (5, 2, 1)])
def test_distributional_loss_validate_shapes_wrong_prediction(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape \(batch_size, 2\)"):
        NormalNLLLoss().validate_shapes(torch.zeros(shape), torch.zeros(5, 1))


@pytest.mark.parametrize("shape", [(5,), (5, 2), (4, 1)])
def test_distributional_loss_validate_shapes_wrong_target(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(5, 1\)"):
        NormalNLLLoss().validate_shapes(torch.zeros(5, 2), torch.zeros(shape))


def test_distributional_loss_forward_validates_shapes() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        NormalNLLLoss()(torch.zeros(5, 2), torch.zeros(5, 2))


@pytest.mark.parametrize("cls", LOSSES)
def test_distributional_loss_compute_residuals(cls: type[BaseDistributionalLoss]) -> None:
    loss = cls()
    prediction, target = _prediction(), _target()
    assert objects_are_equal(
        loss.compute_residuals(prediction, target), target - loss.compute_mean(prediction)
    )


@pytest.mark.parametrize("cls", LOSSES)
def test_distributional_loss_does_not_mutate_inputs(cls: type[BaseDistributionalLoss]) -> None:
    prediction, target = _prediction(), _target()
    cls()(prediction, target)
    assert objects_are_equal(prediction, _prediction())
    assert objects_are_equal(target, _target())


@pytest.mark.parametrize("cls", LOSSES)
def test_distributional_loss_gradient_is_finite(cls: type[BaseDistributionalLoss]) -> None:
    prediction = torch.tensor([[-200.0, -200.0], [0.0, 0.0], [20.0, 20.0]], requires_grad=True)
    cls(eps=1e-3)(prediction, torch.ones(3, 1)).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("cls", LOSSES)
def test_distributional_loss_dimensions(
    cls: type[BaseDistributionalLoss], batch_size: int, device: str
) -> None:
    loss = cls()(_prediction(batch_size).to(device), _target(batch_size).to(device))
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.device == torch.device(device)


###################################
#     Tests for NormalNLLLoss     #
###################################


def test_normal_nll_loss_compute_parameters() -> None:
    mean, variance = NormalNLLLoss(eps=0.5).compute_parameters(torch.tensor([[2.0, 0.0]]))
    assert objects_are_equal(mean, torch.tensor([[2.0]]))
    # log(2) + 0.5
    assert objects_are_allclose(variance, torch.tensor([[1.1931471805599454]]))


def test_normal_nll_loss_compute_parameters_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape"):
        NormalNLLLoss().compute_parameters(torch.zeros(3, 1))


def test_normal_nll_loss_compute_mean() -> None:
    assert objects_are_equal(
        NormalNLLLoss().compute_mean(torch.tensor([[2.0, 5.0]])), torch.tensor([[2.0]])
    )


def test_normal_nll_loss_value() -> None:
    prediction, target = _prediction().double(), _target().double()
    variance = torch.log1p(prediction[:, 1:].exp()) + 1e-6
    expected = 0.5 * (
        torch.log(2 * torch.pi * variance) + (target - prediction[:, :1]) ** 2 / variance
    )
    assert objects_are_allclose(NormalNLLLoss()(prediction, target), expected.mean())


def test_normal_nll_loss_distribution() -> None:
    distribution = NormalNLLLoss(eps=0.5).distribution(torch.tensor([[2.0, 0.0]]))
    assert objects_are_allclose(distribution.mean, torch.tensor([[2.0]]))
    assert objects_are_allclose(distribution.variance, torch.tensor([[1.1931471805599454]]))


#########################################
#     Tests for InverseGammaNLLLoss     #
#########################################


@pytest.mark.parametrize(
    ("raw", "alpha"),
    [
        # softplus(2) is larger than 1, so it is kept.
        (2.0, 2.1269280429725),
        # softplus(0) = log(2) is lower than 1, so it is inverted.
        (0.0, 1.4426950408889634),
    ],
)
def test_inverse_gamma_nll_loss_alpha(raw: float, alpha: float) -> None:
    result, _ = InverseGammaNLLLoss(eps=1e-12).compute_parameters(
        torch.tensor([[raw, 0.0]], dtype=torch.float64)
    )
    assert objects_are_allclose(result, torch.tensor([[alpha]], dtype=torch.float64))


def test_inverse_gamma_nll_loss_beta() -> None:
    _, beta = InverseGammaNLLLoss(eps=0.5).compute_parameters(torch.zeros(1, 2))
    assert objects_are_allclose(beta, torch.tensor([[1.1931471805599454]]))


def test_inverse_gamma_nll_loss_compute_parameters_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape"):
        InverseGammaNLLLoss().compute_parameters(torch.zeros(3, 1))


def test_inverse_gamma_nll_loss_compute_mean() -> None:
    loss = InverseGammaNLLLoss()
    alpha, beta = loss.compute_parameters(_prediction())
    assert objects_are_allclose(loss.compute_mean(_prediction()), beta / (alpha - 1))


def test_inverse_gamma_nll_loss_value() -> None:
    prediction, target = _prediction().double(), _target().double()
    loss = InverseGammaNLLLoss()
    alpha, beta = loss.compute_parameters(prediction)
    log_likelihood = (
        alpha * beta.log() - torch.lgamma(alpha) - (alpha + 1) * target.log() - beta / target
    )
    assert objects_are_allclose(loss(prediction, target), -log_likelihood.mean())


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_inverse_gamma_nll_loss_non_positive_target(value: float) -> None:
    with pytest.raises(ValueError, match=r"smallest target"):
        InverseGammaNLLLoss()(torch.zeros(2, 2), torch.tensor([[1.0], [value]]))


def test_inverse_gamma_nll_loss_empty_batch() -> None:
    assert InverseGammaNLLLoss()(torch.zeros(0, 2), torch.zeros(0, 1)).isnan()


@pytest.mark.parametrize("cls", [NormalNLLLoss, InverseGammaNLLLoss])
def test_distributional_loss_num_outputs(cls: type[BaseDistributionalLoss]) -> None:
    assert cls().num_outputs == 2


##########################################
#     Tests for _validate_prediction     #
##########################################


def test_distributional_validate_prediction() -> None:
    assert NormalNLLLoss()._validate_prediction(torch.zeros(3, 2)) is None


@pytest.mark.parametrize("shape", [(2,), (3, 1), (3, 2, 1)])
def test_distributional_validate_prediction_invalid(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape"):
        NormalNLLLoss()._validate_prediction(torch.zeros(shape))

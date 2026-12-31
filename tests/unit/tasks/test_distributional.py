from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch.distributions import InverseGamma as TorchInverseGamma, Normal

from tests.helpers import make_generator
from xainam.metrics import rmse
from xainam.tasks import Gaussian, InverseGamma


def _outputs() -> torch.Tensor:
    return torch.randn(6, 2, generator=make_generator())


def _target() -> torch.Tensor:
    return torch.rand(6, 1, generator=make_generator()) + 0.5


##############################
#     Tests for Gaussian     #
##############################


def test_gaussian_loss() -> None:
    outputs, target = _outputs(), _target()
    mean, raw = outputs.split(1, dim=1)
    variance = torch.nn.functional.softplus(raw) + 1e-6
    expected = -Normal(mean, variance.sqrt()).log_prob(target)[:, 0]
    assert objects_are_allclose(Gaussian().loss(outputs, target), expected)


def test_gaussian_predict() -> None:
    outputs = _outputs()
    assert objects_are_equal(Gaussian().predict(outputs), outputs[:, :1])


def test_gaussian_uncertainty() -> None:
    # sqrt(softplus(0))
    assert objects_are_allclose(
        Gaussian().uncertainty(torch.zeros(1, 2)),
        {"aleatoric": torch.tensor([[0.8325549960374832]])},
    )


def test_gaussian_initialize() -> None:
    target = torch.tensor([[1.0], [5.0]])
    bias = Gaussian().initialize(target).expand(1, 2)
    assert objects_are_allclose(Gaussian().predict(bias), torch.tensor([[3.0]]))
    assert objects_are_allclose(Gaussian().uncertainty(bias)["aleatoric"], torch.tensor([[2.0]]))


@pytest.mark.parametrize("value", [0.0, 1000.0])
def test_gaussian_initialize_extreme_variance_is_finite(value: float) -> None:
    target = torch.tensor([[0.0], [value]])
    assert Gaussian().initialize(target).isfinite().all()


def test_gaussian_extra_repr() -> None:
    assert Gaussian(eps=0.5).extra_repr() == "eps=0.5"


@pytest.mark.parametrize("eps", [0.0, -1.0, float("inf")])
def test_gaussian_invalid_eps(eps: float) -> None:
    with pytest.raises(ValueError, match=r"eps"):
        Gaussian(eps=eps)


def test_gaussian_variance() -> None:
    # softplus(0) + 0.5
    assert objects_are_allclose(
        Gaussian(eps=0.5)._variance(torch.zeros(1, 2)), torch.tensor([[1.1931471805599453]])
    )


##################################
#     Tests for InverseGamma     #
##################################


def test_inverse_gamma_loss() -> None:
    task, outputs, target = InverseGamma(), _outputs(), _target()
    alpha, beta = task._parameters_of(outputs)
    expected = -TorchInverseGamma(alpha, beta).log_prob(target)[:, 0]
    assert objects_are_allclose(task.loss(outputs, target), expected, atol=1e-5)


def test_inverse_gamma_predict() -> None:
    task, outputs = InverseGamma(), _outputs()
    alpha, beta = task._parameters_of(outputs)
    assert objects_are_allclose(task.predict(outputs), beta / (alpha - 1.0))


def test_inverse_gamma_parameters() -> None:
    alpha, beta = InverseGamma()._parameters_of(_outputs())
    assert (alpha >= 1).all()
    assert (beta > 0).all()


def test_inverse_gamma_extra_repr() -> None:
    assert InverseGamma(eps=0.5).extra_repr() == "eps=0.5"


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_inverse_gamma_validate_target_not_positive(value: float) -> None:
    with pytest.raises(ValueError, match=r"strictly positive"):
        InverseGamma().validate_target(torch.tensor([[value]]))


def test_inverse_gamma_invalid_eps() -> None:
    with pytest.raises(ValueError, match=r"eps"):
        InverseGamma(eps=0.0)


@pytest.mark.parametrize("task", [Gaussian(), InverseGamma()], ids=["Gaussian", "InverseGamma"])
def test_distributional_metrics(task: Gaussian | InverseGamma) -> None:
    assert objects_are_equal(task.metrics(), {"rmse": rmse})


@pytest.mark.parametrize("task", [Gaussian(), InverseGamma()], ids=["Gaussian", "InverseGamma"])
def test_distributional_loss_wrong_shape(task: Gaussian | InverseGamma) -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        task.loss(torch.zeros(4, 1), torch.ones(4, 1))

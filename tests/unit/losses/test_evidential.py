from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.losses import EvidentialClassificationLoss, EvidentialRegressionLoss


def _parameters(batch_size: int = 5) -> torch.Tensor:
    values = torch.rand(batch_size, 4, generator=make_generator(), dtype=torch.float64)
    return values + torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)


def _target(batch_size: int = 5) -> torch.Tensor:
    return torch.rand(batch_size, 1, generator=make_generator(1), dtype=torch.float64)


def _alpha(batch_size: int = 5, num_classes: int = 3) -> torch.Tensor:
    values = torch.rand(batch_size, num_classes, generator=make_generator(), dtype=torch.float64)
    return 1 + 3 * values


def _one_hot(batch_size: int = 5, num_classes: int = 3) -> torch.Tensor:
    return torch.eye(num_classes, dtype=torch.float64)[torch.arange(batch_size) % num_classes]


##############################################
#     Tests for EvidentialRegressionLoss     #
##############################################


def test_evidential_regression_loss_matches_the_closed_form() -> None:
    gamma, nu, alpha, beta = _parameters().split(1, dim=1)
    y = _target()
    # Equation 8 of Amini et al.
    omega = 2 * beta * (1 + nu)
    likelihood = (
        0.5 * torch.log(math.pi / nu)
        - alpha * omega.log()
        + (alpha + 0.5) * torch.log((y - gamma) ** 2 * nu + omega)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    assert objects_are_allclose(
        EvidentialRegressionLoss(weight=0.0)(_parameters(), y), likelihood.mean()
    )


def test_evidential_regression_loss_regularizer() -> None:
    gamma, nu, alpha, beta = _parameters().split(1, dim=1)
    scale = torch.sqrt(beta * (1 + nu) / (alpha * nu))
    regularizer = ((_target() - gamma) / scale).abs() ** 2 * (2 * nu + alpha)
    difference = EvidentialRegressionLoss(weight=0.5, exponent=2.0)(
        _parameters(), _target()
    ) - EvidentialRegressionLoss(weight=0.0)(_parameters(), _target())
    assert objects_are_allclose(difference, 0.5 * regularizer.mean())


def test_evidential_regression_loss_compute_uncertainty() -> None:
    aleatoric, epistemic = EvidentialRegressionLoss().compute_uncertainty(
        torch.tensor([[1.0, 4.0, 2.0, 8.0]])
    )
    # sqrt(8 * 5 / 8)
    assert objects_are_allclose(aleatoric, torch.tensor([[2.23606797749979]]))
    assert objects_are_equal(epistemic, torch.tensor([[0.5]]))


def test_evidential_regression_loss_compute_mean() -> None:
    mean = EvidentialRegressionLoss().compute_mean(torch.tensor([[1.0, 4.0, 2.0, 8.0]]))
    assert objects_are_equal(mean, torch.tensor([[1.0]]))


def test_evidential_regression_loss_compute_mean_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape"):
        EvidentialRegressionLoss().compute_mean(torch.zeros(2, 3))


def test_evidential_regression_loss_repr() -> None:
    assert repr(EvidentialRegressionLoss(weight=0.5, exponent=2.0)) == (
        "EvidentialRegressionLoss(weight=0.5, exponent=2.0)"
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weight": -1.0}, r"weight"),
        ({"weight": float("inf")}, r"weight"),
        ({"exponent": 0.0}, r"exponent"),
    ],
)
def test_evidential_regression_loss_incorrect_argument(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EvidentialRegressionLoss(**kwargs)


@pytest.mark.parametrize("shape", [(5,), (5, 2), (5, 4, 1)])
def test_evidential_regression_loss_wrong_prediction(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape \(batch_size, 4\)"):
        EvidentialRegressionLoss()(torch.ones(shape), torch.ones(5, 1))


def test_evidential_regression_loss_wrong_target() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(5, 1\)"):
        EvidentialRegressionLoss()(torch.ones(5, 4), torch.ones(5, 4))


def test_evidential_regression_loss_negative_parameter() -> None:
    with pytest.raises(ValueError, match=r"smallest parameter"):
        EvidentialRegressionLoss()(torch.tensor([[0.0, 1.0, -1.0, 1.0]]), torch.zeros(1, 1))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
def test_evidential_regression_loss_dimensions(batch_size: int, device: str) -> None:
    loss = EvidentialRegressionLoss()(
        _parameters(batch_size).float().to(device), _target(batch_size).float().to(device)
    )
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.device == torch.device(device)


##################################################
#     Tests for EvidentialClassificationLoss     #
##################################################


def test_evidential_classification_loss_value() -> None:
    alpha, target = _alpha(), _one_hot()
    dirichlet = torch.distributions.Dirichlet(alpha)
    # The expected squared error of the probabilities under the Dirichlet.
    error = (target - dirichlet.mean) ** 2 + dirichlet.variance
    divergence = torch.distributions.kl_divergence(
        torch.distributions.Dirichlet(target + (1 - target) * alpha),
        torch.distributions.Dirichlet(torch.ones_like(alpha)),
    )
    assert objects_are_allclose(
        EvidentialClassificationLoss(weight=0.5)(alpha, target),
        (error.sum(dim=1) + 0.5 * divergence).mean(),
    )


def test_evidential_classification_loss_compute_mean() -> None:
    assert objects_are_equal(
        EvidentialClassificationLoss().compute_mean(torch.tensor([[3.0, 1.0]])),
        torch.tensor([[0.75, 0.25]]),
    )


def test_evidential_classification_loss_compute_uncertainty() -> None:
    assert objects_are_equal(
        EvidentialClassificationLoss().compute_uncertainty(torch.tensor([[1.0, 1.0], [6.0, 2.0]])),
        torch.tensor([[1.0], [0.25]]),
    )


def test_evidential_classification_loss_repr() -> None:
    assert repr(EvidentialClassificationLoss(weight=0.5)) == (
        "EvidentialClassificationLoss(weight=0.5)"
    )


@pytest.mark.parametrize("weight", [-1.0, float("nan")])
def test_evidential_classification_loss_incorrect_weight(weight: float) -> None:
    with pytest.raises(ValueError, match=r"weight"):
        EvidentialClassificationLoss(weight=weight)


def test_evidential_classification_loss_negative_alpha() -> None:
    with pytest.raises(ValueError, match=r"smallest alpha"):
        EvidentialClassificationLoss()(torch.tensor([[1.0, -1.0]]), torch.tensor([[1.0, 0.0]]))


@pytest.mark.parametrize("loss", [EvidentialRegressionLoss(), EvidentialClassificationLoss()])
def test_evidential_loss_empty_batch(loss: torch.nn.Module) -> None:
    target = torch.zeros(0, 1 if isinstance(loss, EvidentialRegressionLoss) else 4)
    assert loss(torch.zeros(0, 4), target).isnan()


def test_evidential_classification_loss_shape_mismatch() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        EvidentialClassificationLoss()(torch.ones(2, 3), torch.ones(2, 1))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("num_classes", [2, 3])
@pytest.mark.parametrize("batch_size", SIZES)
def test_evidential_classification_loss_dimensions(
    *, batch_size: int, num_classes: int, device: str
) -> None:
    loss = EvidentialClassificationLoss()(
        _alpha(batch_size, num_classes).float().to(device),
        _one_hot(batch_size, num_classes).float().to(device),
    )
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.device == torch.device(device)


def test_evidential_regression_loss_num_outputs() -> None:
    assert EvidentialRegressionLoss().num_outputs == 4


def test_evidential_classification_loss_num_outputs() -> None:
    assert EvidentialClassificationLoss().num_outputs is None


#####################################
#     Tests for validate_target     #
#####################################


def test_evidential_classification_loss_validate_target() -> None:
    assert EvidentialClassificationLoss().validate_target(torch.tensor([[0.0, 0.5, 1.0]])) is None


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_evidential_classification_loss_validate_target_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected targets in \[0, 1\]"):
        EvidentialClassificationLoss().validate_target(torch.tensor([[value]]))


def test_evidential_classification_loss_validate_target_nan() -> None:
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        EvidentialClassificationLoss().validate_target(torch.tensor([[float("nan")]]))

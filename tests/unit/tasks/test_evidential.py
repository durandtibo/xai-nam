from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.metrics import accuracy, rmse
from xainam.tasks import EvidentialClassification, EvidentialRegression

##########################################
#     Tests for EvidentialRegression     #
##########################################


def _parameters() -> torch.Tensor:
    return EvidentialRegression().activate(torch.randn(6, 4, generator=make_generator()))


def test_evidential_regression_loss_value() -> None:
    target = torch.randn(6, 1, generator=make_generator())
    loss = EvidentialRegression(weight=0.1, exponent=2.0).loss(_parameters(), target).mean()
    assert objects_are_allclose(loss, torch.tensor(3.689952))


def test_evidential_regression_activate() -> None:
    values = torch.zeros(1, 4)
    # softplus(0) = 0.693147, and alpha is shifted by 1.
    assert objects_are_allclose(
        EvidentialRegression().activate(values),
        torch.tensor([[0.0, 0.693147, 0.693147, 0.693147]]),
    )


def test_evidential_regression_activate_intercept() -> None:
    assert objects_are_allclose(
        EvidentialRegression().activate_intercept(torch.zeros(4)),
        torch.tensor([0.0, 0.693147, 1.693147, 0.693147]),
    )


def test_evidential_regression_predict() -> None:
    outputs = _parameters()
    assert objects_are_equal(EvidentialRegression().predict(outputs), outputs[:, :1])


def test_evidential_regression_uncertainty() -> None:
    assert objects_are_equal(
        EvidentialRegression().uncertainty(torch.tensor([[0.0, 1.0, 2.0, 1.0]])),
        {"aleatoric": torch.tensor([[1.0]]), "epistemic": torch.tensor([[1.0]])},
    )


def test_evidential_regression_extra_repr() -> None:
    assert EvidentialRegression().extra_repr() == "weight=0.01, exponent=1.0"


@pytest.mark.parametrize(
    ("kwargs", "match"), [({"weight": -1.0}, r"weight"), ({"exponent": 0.0}, r"exponent")]
)
def test_evidential_regression_invalid(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EvidentialRegression(**kwargs)


def test_evidential_regression_loss_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        EvidentialRegression().loss(torch.ones(2, 3), torch.zeros(2, 1))


def test_evidential_regression_metrics() -> None:
    assert objects_are_equal(EvidentialRegression().metrics(), {"rmse": rmse})


def test_evidential_regression_residuals() -> None:
    assert objects_are_equal(
        EvidentialRegression().residuals(torch.ones(1, 4), torch.tensor([[3.0]])),
        torch.tensor([[2.0]]),
    )


##############################################
#     Tests for EvidentialClassification     #
##############################################


def test_evidential_classification_loss_value() -> None:
    alpha = EvidentialClassification(3).activate_intercept(
        torch.randn(6, 3, generator=make_generator())
    )
    target = torch.tensor([[0.0], [1.0], [2.0], [0.0], [1.0], [2.0]])
    loss = EvidentialClassification(3, weight=0.5).loss(alpha, target).mean()
    assert objects_are_allclose(loss, torch.tensor(1.026628))


def test_evidential_classification_activate() -> None:
    assert objects_are_allclose(
        EvidentialClassification(3).activate(torch.zeros(1, 3)), torch.full((1, 3), 0.693147)
    )


def test_evidential_classification_activate_intercept() -> None:
    assert objects_are_allclose(
        EvidentialClassification(3).activate_intercept(torch.zeros(3)), torch.full((3,), 1.693147)
    )


def test_evidential_classification_predict() -> None:
    assert objects_are_equal(
        EvidentialClassification(2).predict(torch.tensor([[3.0, 1.0]])),
        torch.tensor([[0.75, 0.25]]),
    )


def test_evidential_classification_uncertainty() -> None:
    assert objects_are_equal(
        EvidentialClassification(2).uncertainty(torch.tensor([[3.0, 1.0]])),
        {"epistemic": torch.tensor([[0.5]])},
    )


def test_evidential_classification_validate_target() -> None:
    with pytest.raises(ValueError, match=r"Expected class indices"):
        EvidentialClassification(2).validate_target(torch.tensor([[2.0]]))


def test_evidential_classification_extra_repr() -> None:
    assert EvidentialClassification(2).extra_repr() == "num_classes=2, weight=1.0"


@pytest.mark.parametrize(
    ("args", "kwargs", "match"), [((1,), {}, r"num_classes"), ((2,), {"weight": -1.0}, r"weight")]
)
def test_evidential_classification_invalid(args: tuple, kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EvidentialClassification(*args, **kwargs)


def test_evidential_classification_loss_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        EvidentialClassification(2).loss(torch.ones(2, 3), torch.zeros(2, 1))


def test_evidential_classification_metrics() -> None:
    assert objects_are_equal(EvidentialClassification(2).metrics(), {"accuracy": accuracy})


def test_evidential_classification_residuals() -> None:
    assert objects_are_equal(
        EvidentialClassification(2).residuals(torch.tensor([[3.0, 1.0]]), torch.tensor([[1.0]])),
        torch.tensor([[-0.75, 0.75]]),
    )


def test_evidential_classification_residuals_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected targets of shape|shape"):
        EvidentialClassification(2).residuals(torch.ones(2, 2), torch.zeros(3, 1))

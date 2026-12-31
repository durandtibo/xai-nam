from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.losses import EvidentialClassificationLoss, EvidentialRegressionLoss
from xainam.models import EviNAM
from xainam.tasks import EvidentialClassification, EvidentialRegression

##########################################
#     Tests for EvidentialRegression     #
##########################################


def _parameters() -> torch.Tensor:
    return EvidentialRegression().activate(torch.randn(6, 4, generator=make_generator()))


def test_evidential_regression_loss_matches_the_loss() -> None:
    outputs, target = _parameters(), torch.randn(6, 1, generator=make_generator())
    assert objects_are_allclose(
        EvidentialRegression(weight=0.1, exponent=2.0).loss(outputs, target).mean(),
        EvidentialRegressionLoss(weight=0.1, exponent=2.0)(outputs, target),
    )


def test_evidential_regression_activate_matches_evinam() -> None:
    values = torch.randn(3, 2, 4, generator=make_generator())
    assert objects_are_equal(
        EvidentialRegression().activate(values), EviNAM(2).transform_contributions(values)
    )


def test_evidential_regression_activate_intercept_matches_evinam() -> None:
    model = EviNAM(2)
    with torch.no_grad():
        model.bias.copy_(torch.tensor([1.0, -1.0, 0.5, 2.0]))
    assert objects_are_equal(EvidentialRegression().activate_intercept(model.bias), model.intercept)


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


##############################################
#     Tests for EvidentialClassification     #
##############################################


def test_evidential_classification_loss_matches_the_loss() -> None:
    alpha = EvidentialClassification(3).activate_intercept(
        torch.randn(6, 3, generator=make_generator())
    )
    target = torch.tensor([[0.0], [1.0], [2.0], [0.0], [1.0], [2.0]])
    labels = torch.eye(3).repeat(2, 1)
    assert objects_are_allclose(
        EvidentialClassification(3, weight=0.5).loss(alpha, target).mean(),
        EvidentialClassificationLoss(weight=0.5)(alpha, labels),
    )


def test_evidential_classification_activate_matches_evinam() -> None:
    values = torch.randn(3, 2, 3, generator=make_generator())
    assert objects_are_equal(
        EvidentialClassification(3).activate(values),
        EviNAM(2, num_classes=3).transform_contributions(values),
    )


def test_evidential_classification_activate_intercept_matches_evinam() -> None:
    model = EviNAM(2, num_classes=3)
    with torch.no_grad():
        model.bias.copy_(torch.tensor([1.0, -1.0, 0.5]))
    assert objects_are_equal(
        EvidentialClassification(3).activate_intercept(model.bias), model.intercept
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

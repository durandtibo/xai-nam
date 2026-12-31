from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from xainam.metrics import accuracy
from xainam.tasks import Binary, Multiclass

############################
#     Tests for Binary     #
############################


def test_binary_initialize() -> None:
    target = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    # logit(0.75) = log(3)
    assert objects_are_allclose(Binary().initialize(target), torch.tensor([1.0986122886681098]))


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_binary_initialize_single_class_is_finite(value: float) -> None:
    assert Binary().initialize(torch.full((4, 1), value)).isfinite().all()


def test_binary_loss() -> None:
    values = Binary(2).loss(torch.zeros(3, 2), torch.ones(3, 2))
    assert objects_are_allclose(values, torch.full((3,), 0.6931471805599453))


def test_binary_predict() -> None:
    assert objects_are_equal(Binary().predict(torch.zeros(2, 1)), torch.full((2, 1), 0.5))


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_binary_validate_target(value: float) -> None:
    Binary().validate_target(torch.full((3, 1), value))


@pytest.mark.parametrize("value", [-0.5, 2.0])
def test_binary_validate_target_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected targets in \[0, 1\]"):
        Binary().validate_target(torch.full((3, 1), value))


################################
#     Tests for Multiclass     #
################################


def test_multiclass_sizes() -> None:
    task = Multiclass(3)
    assert task.num_outputs == 3
    assert task.target_width == 1


@pytest.mark.parametrize(
    ("num_classes", "error"), [(1, ValueError), (0, ValueError), (2.0, TypeError)]
)
def test_multiclass_invalid_num_classes(num_classes: int, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"num_classes"):
        Multiclass(num_classes)


def test_multiclass_initialize() -> None:
    target = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    expected = torch.tensor([0.5, 0.5, 1e-6]).log()
    assert objects_are_allclose(Multiclass(3).initialize(target), expected)


def test_multiclass_loss() -> None:
    values = Multiclass(3).loss(torch.zeros(2, 3), torch.tensor([[0.0], [2.0]]))
    assert objects_are_allclose(values, torch.full((2,), 1.0986122886681098))


def test_multiclass_predict() -> None:
    assert objects_are_equal(Multiclass(2).predict(torch.zeros(1, 2)), torch.full((1, 2), 0.5))


def test_multiclass_validate_target() -> None:
    Multiclass(3).validate_target(torch.tensor([[0.0], [2.0]]))


@pytest.mark.parametrize("value", [-1.0, 3.0, 0.5])
def test_multiclass_validate_target_not_a_class(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected class indices in \[0, 3\)"):
        Multiclass(3).validate_target(torch.tensor([[value]]))


def test_multiclass_validate_target_one_hot() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        Multiclass(3).validate_target(torch.eye(3))


def test_binary_loss_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        Binary().loss(torch.zeros(4, 1), torch.zeros(4))


def test_binary_metrics() -> None:
    assert objects_are_equal(Binary().metrics(), {"accuracy": accuracy})


def test_binary_curvature() -> None:
    assert objects_are_equal(Binary().curvature(torch.zeros(2, 1)), torch.full((2, 1), 0.25))


def test_binary_residuals() -> None:
    assert objects_are_equal(
        Binary().residuals(torch.zeros(2, 1), torch.tensor([[1.0], [0.0]])),
        torch.tensor([[0.5], [-0.5]]),
    )


def test_multiclass_loss_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        Multiclass(3).loss(torch.zeros(4, 2), torch.zeros(4, 1))


def test_multiclass_metrics() -> None:
    assert objects_are_equal(Multiclass(3).metrics(), {"accuracy": accuracy})


def test_multiclass_residuals() -> None:
    assert objects_are_equal(
        Multiclass(2).residuals(torch.zeros(1, 2), torch.tensor([[1.0]])),
        torch.tensor([[-0.5, 0.5]]),
    )


def test_multiclass_residuals_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        Multiclass(2).residuals(torch.zeros(2, 2), torch.zeros(2, 2))


def test_multiclass_curvature() -> None:
    with pytest.raises(TypeError, match=r"Multiclass has no curvature"):
        Multiclass(2).curvature(torch.zeros(2, 2))

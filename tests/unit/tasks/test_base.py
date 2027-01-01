from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import make_generator
from xainam.tasks import Task


class _Absolute(Task):
    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (outputs - target).abs().mean(dim=1)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs


##########################
#     Tests for Task     #
##########################


def test_task_sizes() -> None:
    task = _Absolute(3, target_width=2)
    assert task.num_outputs == 3
    assert task.target_width == 2


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_outputs": 0, "target_width": 1}, ValueError, r"num_outputs"),
        ({"num_outputs": 1, "target_width": 0}, ValueError, r"target_width"),
        ({"num_outputs": 1.0, "target_width": 1}, TypeError, r"num_outputs"),
    ],
)
def test_task_invalid_sizes(kwargs: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        _Absolute(**kwargs)


def test_task_validate_target() -> None:
    _Absolute(2, target_width=2).validate_target(torch.zeros(4, 2))


@pytest.mark.parametrize("shape", [(4,), (4, 1), (4, 2, 1)])
def test_task_validate_target_incorrect_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        _Absolute(2, target_width=2).validate_target(torch.zeros(shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_task_validate_target_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        _Absolute(1, target_width=1).validate_target(torch.tensor([[value]]))


def test_task_initialize() -> None:
    assert objects_are_equal(
        _Absolute(3, target_width=1).initialize(torch.ones(4, 1)),
        torch.zeros(3),
    )


def test_task_activate() -> None:
    values = torch.tensor([[[-1.0]]])
    assert _Absolute(1, target_width=1).activate(values) is values


def test_task_activate_intercept() -> None:
    bias = torch.tensor([-1.0])
    assert _Absolute(1, target_width=1).activate_intercept(bias) is bias


def test_task_uncertainty() -> None:
    with pytest.raises(TypeError, match=r"_Absolute has no uncertainty"):
        _Absolute(1, target_width=1).uncertainty(torch.zeros(2, 1))


def test_task_split_batches_without_shuffle() -> None:
    batches = _Absolute(1, target_width=1).split_batches(torch.zeros(5, 1), 2, shuffle=False)
    assert objects_are_equal(
        batches, (torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4]))
    )


def test_task_split_batches_shuffle() -> None:
    batches = _Absolute(1, target_width=1).split_batches(
        torch.zeros(8, 1), 3, generator=make_generator()
    )
    assert objects_are_equal(torch.cat(batches).sort().values, torch.arange(8))


def test_task_split_batches_is_reproducible() -> None:
    task = _Absolute(1, target_width=1)
    assert objects_are_equal(
        task.split_batches(torch.zeros(8, 1), 3, generator=make_generator()),
        task.split_batches(torch.zeros(8, 1), 3, generator=make_generator()),
    )


def test_task_split_batches_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        _Absolute(1, target_width=1).split_batches(torch.zeros(5, 1), 0)


def test_task_initialized() -> None:
    assert _Absolute(1, target_width=1).initialized


def test_task_metrics() -> None:
    assert objects_are_equal(_Absolute(1, target_width=1).metrics(), {})


def test_task_validate_shapes() -> None:
    _Absolute(3, target_width=1).validate_shapes(torch.zeros(4, 3), torch.zeros(4, 1))


@pytest.mark.parametrize("shape", [(4,), (4, 2), (4, 3, 1)])
def test_task_validate_shapes_wrong_outputs(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape \(num_rows, 3\)"):
        _Absolute(3, target_width=1).validate_shapes(torch.zeros(shape), torch.zeros(4, 1))


@pytest.mark.parametrize("shape", [(4,), (3, 1), (4, 2)])
def test_task_validate_shapes_wrong_target(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        _Absolute(3, target_width=1).validate_shapes(torch.zeros(4, 3), torch.zeros(shape))


def test_task_residuals() -> None:
    task = _Absolute(1, target_width=1)
    assert objects_are_equal(
        task.residuals(torch.tensor([[1.0]]), torch.tensor([[3.0]])), torch.tensor([[2.0]])
    )


def test_task_residuals_dtype() -> None:
    task = _Absolute(1, target_width=1)
    residuals = task.residuals(torch.zeros(2, 1, dtype=torch.float64), torch.zeros(2, 1))
    assert residuals.dtype == torch.float64


def test_task_residuals_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        _Absolute(1, target_width=1).residuals(torch.zeros(2, 1), torch.zeros(3, 1))


def test_task_curvature() -> None:
    with pytest.raises(TypeError, match=r"_Absolute has no curvature"):
        _Absolute(1, target_width=1).curvature(torch.zeros(2, 1))

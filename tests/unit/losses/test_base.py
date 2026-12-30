from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import make_generator
from xainam.losses import BaseLoss, MSELoss


class _Sum(BaseLoss):
    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (prediction - target).sum()


##############################
#     Tests for BaseLoss     #
##############################


def test_base_loss_forward() -> None:
    assert objects_are_equal(_Sum()(torch.ones(2, 3), torch.zeros(2, 3)), torch.tensor(6.0))


@pytest.mark.parametrize("shape", [(2,), (2, 3), (3, 1)])
def test_base_loss_shape_mismatch(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(2, 1\)"):
        _Sum()(torch.ones(2, 1), torch.zeros(shape))


def test_base_loss_validate_shapes() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(2, 1\)"):
        _Sum().validate_shapes(torch.ones(2, 1), torch.zeros(2))


def test_base_loss_num_outputs_is_that_of_the_target() -> None:
    assert _Sum().num_outputs is None


def test_base_loss_split_batches_without_shuffle() -> None:
    batches = _Sum().split_batches(torch.zeros(5, 1), 2, shuffle=False)
    assert objects_are_equal(
        batches, (torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4]))
    )


def test_base_loss_split_batches_shuffles_the_rows() -> None:
    batches = _Sum().split_batches(torch.zeros(5, 1), 2, generator=make_generator())
    order = torch.randperm(5, generator=make_generator())
    assert objects_are_equal(batches, order.split(2))


@pytest.mark.parametrize("batch_size", [0, -1])
def test_base_loss_split_batches_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        _Sum().split_batches(torch.zeros(5, 1), batch_size)


def test_base_loss_split_batches_non_integer_batch_size() -> None:
    kwargs: dict[str, Any] = {"batch_size": 1.5}
    with pytest.raises(TypeError, match=r"batch_size"):
        _Sum().split_batches(torch.zeros(5, 1), **kwargs)


def test_base_loss_has_no_mean() -> None:
    assert not hasattr(_Sum(), "compute_mean")


#####################################
#     Tests for validate_target     #
#####################################


@pytest.mark.parametrize("target", [torch.tensor([[-5.0], [5.0]]), torch.zeros(0, 1)])
def test_base_loss_validate_target(target: torch.Tensor) -> None:
    assert MSELoss().validate_target(target) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_base_loss_validate_target_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        MSELoss().validate_target(torch.tensor([[1.0], [value]]))

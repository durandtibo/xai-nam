from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.losses import BaseLoss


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


def test_base_loss_has_no_residuals() -> None:
    assert not hasattr(_Sum(), "compute_residuals")

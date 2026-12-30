from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from xainam.metrics import rmse

##########################
#     Tests for rmse     #
##########################


def test_rmse() -> None:
    assert objects_are_equal(
        rmse(torch.tensor([[1.0], [2.0]]), torch.tensor([[4.0], [6.0]])),
        torch.tensor(3.5355339059327378),
    )


def test_rmse_perfect_prediction() -> None:
    assert objects_are_allclose(rmse(torch.ones(3), torch.ones(3)), torch.tensor(0.0))


@pytest.mark.parametrize(("first", "second"), [((3,), (3, 1)), ((0,), (0,))])
def test_rmse_invalid_shapes(first: tuple[int, ...], second: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected non-empty tensors of the same shape"):
        rmse(torch.zeros(first), torch.zeros(second))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rmse_non_finite_prediction(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite predictions and targets"):
        rmse(torch.tensor([1.0, value]), torch.tensor([1.0, 1.0]))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rmse_non_finite_target(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite predictions and targets"):
        rmse(torch.tensor([1.0, 1.0]), torch.tensor([1.0, value]))

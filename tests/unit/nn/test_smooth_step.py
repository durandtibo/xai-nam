from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from xainam.nn import SmoothStep

################################
#     Tests for SmoothStep     #
################################


def test_smooth_step_values() -> None:
    # -2 / 64 + 3 / 8 + 1 / 2 = 0.84375 at x = 0.25.
    assert objects_are_equal(
        SmoothStep()(torch.tensor([-2.0, -0.5, -0.25, 0.0, 0.25, 0.5, 2.0])),
        torch.tensor([0.0, 0.0, 0.15625, 0.5, 0.84375, 1.0, 1.0]),
    )


def test_smooth_step_gamma() -> None:
    assert objects_are_equal(
        SmoothStep(4.0)(torch.tensor([-2.0, 1.0, 2.0])), torch.tensor([0.0, 0.84375, 1.0])
    )


def test_smooth_step_gradient() -> None:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], requires_grad=True)
    SmoothStep()(x).sum().backward()
    assert objects_are_allclose(x.grad, torch.tensor([0.0, 0.0, 1.5, 0.0, 0.0]))


@pytest.mark.parametrize("device", get_available_devices())
def test_smooth_step_device(device: str) -> None:
    assert SmoothStep()(torch.zeros(2, device=device)).device == torch.device(device)


def test_smooth_step_repr() -> None:
    assert repr(SmoothStep(2)) == "SmoothStep(gamma=2.0)"


@pytest.mark.parametrize("gamma", [0.0, -1.0, float("inf")])
def test_smooth_step_invalid_gamma(gamma: float) -> None:
    with pytest.raises(ValueError, match=r"gamma"):
        SmoothStep(gamma)


##################################################
#     Tests for the dimensions of SmoothStep     #
##################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("shape", [(), (1,), (3,), (2, 3), (2, 3, 4), (2, 3, 4, 5)])
def test_smooth_step_dimensions(device: str, shape: tuple[int, ...]) -> None:
    output = SmoothStep()(torch.ones(shape, device=device))
    assert (output.shape, output.dtype, output.device) == (
        shape,
        torch.float32,
        torch.device(device),
    )

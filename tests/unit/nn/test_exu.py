from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.nn import GroupedExU, ReLUn

################################
#     Tests for GroupedExU     #
################################


def test_grouped_exu_repr() -> None:
    assert repr(GroupedExU(2, 1, 4)) == "GroupedExU(num_groups=2, in_features=1, out_features=4)"


@pytest.mark.parametrize("name", ["weight", "bias"])
def test_grouped_exu_parameter_shape(name: str) -> None:
    assert getattr(GroupedExU(2, 3, 4), name).shape == (2, 3, 4)


def test_grouped_exu_dtype() -> None:
    assert GroupedExU(2, 1, 4, dtype=torch.float64).weight.dtype == torch.float64


@pytest.mark.parametrize("device", get_available_devices())
def test_grouped_exu_device(device: str) -> None:
    layer = GroupedExU(2, 1, 4, device=device)
    assert layer(torch.zeros(5, 2, 1, device=device)).device == torch.device(device)


@pytest.mark.parametrize("name", ["num_groups", "in_features", "out_features"])
def test_grouped_exu_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_groups": 2, "in_features": 3, "out_features": 4} | {name: 0}
    with pytest.raises(ValueError, match=name):
        GroupedExU(**kwargs)


def test_grouped_exu_forward_equals_formula() -> None:
    layer = GroupedExU(3, 2, 5)
    x = torch.randn(4, 3, 2, generator=make_generator())
    weight, bias = layer.weight.detach(), layer.bias.detach()
    expected = (torch.exp(weight) * (x[..., None] - bias)).sum(dim=-2)
    assert objects_are_allclose(layer(x), expected)


def test_grouped_exu_forward_values() -> None:
    layer = GroupedExU(1, 1, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[[0.0, 1.0]]]).log1p())
        layer.bias.copy_(torch.tensor([[[1.0, -1.0]]]))
    # exp(W) = [1, 2] and x - b = [2, 4].
    assert objects_are_allclose(layer(torch.tensor([[[3.0]]])), torch.tensor([[[2.0, 8.0]]]))


def test_grouped_exu_forward_batch_of_one() -> None:
    assert GroupedExU(3, 1, 5)(torch.zeros(1, 3, 1)).shape == (1, 3, 5)


def test_grouped_exu_forward_does_not_modify_input() -> None:
    x = torch.ones(2, 3, 1)
    GroupedExU(3, 1, 5)(x)
    assert objects_are_equal(x, torch.ones(2, 3, 1))


def test_grouped_exu_forward_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(\*, 3, 1\)"):
        GroupedExU(3, 1, 5)(torch.zeros(2, 3))


def test_grouped_exu_reset_parameters_weight_distribution() -> None:
    torch.manual_seed(0)
    weight = GroupedExU(10, 10, 100).weight
    # N(4, 0.5) truncated to [3, 5].
    assert 3.0 <= weight.min().item() < 3.1
    assert 4.9 < weight.max().item() <= 5.0
    assert abs(weight.mean().item() - 4.0) < 0.05


def test_grouped_exu_reset_parameters_bias_distribution() -> None:
    torch.manual_seed(0)
    bias = GroupedExU(10, 10, 100).bias
    # N(0, 0.5) truncated to [-1, 1].
    assert -1.0 <= bias.min().item() < -0.9
    assert 0.9 < bias.max().item() <= 1.0
    assert abs(bias.mean().item()) < 0.05


###########################
#     Tests for ReLUn     #
###########################


def test_relu_n_repr() -> None:
    assert repr(ReLUn(2)) == "ReLUn(max_value=2.0)"


def test_relu_n_forward_default() -> None:
    assert objects_are_equal(
        ReLUn()(torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0])),
        torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]),
    )


def test_relu_n_forward_max_value() -> None:
    assert objects_are_equal(ReLUn(3.0)(torch.tensor([2.0, 4.0])), torch.tensor([2.0, 3.0]))


@pytest.mark.parametrize("max_value", [0.0, -1.0, float("inf"), float("nan")])
def test_relu_n_invalid_max_value(max_value: float) -> None:
    with pytest.raises(ValueError, match=r"max_value"):
        ReLUn(max_value)

from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.nn import GroupedLinear

###################################
#     Tests for GroupedLinear     #
###################################


def test_grouped_linear_repr() -> None:
    assert repr(GroupedLinear(2, 3, 4)) == (
        "GroupedLinear(num_groups=2, in_features=3, out_features=4, bias=True)"
    )


def test_grouped_linear_weight_shape() -> None:
    assert GroupedLinear(2, 3, 4).weight.shape == (2, 3, 4)


def test_grouped_linear_bias_shape() -> None:
    assert GroupedLinear(2, 3, 4).bias.shape == (2, 4)


def test_grouped_linear_without_bias() -> None:
    assert GroupedLinear(2, 3, 4, bias=False).bias is None


def test_grouped_linear_dtype() -> None:
    assert GroupedLinear(2, 3, 4, dtype=torch.float64).weight.dtype == torch.float64


@pytest.mark.parametrize("device", get_available_devices())
def test_grouped_linear_device(device: str) -> None:
    layer = GroupedLinear(2, 3, 4, device=device)
    assert layer(torch.zeros(5, 2, 3, device=device)).device == torch.device(device)


@pytest.mark.parametrize("name", ["num_groups", "in_features", "out_features"])
def test_grouped_linear_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_groups": 2, "in_features": 3, "out_features": 4} | {name: 0}
    with pytest.raises(ValueError, match=name):
        GroupedLinear(**kwargs)


@pytest.mark.parametrize("name", ["num_groups", "in_features", "out_features"])
def test_grouped_linear_size_not_int(name: str) -> None:
    kwargs: dict[str, Any] = {"num_groups": 2, "in_features": 3, "out_features": 4} | {name: 1.5}
    with pytest.raises(TypeError, match=name):
        GroupedLinear(**kwargs)


def test_grouped_linear_bias_not_bool() -> None:
    kwargs: dict[str, Any] = {"bias": 1}
    with pytest.raises(TypeError, match=r"bias"):
        GroupedLinear(2, 3, 4, **kwargs)


def test_grouped_linear_forward_values() -> None:
    layer = GroupedLinear(2, 2, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]]))
        layer.bias.copy_(torch.tensor([[10.0], [20.0]]))
    assert objects_are_equal(
        layer(torch.tensor([[[1.0, 1.0], [1.0, 2.0]]])), torch.tensor([[[13.0], [31.0]]])
    )


@pytest.mark.parametrize("bias", [True, False])
def test_grouped_linear_equals_separate_linear_layers(bias: bool) -> None:
    layer = GroupedLinear(3, 4, 5, bias=bias)
    linears = [torch.nn.Linear(4, 5, bias=bias) for _ in range(3)]
    with torch.no_grad():
        [linear.weight.copy_(layer.weight[i].T) for i, linear in enumerate(linears)]
        [linear.bias.copy_(layer.bias[i]) for i, linear in enumerate(linears) if bias]
    x = torch.randn(7, 3, 4, generator=make_generator())
    expected = torch.stack([linear(x[:, i]) for i, linear in enumerate(linears)], dim=1)
    assert objects_are_allclose(layer(x), expected, atol=1e-6)


def test_grouped_linear_forward_extra_dimensions() -> None:
    assert GroupedLinear(3, 4, 5)(torch.zeros(2, 6, 3, 4)).shape == (2, 6, 3, 5)


def test_grouped_linear_forward_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(\*, 3, 4\)"):
        GroupedLinear(3, 4, 5)(torch.zeros(2, 4, 4))


def test_grouped_linear_reset_parameters_is_uniform_within_bound() -> None:
    torch.manual_seed(0)
    layer = GroupedLinear(10, 16, 100)
    # The bound is 1 / sqrt(16).
    assert 0.249 < layer.weight.abs().max().item() <= 0.25


def test_grouped_linear_reset_parameters_bias_within_bound() -> None:
    torch.manual_seed(0)
    assert GroupedLinear(10, 16, 100).bias.abs().max().item() <= 0.25


def test_grouped_linear_reset_parameters_without_bias() -> None:
    torch.manual_seed(0)
    layer = GroupedLinear(2, 16, 3, bias=False)
    layer.reset_parameters()
    assert layer.bias is None


#####################################################
#     Tests for the dimensions of GroupedLinear     #
#####################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_groups", SIZES)
@pytest.mark.parametrize("in_features", SIZES)
@pytest.mark.parametrize("out_features", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_grouped_linear_dimensions(
    *,
    device: str,
    batch_size: int,
    num_groups: int,
    in_features: int,
    out_features: int,
    mode: bool,
) -> None:
    layer = GroupedLinear(num_groups, in_features, out_features, device=device).train(mode)
    output = layer(torch.ones(batch_size, num_groups, in_features, device=device))
    assert output.shape == (batch_size, num_groups, out_features)
    assert output.dtype == torch.float32
    assert output.device == torch.device(device)


@pytest.mark.parametrize("d1", SIZES)
@pytest.mark.parametrize("d2", SIZES)
def test_grouped_linear_extra_dimensions(d1: int, d2: int) -> None:
    assert GroupedLinear(3, 4, 5)(torch.ones(d1, d2, 3, 4)).shape == (d1, d2, 3, 5)


def test_grouped_select_groups_keeps_the_outputs() -> None:
    torch.manual_seed(0)
    layer = GroupedLinear(3, 2, 4)
    x = torch.rand(5, 3, 2)
    expected = layer.eval()(x)[:, [2, 0]]
    layer.select_groups(torch.tensor([2, 0]))
    assert objects_are_allclose(layer(x[:, [2, 0]]), expected)


def test_grouped_select_groups_sets_the_number_of_groups() -> None:
    layer = GroupedLinear(3, 2, 4)
    layer.select_groups(torch.tensor([1]))
    assert layer.num_groups == 1

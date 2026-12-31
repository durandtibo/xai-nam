from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from xainam.utils.slicing import select_rows

#################################
#     Tests for select_rows     #
#################################


def _linear() -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(2, 3)


def test_select_rows_keeps_the_rows_in_order() -> None:
    layer = _linear()
    expected = layer.weight[[2, 0]].detach().clone()
    select_rows(layer, ["weight"], torch.tensor([2, 0]))
    assert objects_are_equal(layer.weight.detach(), expected)


def test_select_rows_along_a_dimension() -> None:
    layer = _linear()
    expected = layer.weight[:, [1]].detach().clone()
    select_rows(layer, ["weight"], torch.tensor([1]), dim=1)
    assert objects_are_equal(layer.weight.detach(), expected)


@pytest.mark.parametrize("requires_grad", [True, False])
def test_select_rows_keeps_requires_grad(requires_grad: bool) -> None:
    layer = _linear()
    layer.weight.requires_grad_(requires_grad)
    select_rows(layer, ["weight"], torch.tensor([0]))
    assert layer.weight.requires_grad == requires_grad


def test_select_rows_of_a_buffer() -> None:
    module = nn.Module()
    module.register_buffer("values", torch.tensor([1.0, 2.0, 3.0]))
    select_rows(module, ["values"], torch.tensor([1]))
    assert objects_are_equal(dict(module.named_buffers()), {"values": torch.tensor([2.0])})


def test_select_rows_ignores_none() -> None:
    layer = nn.Linear(2, 3, bias=False)
    select_rows(layer, ["bias"], torch.tensor([0]))
    assert layer.bias is None


@pytest.mark.parametrize("device", get_available_devices())
def test_select_rows_index_on_another_device(device: str) -> None:
    layer = _linear().to(device)
    select_rows(layer, ["weight"], torch.tensor([0]))
    assert layer.weight.device == torch.device(device)

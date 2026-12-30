from __future__ import annotations

import pytest
import torch
from coola.utils.tensor import get_available_devices
from torch import nn

from xainam.utils.device import find_device, move_to_module

#################################
#     Tests for find_device     #
#################################


@pytest.mark.parametrize("device", get_available_devices())
def test_find_device_of_the_parameters(device: str) -> None:
    module = nn.Linear(2, 1).to(device)
    assert find_device(module, default=torch.device("cpu")).type == torch.device(device).type


@pytest.mark.parametrize("device", get_available_devices())
def test_find_device_of_the_buffers(device: str) -> None:
    module = nn.Module()
    module.register_buffer("value", torch.zeros(1, device=device))
    assert find_device(module, default=torch.device("cpu")).type == torch.device(device).type


def test_find_device_of_an_empty_module() -> None:
    assert find_device(nn.ReLU(), default=torch.device("meta")) == torch.device("meta")


####################################
#     Tests for move_to_module     #
####################################


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_move_to_module_floating_data_takes_the_dtype(dtype: torch.dtype) -> None:
    module = nn.Linear(2, 1).to(dtype)
    assert move_to_module(torch.zeros(3, 2), module).dtype == dtype


def test_move_to_module_integer_data_keeps_the_dtype() -> None:
    assert move_to_module(torch.zeros(3, dtype=torch.long), nn.Linear(2, 1)).dtype == torch.long


@pytest.mark.parametrize("device", get_available_devices())
def test_move_to_module_device(device: str) -> None:
    data = move_to_module(torch.zeros(3, 2), nn.Linear(2, 1).to(device))
    assert data.device == torch.device(device)


def test_move_to_module_module_without_floating_tensor() -> None:
    module = nn.Module()
    module.register_buffer("count", torch.zeros((), dtype=torch.long))
    data = torch.zeros(3, dtype=torch.float64)
    assert move_to_module(data, module) is data


def test_move_to_module_does_not_move_the_module() -> None:
    module = nn.Linear(2, 1)
    move_to_module(torch.zeros(3, 2, dtype=torch.float64), module)
    assert module.weight.dtype == torch.float32

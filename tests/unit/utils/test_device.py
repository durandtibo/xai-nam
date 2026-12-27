from __future__ import annotations

import pytest
import torch
from coola.utils.tensor import get_available_devices
from torch import nn

from xainam.utils.device import find_device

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

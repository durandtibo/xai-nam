from __future__ import annotations

import pytest
import torch
from coola.utils.tensor import get_available_devices

from xainam.utils.state import check_state_buffer

########################################
#     Tests for check_state_buffer     #
########################################


@pytest.mark.parametrize("device", get_available_devices())
def test_check_state_buffer_same_value(device: str) -> None:
    state = {"size": torch.tensor([1, 2], device=device)}
    assert check_state_buffer(state, "size", torch.tensor([1, 2]), message="other") is None


def test_check_state_buffer_missing_key() -> None:
    assert check_state_buffer({}, "size", torch.tensor(1), message="other") is None


@pytest.mark.parametrize("value", [torch.tensor([2, 1]), torch.tensor([1, 2, 3])])
def test_check_state_buffer_other_value(value: torch.Tensor) -> None:
    with pytest.raises(RuntimeError, match=r"other sizes"):
        check_state_buffer({"size": value}, "size", torch.tensor([1, 2]), message="other sizes")

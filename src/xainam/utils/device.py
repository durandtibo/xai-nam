r"""Contain functions to find the device of a module and to move data to
it."""

from __future__ import annotations

__all__ = ["find_device", "move_to_device", "move_to_module", "supports_float64"]

import itertools
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import nn


def find_device(module: nn.Module, *, default: torch.device) -> torch.device:
    r"""Find the device of a module, from its first parameter or buffer.

    Args:
        module: The module.
        default: The device returned for a module without parameter or
            buffer.

    Returns:
        The device.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.utils.device import find_device
        >>> find_device(nn.Linear(2, 1), default=torch.device("cpu"))
        device(type='cpu')

        ```
    """
    tensor = next(itertools.chain(module.parameters(), module.buffers()), None)
    return default if tensor is None else tensor.device


def supports_float64(device: torch.device) -> bool:
    r"""Indicate if a device can hold ``float64`` tensors.

    Args:
        device: The device.

    Returns:
        ``False`` for MPS, otherwise ``True``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.device import supports_float64
        >>> supports_float64(torch.device("cpu"))
        True

        ```
    """
    return device.type != "mps"


def move_to_device(data: torch.Tensor, module: nn.Module) -> torch.Tensor:
    r"""Move data to the device of a module, keeping their dtype. The
    module is not moved.

    It is for the features given to a model, which are scaled in their
    own precision before they are converted to its dtype. ``float64``
    data stay where they are for a module on a device that cannot hold
    them: the model scales them there, then moves them.

    Args:
        data: The data.
        module: The module, from whose first floating point parameter or
            buffer the device is read.

    Returns:
        The data. It is ``data`` itself if it is already on the device,
            if it cannot be moved there, or if the module has no floating
            point tensor.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.utils.device import move_to_device
        >>> move_to_device(torch.zeros(2, dtype=torch.float64), nn.Linear(2, 1)).dtype
        torch.float64

        ```
    """
    tensors = itertools.chain(module.parameters(), module.buffers())
    reference = next((tensor for tensor in tensors if tensor.is_floating_point()), None)
    if reference is None or (
        data.dtype == torch.float64 and not supports_float64(reference.device)
    ):
        return data
    return data.to(device=reference.device)


def move_to_module(data: torch.Tensor, module: nn.Module) -> torch.Tensor:
    r"""Move data to the device of a module and, for floating point data,
    to its floating point dtype. The module is not moved.

    It is for the functions that take data and a module.

    Args:
        data: The data.
        module: The module, from whose first floating point parameter or
            buffer the device and dtype are read.

    Returns:
        The data on the module. It is ``data`` itself if it is already
            there, or if the module has no floating point tensor.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.utils.device import move_to_module
        >>> move_to_module(torch.zeros(2, dtype=torch.float64), nn.Linear(2, 1)).dtype
        torch.float32

        ```
    """
    tensors = itertools.chain(module.parameters(), module.buffers())
    reference = next((tensor for tensor in tensors if tensor.is_floating_point()), None)
    if reference is None:
        return data
    if data.is_floating_point():
        return data.to(device=reference.device, dtype=reference.dtype)
    return data.to(device=reference.device)

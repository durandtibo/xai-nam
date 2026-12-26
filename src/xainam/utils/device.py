r"""Contain functions to find the device of a module."""

from __future__ import annotations

__all__ = ["find_device"]

import itertools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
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

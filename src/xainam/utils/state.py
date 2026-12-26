r"""Contain functions to check a state dict before it is loaded."""

from __future__ import annotations

__all__ = ["check_state_buffer"]

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping


def check_state_buffer(
    state_dict: Mapping[str, torch.Tensor], key: str, expected: torch.Tensor, *, message: str
) -> None:
    r"""Check that a buffer saved in a state dict has the value of the
    module that loads it.

    It is for the buffers that change how the rest of the state dict is
    read, such as the terms of a model. A state dict without the key is
    left to ``load_state_dict``, which reports it in strict mode.

    Args:
        state_dict: The state dict.
        key: The key of the buffer.
        expected: The value of the buffer of the module.
        message: The error message.

    Raises:
        RuntimeError: if the state dict has another value.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.state import check_state_buffer
        >>> check_state_buffer({"size": torch.tensor(3)}, "size", torch.tensor(3), message="")

        ```
    """
    value = state_dict.get(key)
    if value is not None and not torch.equal(value.cpu(), expected.cpu()):
        raise RuntimeError(message)

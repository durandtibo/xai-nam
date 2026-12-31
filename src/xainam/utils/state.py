r"""Contain functions to check a state dict before it is loaded."""

from __future__ import annotations

__all__ = ["check_state_buffer", "save_config"]

import json
from typing import TYPE_CHECKING

import torch
from coola.jsonable import to_jsonable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import nn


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


def save_config(module: nn.Module, **config: object) -> None:
    r"""Save arguments of a module in its state dict, and check them when
    a state dict is loaded.

    It is for the constructor arguments that change what the weights
    mean and that no shape of a tensor reveals. They are converted with
    ``coola.jsonable.to_jsonable``, for example NumPy scalars, and saved
    as JSON in the ``config`` buffer of the module. A state dict without this
    buffer is left to ``load_state_dict``, which reports it in strict
    mode. It can be called several times on a module, for example by a
    class and its parent: the arguments are merged.

    Args:
        module: The module. It must not have a ``config`` attribute of its
            own.
        config: The arguments, which ``to_jsonable`` can convert.

    Raises:
        TypeError: if a value cannot be converted to JSON.
        ValueError: if a value is a NaN or an infinite float.
        KeyError: if the module already has a ``config`` attribute that
            is not a buffer.

    Example:
        ```pycon
        >>> from torch import nn
        >>> from xainam.utils.state import save_config
        >>> module = nn.Linear(2, 1)
        >>> save_config(module, gamma=1.0)
        >>> save_config(module, size=2)
        >>> bytes(module.state_dict()["config"].tolist())
        b'{"gamma": 1.0, "size": 2}'

        ```
    """
    saved = dict(module.named_buffers(recurse=False)).get("config")
    if saved is not None:
        config = json.loads(bytes(saved.tolist())) | config
    text = json.dumps(to_jsonable(config), sort_keys=True, allow_nan=False)
    value = torch.tensor(list(text.encode()), dtype=torch.uint8)
    if saved is None:
        module.register_buffer("config", value)
        module.register_load_state_dict_pre_hook(_check_config)
    else:
        module.config = value.to(saved.device)


def _check_config(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    *args: object,  # noqa: ARG001
) -> None:
    r"""Check that a state dict has the arguments saved by
    ``save_config``, before it is loaded.

    Args:
        module: The module that loads the state dict.
        state_dict: The state dict.
        prefix: The prefix of the keys of the module.
        args: The other arguments of the hook, which are not used.

    Raises:
        RuntimeError: if the state dict has other arguments.
    """
    config = module.get_buffer("config")
    msg = (
        f"Expected a state_dict saved with {bytes(config.tolist()).decode()} for the "
        f"{type(module).__qualname__}: build the module with the arguments of the saved one"
    )
    check_state_buffer(state_dict, f"{prefix}config", config, message=msg)

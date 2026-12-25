r"""Contain functions to manage the mode of a module."""

from __future__ import annotations

__all__ = ["module_mode"]

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

    from torch import nn


@contextmanager
def module_mode(module: nn.Module) -> Generator[None]:
    r"""Restore the mode (train or eval) of every submodule on exit.

    Args:
        module: The module whose modes are restored.

    Yields:
        ``None``. The modes can be changed while the block runs.

    Example:
        ```pycon
        >>> from torch import nn
        >>> from xainam.utils.mode import module_mode
        >>> module = nn.Linear(4, 2)
        >>> with module_mode(module):
        ...     _ = module.eval()
        ...
        >>> module.training
        True

        ```
    """
    # The modes are saved by module, so a shared submodule is restored once.
    modes = [(submodule, submodule.training) for submodule in module.modules()]
    try:
        yield
    finally:
        for submodule, mode in modes:
            submodule.training = mode

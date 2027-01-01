r"""Contain the evaluation of a module on data, a batch of rows at a
time."""

from __future__ import annotations

__all__ = ["evaluate_batches", "mean_batches"]

from typing import TYPE_CHECKING

import torch

from xainam.utils.device import move_to_device
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@torch.no_grad()
def evaluate_batches(
    module: nn.Module,
    features: torch.Tensor,
    compute: Callable[[torch.Tensor], torch.Tensor],
    *,
    batch_size: int = 4096,
) -> torch.Tensor:
    r"""Compute values for some rows, a batch at a time, so the memory of
    the evaluation does not grow with the number of rows.

    The module is in evaluation mode, without gradients, and its mode is
    restored. Each batch is moved to the device of the module, so the
    data can stay on another device.

    Args:
        module: The module.
        features: The rows, of shape ``(num_rows, num_features)``.
        compute: The function that computes the values of a batch, with
            one row per row of the batch.
        batch_size: The number of rows evaluated at once.

    Returns:
        The values of all the rows, on the device of ``features``.

    Raises:
        TypeError: if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.batching import evaluate_batches
        >>> module = torch.nn.Linear(2, 1)
        >>> evaluate_batches(module, torch.zeros(5, 2), module, batch_size=2).shape
        torch.Size([5, 1])

        ```
    """
    validate_positive_int(batch_size, name="batch_size")
    with module_mode(module):
        module.eval()
        return torch.cat(
            [
                compute(move_to_device(batch, module)).to(features.device)
                for batch in features.split(batch_size)
            ]
        )


@torch.no_grad()
def mean_batches(
    module: nn.Module,
    features: torch.Tensor,
    compute: Callable[[torch.Tensor], torch.Tensor],
    *,
    batch_size: int = 4096,
) -> torch.Tensor:
    r"""Average over some rows the values that a function computes a batch
    at a time.

    It evaluates the module as ``evaluate_batches``, but only keeps the
    running sum of the batches.

    Args:
        module: The module.
        features: The rows, of shape ``(num_rows >= 1, num_features)``.
        compute: The function that computes the values of a batch, with
            one row per row of the batch.
        batch_size: The number of rows evaluated at once.

    Returns:
        The means, of the shape of the values of a row, in their dtype
            promoted to at least ``float32``, on the device of
            ``features``.

    Raises:
        TypeError: if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.batching import mean_batches
        >>> module = torch.nn.Identity()
        >>> mean_batches(module, torch.tensor([[1.0], [3.0]]), module, batch_size=1)
        tensor([2.])

        ```
    """
    validate_positive_int(batch_size, name="batch_size")
    with module_mode(module):
        module.eval()
        sums = (
            _sum_rows(compute(move_to_device(batch, module)).to(features.device))
            for batch in features.split(batch_size)
        )
        total = next(sums)
        for summed in sums:
            total += summed
    return total / len(features)


def _sum_rows(values: torch.Tensor) -> torch.Tensor:
    r"""Sum the values of a batch over its rows, in at least ``float32``.

    Args:
        values: The values, of shape ``(batch_size, *shape)``.

    Returns:
        The sums, of shape ``shape``.
    """
    return values.to(torch.promote_types(values.dtype, torch.float32)).sum(dim=0)

r"""Contain the reduction of the loss of the rows."""

from __future__ import annotations

__all__ = ["weighted_mean_loss"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def weighted_mean_loss(loss: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    r"""Average the loss of the rows, each one multiplied by its weight.

    Args:
        loss: The loss of each row, of shape ``(num_rows,)``.
        weight: The weight of each row, of shape ``(num_rows,)``, or
            ``None`` to give every row the weight 1. It can be on another
            device or have another dtype than ``loss``.

    Returns:
        The mean over the rows of ``weight * loss``, a scalar. The sum is
            not divided by the sum of the weights.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.loss import weighted_mean_loss
        >>> weighted_mean_loss(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 0.5]))
        tensor(2.)

        ```
    """
    if weight is None:
        return loss.mean()
    return (loss * weight.to(loss)).mean()

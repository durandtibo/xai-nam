r"""Contain the regression metrics."""

from __future__ import annotations

__all__ = ["rmse"]

import torch


def rmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Compute the root mean squared error over all the elements.

    Args:
        prediction: The predictions.
        target: The targets, with the same shape.

    Returns:
        A scalar tensor, in the dtype of the inputs promoted to at least
            ``float32``.

    Raises:
        ValueError: if the shapes differ, if the tensors are empty, or
            if a prediction or a target is NaN or infinite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.metrics import rmse
        >>> rmse(torch.tensor([1.0, 5.0]), torch.tensor([1.0, 1.0]))
        tensor(2.8284)

        ```
    """
    if prediction.shape != target.shape or prediction.numel() == 0:
        msg = (
            "Expected non-empty tensors of the same shape but received "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)
    if not (torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        msg = "Expected finite predictions and targets but received NaN or infinite values"
        raise ValueError(msg)
    dtype = torch.promote_types(torch.promote_types(prediction.dtype, target.dtype), torch.float32)
    return torch.sqrt(torch.mean((prediction.to(dtype) - target.to(dtype)) ** 2))

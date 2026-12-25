r"""Contain the regression losses."""

from __future__ import annotations

__all__ = ["MSELoss"]

from typing import TYPE_CHECKING

from torch.nn import functional

from xainam.losses.base import BaseLoss

if TYPE_CHECKING:
    import torch


class MSELoss(BaseLoss):
    r"""Implement the mean squared error.

    Shape:
        - Prediction: ``(batch_size, num_outputs)``.
        - Target: ``(batch_size, num_outputs)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> MSELoss()(torch.tensor([[1.0], [3.0]]), torch.zeros(2, 1))
        tensor(5.)

        ```
    """

    def compute_residuals(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute what the predictions do not explain, on the scale of
        the targets.

        Args:
            prediction: The predictions of the model.
            target: The targets, with the same shape.

        Returns:
            ``target - prediction``, with the shape of the inputs.
        """
        return target - prediction

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return functional.mse_loss(prediction, target)

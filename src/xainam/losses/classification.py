r"""Contain the classification losses."""

from __future__ import annotations

__all__ = ["BCEWithLogitsLoss"]

import torch
from torch.nn import functional

from xainam.losses.base import BaseLoss


class BCEWithLogitsLoss(BaseLoss):
    r"""Implement the binary cross entropy of logits.

    The predictions of an additive model are on the scale of the link
    function, so they are logits.

    Shape:
        - Prediction: ``(batch_size, num_outputs)`` logits.
        - Target: ``(batch_size, num_outputs)`` probabilities or labels,
            floating point values in ``[0, 1]``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import BCEWithLogitsLoss
        >>> BCEWithLogitsLoss()(torch.zeros(2, 1), torch.ones(2, 1))
        tensor(0.6931)

        ```
    """

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are probabilities or labels.

        Args:
            target: The targets.

        Raises:
            ValueError: if a target is not in ``[0, 1]``.
        """
        super().validate_target(target)
        if ((target < 0) | (target > 1)).any():
            msg = "Expected targets in [0, 1]"
            raise ValueError(msg)

    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Compute the predicted probabilities.

        Args:
            prediction: The logits of the model.

        Returns:
            ``sigmoid(prediction)``.
        """
        return torch.sigmoid(prediction)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return functional.binary_cross_entropy_with_logits(prediction, target)

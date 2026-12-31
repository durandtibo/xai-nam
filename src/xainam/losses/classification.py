r"""Contain the classification losses."""

from __future__ import annotations

__all__ = ["BCEWithLogitsLoss", "CrossEntropyLoss"]

import torch
from coola.validation import validate_ge, validate_in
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


class CrossEntropyLoss(BaseLoss):
    r"""Implement the cross entropy of the logits of several classes, of
    which a row has one.

    The predictions of an additive model are on the scale of the link
    function, so they are logits, one per class. The loss is the mean
    over the rows. For classes that are not exclusive, use
    ``BCEWithLogitsLoss``.

    Shape:
        - Prediction: ``(batch_size, num_classes)`` logits, with at
          least two classes.
        - Target: ``(batch_size, num_classes)`` probabilities, floating
          point values in ``[0, 1]`` that sum to one in each row, such
          as one-hot labels.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import CrossEntropyLoss
        >>> target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        >>> CrossEntropyLoss()(torch.zeros(2, 3), target)
        tensor(1.0986)

        ```
    """

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the logits and the targets.

        Args:
            prediction: The logits of the model.
            target: The targets.

        Raises:
            ValueError: if ``prediction`` and ``target`` do not have the
                same shape ``(batch_size, num_classes)``, with at least
                two classes.
        """
        super().validate_shapes(prediction, target)
        # With a single class, the loss would be zero for any prediction.
        validate_in(prediction.ndim, (2,), name="prediction.ndim")
        validate_ge(prediction.shape[1], 2, name="number of classes")

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are probabilities of classes.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_samples, num_classes)`` with at least two
                classes, if a value is not in ``[0, 1]``, or if a row
                does not sum to one.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.losses import CrossEntropyLoss
            >>> CrossEntropyLoss().validate_target(torch.tensor([[0.0, 1.0]]))

            ```
        """
        super().validate_target(target)
        validate_in(target.ndim, (2,), name="target.ndim")
        validate_ge(target.shape[1], 2, name="number of classes")
        total = target.float().sum(dim=1)
        if ((target < 0) | (target > 1)).any() or not torch.allclose(
            total, torch.ones_like(total), rtol=0.0, atol=1e-4
        ):
            msg = "Expected target probabilities in [0, 1] that sum to one in each row"
            raise ValueError(msg)

    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Compute the predicted probabilities.

        Args:
            prediction: The logits of the model.

        Returns:
            ``softmax(prediction)`` over the classes.
        """
        return torch.softmax(prediction, dim=1)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return functional.cross_entropy(prediction, target)

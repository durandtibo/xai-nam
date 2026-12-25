r"""Contain the base class of the losses."""

from __future__ import annotations

__all__ = ["BaseLoss"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    import torch


class BaseLoss(nn.Module, ABC):
    r"""Define the base class of the losses.

    A loss compares the predictions of a model with the targets and
    returns a scalar: the mean over all the elements. The predictions and
    the targets must have the same shape, so no accidental broadcasting
    happens. A loss with other shapes, such as a distributional or a
    survival loss, overrides ``validate_shapes``.

    ``num_outputs`` is the number of outputs that the model needs, or
    ``None`` for one output per column of the targets. A loss whose
    residuals are defined also implements ``compute_residuals``, the
    capability ``HasResiduals``, which ``train_gaminet`` requires.

    Raises:
        ValueError: by ``forward`` if the shapes are not accepted by
            ``validate_shapes``.

    Shape:
        - Prediction: ``(batch_size, num_outputs)``.
        - Target: ``(batch_size, num_outputs)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> MSELoss()(torch.ones(2, 1), torch.zeros(2, 1))
        tensor(1.)

        ```
    """

    num_outputs: int | None = None

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the loss.

        Args:
            prediction: The predictions of the model.
            target: The targets.

        Returns:
            The mean loss.

        Raises:
            ValueError: if the shapes of ``prediction`` and ``target``
                are not accepted by ``validate_shapes``.
        """
        self.validate_shapes(prediction, target)
        return self.compute_loss(prediction, target)

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The predictions of the model.
            target: The targets.

        Raises:
            ValueError: if ``prediction`` and ``target`` do not have the
                same shape.
        """
        if prediction.shape != target.shape:
            msg = (
                f"Expected a target of shape {tuple(prediction.shape)} like the prediction "
                f"but received {tuple(target.shape)}"
            )
            raise ValueError(msg)

    @abstractmethod
    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the loss of predictions and targets whose shapes have
        been validated.

        Args:
            prediction: The predictions of the model.
            target: The targets.

        Returns:
            The mean loss.
        """

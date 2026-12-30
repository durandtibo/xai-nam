r"""Contain the base class of the losses."""

from __future__ import annotations

__all__ = ["BaseLoss"]

from abc import ABC, abstractmethod

import torch
from torch import nn

from xainam.utils.validation import validate_positive_int


class BaseLoss(nn.Module, ABC):
    r"""Define the base class of the losses.

    A loss compares the predictions of a model with the targets and
    returns a scalar: the mean over all the elements. The predictions and
    the targets must have the same shape, so no accidental broadcasting
    happens. A loss with other shapes, such as a distributional or a
    survival loss, overrides ``validate_shapes``.

    ``num_outputs`` is the number of outputs that the model needs, or
    ``None`` for one output per column of the targets; ``fit`` checks
    it against ``model.num_outputs``. A likelihood loss also implements
    ``compute_mean``, the mean of the target that the predictions
    describe: the capability ``HasMean``, which ``train_gaminet``
    requires.
    ``split_batches`` chooses the rows of each batch of ``fit``. A loss
    that compares rows with each other, such as ``CoxTimeLoss``,
    overrides it to keep these rows together.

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

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the loss can use the values of the targets.

        The values are read, so ``forward`` does not call this method:
        the tools that receive data, such as ``fit``, call it once. A
        loss with a narrower domain overrides it.

        Args:
            target: The targets.

        Raises:
            ValueError: if a target is NaN or infinite.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.losses import MSELoss
            >>> MSELoss().validate_target(torch.zeros(5, 1))

            ```
        """
        if not torch.isfinite(target).all():
            msg = "Expected finite targets but received NaN or infinite values"
            raise ValueError(msg)

    def split_batches(
        self,
        target: torch.Tensor,
        batch_size: int,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""Split the rows of the targets into batches.

        Args:
            target: The targets, with one row per sample.
            batch_size: The number of rows of a batch. The last batch
                can be smaller.
            shuffle: Whether to shuffle the rows.
            generator: The CPU generator of the shuffling.

        Returns:
            The indices of the rows of each batch, on the CPU. Each row
                is in exactly one batch.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.losses import MSELoss
            >>> MSELoss().split_batches(torch.zeros(5, 1), 2, shuffle=False)
            (tensor([0, 1]), tensor([2, 3]), tensor([4]))

            ```
        """
        validate_positive_int(batch_size, name="batch_size")
        order = (
            torch.randperm(len(target), generator=generator)
            if shuffle
            else torch.arange(len(target))
        )
        return order.split(batch_size)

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

r"""Contain the base class of the tasks."""

from __future__ import annotations

__all__ = ["Task"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import nn

from xainam.utils.validation import validate_positive_int, validate_target_shape

if TYPE_CHECKING:
    from collections.abc import Callable


class Task(nn.Module, ABC):
    r"""Define the base class of the tasks.

    A task says what the target of a model is, and how the outputs of
    the model, on the link scale, are trained and read:

    - ``validate_target`` checks the targets, once, before training.
    - ``initialize`` gives the initial intercept of a model.
    - ``activate`` and ``activate_intercept`` transform the
      contributions and the intercept of a model before they are added.
    - ``loss`` compares outputs and targets, with one value per row, so
      that rows can be weighted. It reads no value in Python, so it
      compiles.
    - ``predict`` gives the mean of the target, in its own units.
    - ``metrics`` gives the metrics that ``fit`` computes by default.
    - ``residuals`` gives what remains to be explained.
    - ``curvature`` gives the second derivative of the loss, for the
      tasks that have one.
    - ``uncertainty`` gives the uncertainty of the predictions, for the
      tasks that have one.

    Another loss is a subclass that overrides ``loss``.

    Args:
        num_outputs: The number of outputs that the model needs.
        target_width: The number of columns of the target.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1.

    Shape:
        - Outputs: ``(num_rows, num_outputs)``.
        - Target: ``(num_rows, target_width)``.
        - Loss: ``(num_rows,)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Regression
        >>> task = Regression()
        >>> task.loss(torch.ones(2, 1), torch.zeros(2, 1))
        tensor([1., 1.])

        ```
    """

    def __init__(self, num_outputs: int, *, target_width: int) -> None:
        super().__init__()
        validate_positive_int(num_outputs, name="num_outputs")
        validate_positive_int(target_width, name="target_width")
        self.num_outputs = num_outputs
        self.target_width = target_width

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the targets before training.

        The values are read, so ``loss`` does not call this method. A
        task with a narrower domain overrides it.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, target_width)`` or has a NaN or infinite
                value.
        """
        validate_target_shape(target, (len(target), self.target_width))
        if not torch.isfinite(target).all():
            msg = "Expected finite targets but received NaN or infinite values"
            raise ValueError(msg)

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the initial intercept from the training targets.

        A task overrides it to start at the link of the mean target, and
        to set what else its loss needs from the data.

        Args:
            target: The training targets.

        Returns:
            The initial value of the intercept parameter, of shape
                ``(num_outputs,)``, on the device of ``target``. Zero in
                the base class.
        """
        return torch.zeros(self.num_outputs, device=target.device)

    @property
    def initialized(self) -> bool:
        r"""Indicate if the task has what its loss needs from the data.

        It is ``True`` unless ``initialize`` has to set more than the
        intercept.
        """
        return True

    def validate_shapes(self, outputs: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the arguments of ``loss``.

        Without this check, a wrong shape would be broadcast silently. It
        reads no value, so it compiles.

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Raises:
            ValueError: if the shapes are not
                ``(num_rows, num_outputs)`` and
                ``(num_rows, target_width)``.
        """
        if outputs.ndim != 2 or outputs.shape[1] != self.num_outputs:
            msg = (
                f"Expected outputs of shape (num_rows, {self.num_outputs}) but received "
                f"{tuple(outputs.shape)}"
            )
            raise ValueError(msg)
        validate_target_shape(target, (outputs.shape[0], self.target_width))

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        r"""Return the metrics of the task.

        Each takes the predictions of ``predict`` and the targets.

        Returns:
            The metrics by name. Empty in the base class.
        """
        return {}

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the difference between the targets and the
        predictions.

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Returns:
            ``target - predict(outputs)``, of shape
                ``(num_rows, width)``.

        Raises:
            ValueError: if the shapes are wrong (see
                ``validate_shapes``).
            TypeError: if the task has no residual.
        """
        self.validate_shapes(outputs, target)
        return target.to(outputs.dtype) - self.predict(outputs)

    def curvature(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the second derivative of the loss of each row with
        respect to its output.

        Args:
            outputs: The outputs of the model.

        Returns:
            The curvatures, of the shape of ``outputs``.

        Raises:
            TypeError: if the task has no curvature.
        """
        msg = (
            f"The task {type(self).__qualname__} has no curvature for outputs of shape "
            f"{tuple(outputs.shape)}"
        )
        raise TypeError(msg)

    def activate(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Transform the contributions of the terms before they are
        added.

        Args:
            contributions: The contributions, of shape
                ``(num_rows, num_terms, num_outputs)``.

        Returns:
            The contributions, unchanged in the base class.
        """
        return contributions

    def activate_intercept(self, bias: torch.Tensor) -> torch.Tensor:
        r"""Transform the intercept parameter into the intercept.

        Args:
            bias: The intercept parameter, of shape ``(num_outputs,)``.

        Returns:
            The intercept, unchanged in the base class.
        """
        return bias

    @abstractmethod
    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the loss of each row.

        The values are not checked here (see ``validate_target``), the
        shapes are (see ``validate_shapes``).

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Returns:
            The losses, of shape ``(num_rows,)``. Their mean is the loss
                of the rows.

        Raises:
            ValueError: if the shapes are wrong (see
                ``validate_shapes``).
        """

    @abstractmethod
    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the predictions in the units of the target.

        Args:
            outputs: The outputs of the model.

        Returns:
            The predictions, of shape ``(num_rows, width)``.
        """

    def uncertainty(self, outputs: torch.Tensor) -> dict[str, torch.Tensor]:
        r"""Compute the uncertainty of the predictions.

        Args:
            outputs: The outputs of the model.

        Returns:
            The uncertainties by kind, each of shape
                ``(num_rows, width)``.

        Raises:
            TypeError: if the task has no uncertainty.
        """
        msg = (
            f"The task {type(self).__qualname__} has no uncertainty for outputs of shape "
            f"{tuple(outputs.shape)}"
        )
        raise TypeError(msg)

    def split_batches(
        self,
        target: torch.Tensor,
        batch_size: int,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""Split the rows of the targets into batches.

        A task that compares rows with each other overrides it to keep
        these rows together.

        Args:
            target: The targets, with one row per sample.
            batch_size: The number of rows of a batch. The last batch
                can be smaller.
            shuffle: Whether to shuffle the rows.
            generator: The CPU generator of the shuffling.

        Returns:
            The indices of the rows of each batch, on the CPU.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.tasks import Regression
            >>> Regression().split_batches(torch.zeros(5, 1), 2, shuffle=False)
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

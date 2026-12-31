r"""Contain the regression task."""

from __future__ import annotations

__all__ = ["Regression"]

from typing import TYPE_CHECKING

import torch

from xainam.metrics import rmse
from xainam.tasks.base import Task

if TYPE_CHECKING:
    from collections.abc import Callable


class Regression(Task):
    r"""Implement the regression of one or several targets, trained with
    the squared error.

    The outputs are the means of the targets. The intercept starts at the
    mean of each target.

    Args:
        num_targets: The number of targets.

    Raises:
        TypeError: if ``num_targets`` is not an integer.
        ValueError: if ``num_targets`` is lower than 1.

    Shape:
        - Outputs: ``(num_rows, num_targets)``.
        - Target: ``(num_rows, num_targets)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Regression
        >>> task = Regression()
        >>> task.initialize(torch.tensor([[1.0], [3.0]]))
        tensor([2.])

        ```
    """

    def __init__(self, num_targets: int = 1) -> None:
        super().__init__(num_targets, target_width=num_targets)

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        return target.to(torch.get_default_dtype()).mean(dim=0)

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        return (outputs - target).square().mean(dim=1)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"rmse": rmse}

    def curvature(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the curvature of half the squared error, for noise
        of unit variance.

        Args:
            outputs: The outputs of the model.

        Returns:
            Ones, of the shape of ``outputs``.
        """
        return torch.ones_like(outputs)

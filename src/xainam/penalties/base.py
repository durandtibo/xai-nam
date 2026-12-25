r"""Contain the base class of the penalties."""

from __future__ import annotations

__all__ = ["BasePenalty"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge
from torch import nn

if TYPE_CHECKING:
    import torch


class BasePenalty(nn.Module, ABC):
    r"""Define the base class of the penalties.

    A penalty computes a scalar that is added to the loss. It only uses
    the model and its contributions, so it works for every additive
    model.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> from xainam.penalties import OutputPenalty
        >>> OutputPenalty(0.1).weight
        0.1

        ```
    """

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        validate_finite(weight, name="weight")
        validate_ge(weight, 0.0, name="weight")
        self.weight = float(weight)

    def extra_repr(self) -> str:
        return f"weight={self.weight}"

    def forward(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the weighted penalty.

        Args:
            model: The model.
            contributions: The contributions of the model on a batch, of
                shape ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The penalty multiplied by ``weight``.

        Raises:
            ValueError: if ``contributions`` does not have 3 dimensions.
        """
        if contributions.ndim != 3:
            msg = (
                "Expected contributions of shape (batch_size, num_terms, num_outputs) "
                f"but received {tuple(contributions.shape)}"
            )
            raise ValueError(msg)
        return self.weight * self.compute_penalty(model, contributions)

    def proximal_step(self, model: nn.Module, step_size: float) -> None:
        r"""Apply the proximal operator of the penalty, for the penalties
        optimized this way.

        It is called after each optimizer step. It does nothing by
        default.

        Args:
            model: The model.
            step_size: The step size of the optimizer.
        """

    @abstractmethod
    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: The model.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The penalty.
        """

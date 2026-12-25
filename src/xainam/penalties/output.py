r"""Contain the output penalty."""

from __future__ import annotations

__all__ = ["OutputPenalty"]

from typing import TYPE_CHECKING

from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class OutputPenalty(BasePenalty):
    r"""Penalize the mean squared value of the contributions, which
    pushes the terms that do not help towards zero.

    It is the output penalty of the Neural Additive Models: the mean
    over the batch, the terms and the outputs of the squared
    contributions. In the reference code, the contributions are computed
    without dropout. Here, they are the ones passed to ``forward``,
    usually those of the training step.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.penalties import OutputPenalty
        >>> penalty = OutputPenalty(weight=0.5)
        >>> penalty(torch.nn.Identity(), torch.full((2, 3, 1), 2.0))
        tensor(2.)

        ```
    """

    def compute_penalty(
        self,
        model: nn.Module,  # noqa: ARG002
        contributions: torch.Tensor,
    ) -> torch.Tensor:
        return contributions.square().mean()

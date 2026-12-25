r"""Contain the smoothness penalty of the splines."""

from __future__ import annotations

__all__ = ["SmoothnessPenalty"]

from typing import TYPE_CHECKING

from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class SmoothnessPenalty(BasePenalty):
    r"""Penalize the integral of the squared second derivative of the
    shape functions, summed over the terms and the outputs.

    It is the smoothing penalty of the spline models. The model must have
    a ``compute_roughness`` method, like ``SplineNAM``. The same weight
    is used for all the terms.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import SplineNAM
        >>> from xainam.penalties import SmoothnessPenalty
        >>> model = SplineNAM(num_features=2)
        >>> penalty = SmoothnessPenalty(weight=0.1)
        >>> penalty(model, torch.zeros(4, 2, 1)).shape
        torch.Size([])

        ```
    """

    def compute_penalty(
        self,
        model: nn.Module,
        contributions: torch.Tensor,  # noqa: ARG002
    ) -> torch.Tensor:
        compute_roughness = getattr(model, "compute_roughness", None)
        if compute_roughness is None:
            msg = f"{type(model).__name__} has no compute_roughness method"
            raise TypeError(msg)
        return compute_roughness().sum()

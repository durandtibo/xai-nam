r"""Contain the smoothness penalty of the splines."""

from __future__ import annotations

__all__ = ["SmoothnessPenalty"]

from typing import TYPE_CHECKING

import torch

from xainam.penalties.base import BasePenalty
from xainam.utils.capabilities import HasRoughness, require_capability

if TYPE_CHECKING:
    from torch import nn


class SmoothnessPenalty(BasePenalty):
    r"""Penalize the integral of the squared second derivative of the
    shape functions, summed over the terms and the outputs.

    It is the smoothing penalty of the spline models. The model must
    contain modules with a ``compute_roughness`` method, such as the
    ``SplineShapeModule`` of ``SplineNAM``; their roughness is summed.
    The same weight is used for all the terms.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.
        TypeError: by ``forward`` if the model has no module
            with a ``compute_roughness`` method.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import SplineNAM
        >>> from xainam.penalties import SmoothnessPenalty
        >>> from xainam.tasks import Regression
        >>> model = SplineNAM(num_features=2, task=Regression())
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
        r"""Compute the unweighted penalty.

        Args:
            model: A model with spline shape functions.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The sum of the roughness of the shape functions.

        Raises:
            TypeError: if the model has no module with a
                ``compute_roughness`` method.
        """
        require_capability(model, HasRoughness)
        roughness: list[torch.Tensor] = [
            module.compute_roughness().sum()
            for module in model.modules()
            if isinstance(module, HasRoughness)
        ]
        return torch.stack(roughness).sum()

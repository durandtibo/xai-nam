r"""Contain the smoothness penalty of the splines."""

from __future__ import annotations

__all__ = ["SmoothnessPenalty"]

from typing import TYPE_CHECKING, cast

from coola.validation import validate_isinstance

from xainam.models import AdditiveModel
from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class SmoothnessPenalty(BasePenalty):
    r"""Penalize the integral of the squared second derivative of the
    shape functions, summed over the terms and the outputs.

    It is the smoothing penalty of the spline models. It sums the
    ``roughness`` of the terms of the model, which is zero for a term
    that has none, such as the terms of a ``NAM``. The same weight is
    used for all the terms.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.
        TypeError: by ``forward`` if the model is not an
            ``AdditiveModel``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import SplineNAM
        >>> from xainam.penalties import SmoothnessPenalty
        >>> from xainam.tasks import Regression
        >>> model = SplineNAM(schema=Schema.numeric(2), task=Regression())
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
            model: An additive model.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The sum of the roughness of the shape functions.

        Raises:
            TypeError: if the model is not an ``AdditiveModel``.
        """
        validate_isinstance(model, AdditiveModel, name="model")
        return cast("AdditiveModel", model).roughness().sum()

r"""Contain the shape curves of an additive model."""

from __future__ import annotations

__all__ = ["ShapeCurve", "shape_curves"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from xainam.utils.contributions import compute_mean_contributions
from xainam.utils.missing import compute_observed_range
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_features, validate_positive_int

if TYPE_CHECKING:
    from xainam.models import BaseAdditiveModel
    from xainam.training import Ensemble


@dataclass(frozen=True)
class ShapeCurve:
    r"""Define the learned function of one feature.

    Attributes:
        feature: The index of the feature.
        x: The values of the feature, increasing, of shape
            ``(num_points,)``.
        y: The centered contribution at each value, of shape
            ``(num_points, num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import ShapeCurve
        >>> curve = ShapeCurve(feature=0, x=torch.linspace(0, 1, 5), y=torch.zeros(5, 1))
        >>> curve.y.shape
        torch.Size([5, 1])

        ```
    """

    feature: int
    x: torch.Tensor
    y: torch.Tensor


@torch.no_grad()
def shape_curves(
    model: BaseAdditiveModel | Ensemble, data: torch.Tensor, *, num_points: int = 100
) -> list[ShapeCurve]:
    r"""Compute the learned function of each main effect on a regular
    grid.

    The interaction terms of the model are skipped.

    The grid of a feature goes from its minimum to its maximum in
    ``data``, in the space of the model inputs (scaled features if the
    data were scaled). Missing values (NaN) are ignored. The model is
    evaluated without dropout, and each curve is centered on ``data``.

    Args:
        model: The model.
        data: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        num_points: The number of points of each grid.

    Returns:
        One curve per main effect, in the order of ``model.terms``.

    Raises:
        TypeError: if ``num_points`` is not an integer.
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)`` or has no sample, if a feature
            has no observed value, or if ``num_points`` is lower than
            1.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import shape_curves
        >>> from xainam.models import NAM
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> curves = shape_curves(model, data, num_points=5)
        >>> len(curves), curves[0].x.shape, curves[0].y.shape
        (3, torch.Size([5]), torch.Size([5, 1]))

        ```
    """
    validate_positive_int(num_points, name="num_points")
    validate_features(data, model.num_features, min_samples=1)
    means = compute_mean_contributions(model, data)
    steps = torch.linspace(0.0, 1.0, num_points, dtype=data.dtype, device=data.device)
    low, high = compute_observed_range(data)
    grid = low + steps[:, None] * (high - low)
    with module_mode(model):
        model.eval()
        # A main effect only depends on its own feature, so all the curves come from one pass.
        contributions = model(grid).contributions
    contributions = (contributions - means).to(contributions.dtype)
    return [
        ShapeCurve(feature=term[0], x=grid[:, term[0]], y=contributions[:, i])
        for i, term in enumerate(model.terms)
        if len(term) == 1
    ]

r"""Contain the feature importance of an additive model."""

from __future__ import annotations

__all__ = ["feature_importance"]

from typing import TYPE_CHECKING

import torch

from xainam.explain.utils import check_explainable
from xainam.utils.mode import module_mode

if TYPE_CHECKING:
    from xainam.models import BaseAdditiveModel
    from xainam.training import Ensemble


@torch.no_grad()
def feature_importance(model: BaseAdditiveModel | Ensemble, data: torch.Tensor) -> torch.Tensor:
    r"""Compute the importance of each term: the mean absolute value of
    its centered contribution on the data.

    Args:
        model: A centered model.
        data: The features, of shape ``(num_samples, num_features)``.

    Returns:
        The importance, of shape ``(num_terms, num_outputs)``, in the
            order of ``model.terms``.

    Raises:
        RuntimeError: if the model is not centered.
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)`` or has no sample.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import feature_importance
        >>> from xainam.models import NAM
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> model.center(data)
        >>> feature_importance(model, data).shape
        torch.Size([3, 1])

        ```
    """
    check_explainable(model, data)
    with module_mode(model):
        model.eval()
        contributions = model(data).contributions
    return contributions.abs().mean(dim=0)

r"""Contain the statistics of the contributions of an additive model."""

from __future__ import annotations

__all__ = ["compute_mean_contributions"]

from typing import TYPE_CHECKING

import torch

from xainam.utils.mode import module_mode

if TYPE_CHECKING:
    from torch import nn


@torch.no_grad()
def compute_mean_contributions(model: nn.Module, data: torch.Tensor) -> torch.Tensor:
    r"""Compute the mean contribution of each term over some data.

    The model is evaluated without dropout, and its mode is restored.
    Subtracting these means from the contributions centers them on the
    data.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The features, of shape
            ``(num_samples, num_features)``. They are processed in one
            batch.

    Returns:
        The means, of shape ``(num_terms, num_outputs)``, in the dtype
            of the contributions promoted to at least ``float32``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.utils.contributions import compute_mean_contributions
        >>> compute_mean_contributions(NAM(num_features=3), torch.zeros(5, 3)).shape
        torch.Size([3, 1])

        ```
    """
    with module_mode(model):
        model.eval()
        contributions = model(data).contributions
    dtype = torch.promote_types(contributions.dtype, torch.float32)
    return contributions.to(dtype).mean(dim=0)

r"""Contain the statistics of the contributions of an additive model."""

from __future__ import annotations

__all__ = ["compute_contributions_in_batches", "compute_mean_contributions"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge

from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from torch import nn


@torch.no_grad()
def compute_contributions_in_batches(
    model: nn.Module, data: torch.Tensor, *, batch_size: int = 4096
) -> torch.Tensor:
    r"""Compute the contributions of a model on some data, a batch of
    rows at a time, so the memory of the evaluation does not grow with
    the number of rows.

    The model is evaluated without dropout and without gradients, and
    its mode is restored.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The features, of shape
            ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.

    Returns:
        The contributions, of shape
            ``(num_samples, num_terms, num_outputs)``.

    Raises:
        TypeError: if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.utils.contributions import compute_contributions_in_batches
        >>> model = NAM(num_features=3)
        >>> compute_contributions_in_batches(model, torch.zeros(5, 3), batch_size=2).shape
        torch.Size([5, 3, 1])

        ```
    """
    validate_positive_int(batch_size, name="batch_size")
    with module_mode(model):
        model.eval()
        return torch.cat([model(batch).contributions for batch in data.split(batch_size)])


@torch.no_grad()
def compute_mean_contributions(
    model: nn.Module, data: torch.Tensor, *, batch_size: int = 4096
) -> torch.Tensor:
    r"""Compute the mean contribution of each term over some data.

    The model is evaluated without dropout, and its mode is restored.
    Only the running sum of the batches is kept. Subtracting these means
    from the contributions centers them on the data.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The features, of shape
            ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.

    Returns:
        The means, of shape ``(num_terms, num_outputs)``, in the dtype
            of the contributions promoted to at least ``float32``.

    Raises:
        TypeError: if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``data`` has no sample.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.utils.contributions import compute_mean_contributions
        >>> compute_mean_contributions(NAM(num_features=3), torch.zeros(5, 3)).shape
        torch.Size([3, 1])

        ```
    """
    validate_positive_int(batch_size, name="batch_size")
    validate_ge(len(data), 1, name="number of samples")
    first, *others = data.split(batch_size)
    with module_mode(model):
        model.eval()
        total = _sum_contributions(model, first)
        for batch in others:
            total += _sum_contributions(model, batch)
    return total / len(data)


def _sum_contributions(model: nn.Module, data: torch.Tensor) -> torch.Tensor:
    r"""Sum the contributions of a batch over its rows.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The batch.

    Returns:
        The sums, of shape ``(num_terms, num_outputs)``, in the dtype of
            the contributions promoted to at least ``float32``.
    """
    contributions = model(data).contributions
    return contributions.to(torch.promote_types(contributions.dtype, torch.float32)).sum(dim=0)

r"""Contain the statistics of the contributions of an additive model."""

from __future__ import annotations

__all__ = ["compute_contributions_in_batches", "compute_mean_contributions"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge

from xainam.utils.capabilities import HasTerms, require_capability
from xainam.utils.device import find_device
from xainam.utils.missing import call_with_mask, split_with_mask, validate_missing_mask
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from torch import nn


@torch.no_grad()
def compute_contributions_in_batches(
    model: nn.Module,
    data: torch.Tensor,
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Compute the contributions of a model on some data, a batch of
    rows at a time, so the memory of the evaluation does not grow with
    the number of rows.

    The model is evaluated without dropout and without gradients, and
    its mode is restored. Each batch is moved to the device of the model,
    so the data can stay on another one.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The features, of shape
            ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``data``, of the
            same shape and type ``bool``. ``data`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The contributions, of shape
            ``(num_samples, num_terms, num_outputs)``, on the device of
            ``data``.

    Raises:
        TypeError: if ``batch_size`` is not an integer, or if the model
            is not an additive model.
        ValueError: if ``batch_size`` is lower than 1.
        ValueError: if a mask does not match its features (see
            ``validate_missing_mask``), or is given to a model that does
            not handle the missing values.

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
    require_capability(model, HasTerms)
    validate_positive_int(batch_size, name="batch_size")
    if missing is not None:
        validate_missing_mask(data, missing)
    device = find_device(model, default=data.device)
    with module_mode(model):
        model.eval()
        return torch.cat(
            [
                call_with_mask(model, batch.to(device), mask).contributions.to(data.device)
                for batch, mask in split_with_mask(data, missing, batch_size)
            ]
        )


@torch.no_grad()
def compute_mean_contributions(
    model: nn.Module,
    data: torch.Tensor,
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Compute the mean contribution of each term over some data.

    The model is evaluated without dropout, and its mode is restored.
    Each batch is moved to the device of the model. Only the running sum of the batches is kept. Subtracting these means
    from the contributions centers them on the data.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The features, of shape
            ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``data``, of the
            same shape and type ``bool``. ``data`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The means, of shape ``(num_terms, num_outputs)``, in the dtype
            of the contributions promoted to at least ``float32``, on the
            device of ``data``.

    Raises:
        TypeError: if ``batch_size`` is not an integer, or if the model
            is not an additive model.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``data`` has no sample.
        ValueError: if a mask does not match its features (see
            ``validate_missing_mask``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.utils.contributions import compute_mean_contributions
        >>> compute_mean_contributions(NAM(num_features=3), torch.zeros(5, 3)).shape
        torch.Size([3, 1])

        ```
    """
    require_capability(model, HasTerms)
    validate_positive_int(batch_size, name="batch_size")
    validate_ge(len(data), 1, name="number of samples")
    if missing is not None:
        validate_missing_mask(data, missing)
    first, *others = split_with_mask(data, missing, batch_size)
    with module_mode(model):
        model.eval()
        total = _sum_contributions(model, first[0], missing=first[1])
        for batch, mask in others:
            total += _sum_contributions(model, batch, missing=mask)
    return total / len(data)


def _sum_contributions(
    model: nn.Module,
    data: torch.Tensor,
    *,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Sum the contributions of a batch over its rows.

    Args:
        model: An additive model, whose output has ``contributions``.
        data: The batch, moved to the device of the model.
        missing: The mask of the missing values of ``data``, of the
            same shape and type ``bool``. ``data`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The sums, of shape ``(num_terms, num_outputs)``, in the dtype of
            the contributions promoted to at least ``float32``, on the
            device of ``data``.
    """
    data_on_device = data.to(find_device(model, default=data.device))
    contributions = call_with_mask(model, data_on_device, missing).contributions
    contributions = contributions.to(data.device)
    return contributions.to(torch.promote_types(contributions.dtype, torch.float32)).sum(dim=0)

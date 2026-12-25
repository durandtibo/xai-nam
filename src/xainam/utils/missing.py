r"""Contain functions to handle missing values, encoded as NaN."""

from __future__ import annotations

__all__ = ["compute_observed_range"]

import torch


def compute_observed_range(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the minimum and maximum of the observed values of each
    feature.

    Args:
        data: The data, of shape ``(num_samples >= 1, num_features)``,
            where NaN marks a missing value.

    Returns:
        The minimum and the maximum of each feature.

    Raises:
        ValueError: if a feature has no observed value.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import compute_observed_range
        >>> compute_observed_range(torch.tensor([[1.0, float("nan")], [3.0, 5.0]]))
        (tensor([1., 5.]), tensor([3., 5.]))

        ```
    """
    missing = torch.isnan(data)
    if missing.all(dim=0).any():
        features = missing.all(dim=0).nonzero().flatten().tolist()
        msg = f"The features {features} have no observed value"
        raise ValueError(msg)
    low = torch.where(missing, torch.inf, data).amin(dim=0)
    high = torch.where(missing, -torch.inf, data).amax(dim=0)
    return low, high

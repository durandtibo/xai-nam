r"""Contain functions to split the values of a feature into bins."""

from __future__ import annotations

__all__ = ["compute_bin_edges"]

import torch


def compute_bin_edges(values: torch.Tensor, num_bins: int) -> torch.Tensor:
    r"""Compute the edges that split the values of a feature into bins.

    A feature with at most ``num_bins`` distinct values has one bin per
    value; otherwise the bins are delimited by quantiles.

    Args:
        values: The finite values of a feature, of shape
            ``(num_samples,)``.
        num_bins: The maximum number of bins.

    Returns:
        At most ``num_bins - 1`` increasing edges in ``float64`` on the
            CPU. A value equal to an edge belongs to the bin before it.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.bins import compute_bin_edges
        >>> compute_bin_edges(torch.tensor([3.0, 1.0, 1.0, 2.0]), num_bins=3)
        tensor([1.5000, 2.5000], dtype=torch.float64)

        ```
    """
    values = values.detach().cpu().double()
    unique = values.unique()
    if len(unique) <= num_bins:
        return (unique[:-1] + unique[1:]) / 2
    levels = torch.arange(1, num_bins, dtype=torch.double) / num_bins
    return torch.quantile(values, levels).unique()

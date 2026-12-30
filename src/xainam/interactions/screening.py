r"""Contain the screening of pairwise interactions with FAST.

Reference: Accurate Intelligible Models with Pairwise Interactions. Lou
Y., Caruana R., Gehrke J., Hooker G. KDD 2013.
(https://www.cs.cornell.edu/~yinlou/papers/lou-kdd13.pdf)
"""

from __future__ import annotations

__all__ = ["interaction_strength"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from xainam.utils.missing import validate_missing_mask
from xainam.utils.pairs import resolve_pairs

if TYPE_CHECKING:
    from collections.abc import Sequence


@torch.no_grad()
def interaction_strength(
    features: torch.Tensor,
    residuals: torch.Tensor,
    *,
    pairs: Sequence[Sequence[int]] | None = None,
    num_bins: int = 32,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Compute the strength of pairwise interactions with FAST.

    For each pair, one cut on each feature divides the plane into four
    quadrants, and the residuals of each quadrant are predicted by
    their mean. The strength of a pair is the largest reduction of the
    residual sum of squares over all the cuts, compared with a single
    mean. Ranking by this strength is the same as ranking by the lowest
    residual sum of squares, as in the paper. A feature with at most
    ``num_bins`` distinct values has one bin per value, so a rare
    category is never merged with another one; otherwise the cuts are
    taken among its quantiles.

    The residuals are those of a model of the main effects, so that a
    pair is only strong for what the main effects cannot explain. For a
    regression, they are ``target - prediction``; for a binary
    classification, ``target - sigmoid(prediction)``.

    The features and residuals must be finite, except at the missing
    values marked by ``missing``.

    The computation is done on the CPU, in the dtype of ``residuals``
    promoted to at least ``float32``. The residuals are centered first,
    which does not change the strengths.

    Args:
        features: The features, of shape
            ``(num_samples, num_features)``.
        residuals: The residuals, of shape
            ``(num_samples, num_outputs)``. The strengths of the outputs
            are summed, with the same cuts for all of them.
        pairs: The pairs of feature indices. ``None`` means all the
            pairs ``(i, j)`` with ``i < j``.
        num_bins: The number of quantile bins of each feature, so there
            are at most ``num_bins - 1`` cuts per feature.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. The strength of a pair only uses the
            rows where both of its features are observed, and is zero if
            there is none. ``None`` gives no mask.

    Returns:
        The strength of each pair, in the order of ``pairs``, of shape
            ``(num_pairs,)``, on the device of ``residuals``, in the dtype
            of ``residuals`` promoted to at least ``float32``.

    Raises:
        TypeError: if ``num_bins`` or a feature index is not an integer.
        ValueError: if ``num_bins`` is lower than 2, if a pair is
            invalid, if ``features`` and ``residuals`` are not matrices
            with the same positive number of samples, if they have NaN or
            infinite values that are not marked as missing, or if
            ``missing`` does not match ``features``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.interactions import interaction_strength
        >>> x = torch.rand(100, 3, generator=torch.Generator().manual_seed(0)) - 0.5
        >>> strength = interaction_strength(x, x[:, :1] * x[:, 2:])
        >>> int(strength.argmax())  # the pairs are (0, 1), (0, 2) and (1, 2)
        1

        ```
    """
    validate_int(num_bins, name="num_bins")
    validate_ge(num_bins, 2, name="num_bins")
    if (
        features.ndim != 2
        or residuals.ndim != 2
        or features.shape[0] != residuals.shape[0]
        or features.shape[0] == 0
    ):
        msg = (
            "Expected features of shape (num_samples >= 1, num_features) and residuals of shape "
            f"(num_samples, num_outputs) but received {tuple(features.shape)} and "
            f"{tuple(residuals.shape)}"
        )
        raise ValueError(msg)
    observed = torch.ones_like(features, dtype=torch.bool)
    if missing is not None:
        validate_missing_mask(features, missing)
        observed = ~missing
    if not (torch.isfinite(features[observed]).all() and torch.isfinite(residuals).all()):
        msg = "Expected finite features and residuals but received NaN or infinite values"
        raise ValueError(msg)
    resolved = resolve_pairs(features.shape[1], "all" if pairs is None else pairs)
    observed = observed.cpu()
    bins = _quantile_bins(features.cpu(), num_bins, missing=None if missing is None else ~observed)
    device = residuals.device
    residuals = residuals.cpu().to(torch.promote_types(residuals.dtype, torch.float32))
    # The strength subtracts two sums of squares: without a large mean, they stay small.
    residuals = residuals - residuals.mean(dim=0)
    strengths = []
    for i, j in resolved:
        rows = observed[:, i] & observed[:, j]
        cells = bins[rows, i] * num_bins + bins[rows, j]
        strengths.append(
            _pair_strength(cells, residuals[rows], num_bins)
            if rows.any()
            else residuals.new_zeros(())
        )
    if not strengths:
        return residuals.new_empty(0).to(device)
    return torch.stack(strengths).to(device)


def _quantile_bins(
    features: torch.Tensor, num_bins: int, *, missing: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Assign each value to a quantile bin of its feature.

    Args:
        features: The features, of shape
            ``(num_samples, num_features)``.
        num_bins: The number of bins.
        missing: The mask of the missing values. The bins of a feature
            are computed from its observed values, and a missing value
            has the bin 0. ``None`` means that no value is missing.

    Returns:
        The index of the bin of each value, in ``[0, num_bins)``, with
            the shape of ``features``.
    """
    if missing is not None:
        bins = torch.zeros_like(features, dtype=torch.long)
        for index in range(features.shape[1]):
            rows = ~missing[:, index]
            if rows.any():
                bins[rows, index] = _quantile_bins(features[rows, index : index + 1], num_bins)[
                    :, 0
                ]
        return bins
    values = features.T.contiguous()
    num_samples = values.shape[1]
    positions = torch.arange(1, num_bins, device=values.device) * num_samples // num_bins
    cuts = values.sort(dim=1).values[:, (positions - 1).clamp(min=0)].contiguous()
    bins = torch.searchsorted(cuts, values)
    # The quantiles can miss a rare value, which would be merged with the next one.
    for index, column in enumerate(values):
        unique, ranks = column.unique(return_inverse=True)
        if len(unique) <= num_bins:
            bins[index] = ranks
    return bins.T


def _pair_strength(cells: torch.Tensor, residuals: torch.Tensor, num_bins: int) -> torch.Tensor:
    r"""Compute the strength of one pair from its joint histogram.

    Args:
        cells: The cell of each sample in the ``num_bins x num_bins``
            grid of the pair, of shape ``(num_samples,)``.
        residuals: The residuals, of shape
            ``(num_samples, num_outputs)``.
        num_bins: The number of bins of each feature.

    Returns:
        The largest reduction of the residual sum of squares over all
            the pairs of cuts.
    """
    size = num_bins * num_bins
    counts = torch.bincount(cells, minlength=size).to(residuals.dtype)
    counts = counts.reshape(num_bins, num_bins, 1)
    sums = residuals.new_zeros(size, residuals.shape[1]).index_add_(0, cells, residuals)
    sums = sums.reshape(num_bins, num_bins, -1)

    def quadrants(grid: torch.Tensor) -> torch.Tensor:
        r"""Sum a grid over the four quadrants of every pair of cuts.

        Args:
            grid: The values of the cells, of shape
                ``(num_bins, num_bins, num_values)``.

        Returns:
            The sums, of shape
                ``(4, num_bins - 1, num_bins - 1, num_values)``.
        """
        cumulative = grid.cumsum(0).cumsum(1)
        low = cumulative[:-1, :-1]
        rows = cumulative[:-1, -1:]
        columns = cumulative[-1:, :-1]
        total = cumulative[-1:, -1:]
        return torch.stack([low, rows - low, columns - low, total - rows - columns + low])

    # An empty quadrant has a zero sum, so it does not contribute.
    explained = (quadrants(sums).square() / quadrants(counts).clamp(min=1)).sum(dim=(0, 3))
    baseline = (residuals.sum(dim=0).square() / residuals.shape[0]).sum()
    return explained.amax() - baseline

r"""Contain the 1.5-entmax transformation and its two-class version.

Reference: Sparse Sequence-to-Sequence Models. Peters B., Niculae V.,
Martins A. F. T. ACL 2019. (
https://arxiv.org/pdf/1905.05702)
"""

from __future__ import annotations

__all__ = ["entmax15", "entmoid15"]

import torch


def entmax15(input: torch.Tensor, dim: int = -1) -> torch.Tensor:  # noqa: A002
    r"""Apply the 1.5-entmax transformation: like a softmax, it returns
    probabilities, but it can set some of them to exactly zero.

    Args:
        input: The scores.
        dim: The dimension over which the probabilities sum to one.

    Returns:
        The probabilities, with the shape and the dtype of the input.
            A NaN or ``+inf`` score gives NaN probabilities over its
            dimension.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import entmax15
        >>> entmax15(torch.tensor([4.0, 0.0, -1.0]))
        tensor([1., 0., 0.])
        >>> entmax15(torch.tensor([1.0, 1.0]))
        tensor([0.5000, 0.5000])

        ```
    """
    values = input.to(torch.promote_types(input.dtype, torch.float32)).movedim(dim, -1)
    halves = (values - values.amax(dim=-1, keepdim=True)) / 2
    ordered = halves.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, values.shape[-1] + 1, dtype=values.dtype, device=values.device)
    mean = ordered.cumsum(dim=-1) / ranks
    mean_square = ordered.square().cumsum(dim=-1) / ranks
    delta = (1 - ranks * (mean_square - mean.square())) / ranks
    # The threshold of the largest support whose values are all above it.
    thresholds = mean - delta.clamp(min=1e-12).sqrt()
    # No threshold compares with NaN: keep one value, so that the NaN reaches the output.
    size = (thresholds <= ordered).sum(dim=-1, keepdim=True).clamp(min=1)
    threshold = thresholds.gather(-1, size - 1)
    return (halves - threshold).clamp(min=0).square().movedim(-1, dim).to(input.dtype)


def entmoid15(input: torch.Tensor) -> torch.Tensor:  # noqa: A002
    r"""Apply the two-class 1.5-entmax: the first probability of
    ``entmax15([x, 0])``.

    It is a sigmoid that is exactly ``0`` below ``-2`` and ``1`` above
    ``2``.

    Args:
        input: The scores.

    Returns:
        The probabilities, with the shape and the dtype of the input.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import entmoid15
        >>> entmoid15(torch.tensor([-3.0, 0.0, 3.0]))
        tensor([0.0000, 0.5000, 1.0000])

        ```
    """
    values = input.to(torch.promote_types(input.dtype, torch.float32))
    size = values.abs().clamp(max=2.0)
    threshold = (size + torch.sqrt(8 - size.square())) / 2
    smaller = 0.25 * (threshold - size).square()
    return torch.where(values >= 0, 1 - smaller, smaller).to(input.dtype)

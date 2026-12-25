r"""Contain the concurvity metric."""

from __future__ import annotations

__all__ = ["concurvity"]

from typing import TYPE_CHECKING

from xainam.utils.concurvity import mean_absolute_correlation

if TYPE_CHECKING:
    import torch


def concurvity(contributions: torch.Tensor) -> torch.Tensor:
    r"""Compute the concurvity of the terms of an additive model.

    It is the measure of Siems et al. (NeurIPS 2023): the mean absolute
    Pearson correlation between the contributions of two terms, over
    all the pairs of terms and the outputs. It is 0 when the terms are
    uncorrelated and 1 when each term is a linear function of each
    other one. All the terms are used, including the interactions and
    the terms switched off, which have a zero correlation.

    Args:
        contributions: The contributions of the model on the data, of
            shape ``(num_samples, num_terms, num_outputs)``.

    Returns:
        A scalar tensor in ``[0, 1]``, or NaN if a contribution is NaN
            or infinite.

    Raises:
        ValueError: if ``contributions`` does not have 3 dimensions.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.metrics import concurvity
        >>> x = torch.tensor([-1.0, 0.0, 1.0])
        >>> concurvity(torch.stack([x, x**2], dim=1).unsqueeze(-1)).round(decimals=4)
        tensor(0.)

        ```
    """
    return mean_absolute_correlation(contributions)

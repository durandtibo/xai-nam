r"""Contain the concurvity metric, and the measure that the concurvity
penalty shares with it.

Reference: Curve Your Enthusiasm: Concurvity Regularization in
Differentiable Generalized Additive Models. Siems J., Ditschuneit K.,
Ripken W., Lindborg A., Schambach M., Otterbach J., Genzel M. NeurIPS
2023. (
https://arxiv.org/pdf/2305.11475)
"""

from __future__ import annotations

__all__ = ["concurvity", "mean_absolute_correlation"]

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


def mean_absolute_correlation(contributions: torch.Tensor) -> torch.Tensor:
    r"""Compute the mean absolute Pearson correlation between the terms
    over all the pairs of terms.

    The correlations are computed over the batch, separately for each
    output, and averaged over the pairs and the outputs. The
    correlation with a term that is constant on the batch is zero.
    A NaN or infinite contribution gives NaN.

    Args:
        contributions: The contributions of the terms, of shape
            ``(batch_size, num_terms, num_outputs)``.

    Returns:
        A scalar tensor in ``[0, 1]``, or NaN. It is zero if there are fewer
            than two terms or two samples. It is at least in
            ``float32``.

    Raises:
        ValueError: if ``contributions`` does not have 3 dimensions.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.metrics.concurvity import mean_absolute_correlation
        >>> x = torch.tensor([1.0, 2.0, 3.0])
        >>> mean_absolute_correlation(torch.stack([x, -x], dim=1).unsqueeze(-1)).round(decimals=4)
        tensor(1.)

        ```
    """
    if contributions.ndim != 3:
        msg = (
            "Expected contributions of shape (batch_size, num_terms, num_outputs) "
            f"but received {tuple(contributions.shape)}"
        )
        raise ValueError(msg)
    values = contributions.to(torch.promote_types(contributions.dtype, torch.float32))
    batch_size, num_terms, _ = values.shape
    if batch_size < 2 or num_terms < 2:
        return values.new_zeros(())
    # The mean of a constant term is rounded, so its centered values may not be exactly zero.
    # ``!=`` rather than ``>``, so that a term with a NaN is not treated as a constant one.
    varying = values.amax(dim=0) != values.amin(dim=0)
    centered = torch.where(varying, values - values.mean(dim=0), 0.0)
    # Dividing by the largest value first avoids the underflow and overflow of the squares.
    scale = centered.abs().amax(dim=0)
    centered = centered / torch.where(scale > 0, scale, 1.0)
    squares = centered.square().sum(dim=0)
    # The gradient of the square root is infinite at zero, so constant terms are excluded from it.
    norms = torch.where(varying, squares, 1.0).sqrt()
    unit = centered / norms
    correlations = torch.einsum("bto,bso->ots", unit, unit)
    rows, columns = torch.triu_indices(num_terms, num_terms, offset=1, device=values.device)
    return correlations[:, rows, columns].abs().clamp(max=1.0).mean()

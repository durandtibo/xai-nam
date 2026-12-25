r"""Contain the concurvity penalty.

Reference: Curve Your Enthusiasm: Concurvity Regularization in
Differentiable Generalized Additive Models. Siems J., Ditschuneit K.,
Ripken W., Lindborg A., Schambach M., Otterbach J., Genzel M. NeurIPS
2023. (
https://arxiv.org/pdf/2305.11475)
"""

from __future__ import annotations

__all__ = ["ConcurvityPenalty"]

from typing import TYPE_CHECKING

from xainam.metrics.concurvity import mean_absolute_correlation
from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class ConcurvityPenalty(BasePenalty):
    r"""Penalize the correlation between the terms, which removes the
    concurvity of the model.

    The penalty is the mean absolute Pearson correlation between the
    contributions of two terms on the batch, over all the pairs of
    terms and the outputs (``R_perp`` in the paper). It depends on the
    batch size: it is more accurate on larger batches.

    The paper only adds it after a warm-up of 5% of the optimization
    steps, for stability. This penalty has no warm-up: to reproduce it,
    set ``weight`` to 0 and change it during the training.

    Args:
        weight: The multiplier of the penalty, ``lambda`` in the paper,
            which uses 0.1 on California Housing.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.penalties import ConcurvityPenalty
        >>> x = torch.tensor([1.0, 2.0, 3.0])
        >>> contributions = torch.stack([x, x], dim=1).unsqueeze(-1)
        >>> ConcurvityPenalty(weight=0.1)(torch.nn.Identity(), contributions)
        tensor(0.1000)

        ```
    """

    def compute_penalty(
        self,
        model: nn.Module,  # noqa: ARG002
        contributions: torch.Tensor,
    ) -> torch.Tensor:
        return mean_absolute_correlation(contributions)

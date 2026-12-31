r"""Contain the output of the additive models."""

from __future__ import annotations

__all__ = ["AdditiveOutput"]

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch


class AdditiveOutput(NamedTuple):
    r"""Define the output of an additive model.

    Attributes:
        outputs: The intercept of the model plus the sum of the
            contributions, of shape ``(batch_size, num_outputs)``. It is
            the value on the scale of the link function: a logit for a
            binary classification. The task of the model reads it.
        contributions: The contribution of each term, of shape
            ``(batch_size, num_terms, num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import AdditiveOutput
        >>> output = AdditiveOutput(torch.zeros(2, 1), torch.zeros(2, 3, 1))
        >>> output.outputs.shape
        torch.Size([2, 1])

        ```
    """

    outputs: torch.Tensor
    contributions: torch.Tensor

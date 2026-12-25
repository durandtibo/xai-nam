r"""Contain the dropout layers of the additive models."""

from __future__ import annotations

__all__ = ["TermDropout"]

import torch
from coola.validation import validate_ge, validate_lt
from torch import nn
from torch.nn import functional


class TermDropout(nn.Module):
    r"""Drop whole terms of an additive model.

    During training, all the outputs of a term are set to zero together
    with probability ``p``, independently for each sample and term, and
    the other terms are scaled by ``1 / (1 - p)``. It is the feature
    dropout of the Neural Additive Models. It does nothing in evaluation
    mode.

    Args:
        p: The probability to drop a term.

    Raises:
        ValueError: if ``p`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_terms, num_outputs)``.
        - Output: ``(batch_size, num_terms, num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import TermDropout
        >>> layer = TermDropout(p=0.5).eval()
        >>> layer(torch.ones(1, 2, 1)).shape
        torch.Size([1, 2, 1])

        ```
    """

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        validate_ge(p, 0.0, name="p")
        validate_lt(p, 1.0, name="p")
        self.p = float(p)

    def extra_repr(self) -> str:
        return f"p={self.p}"

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Drop whole terms.

        Args:
            input: The contributions of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            A tensor with the same shape as the input.

        Raises:
            ValueError: if ``input`` does not have 3 dimensions.
        """
        if input.ndim != 3:
            msg = (
                "Expected an input of shape (batch_size, num_terms, num_outputs) "
                f"but received {tuple(input.shape)}"
            )
            raise ValueError(msg)
        return functional.dropout1d(input, p=self.p, training=self.training)

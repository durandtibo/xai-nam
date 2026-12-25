r"""Contain the smooth-step function."""

from __future__ import annotations

__all__ = ["SmoothStep"]

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_gt
from torch import nn

if TYPE_CHECKING:
    import torch


class SmoothStep(nn.Module):
    r"""Implement the smooth-step function, a differentiable step that
    reaches exactly 0 and 1.

    It is ``0`` for ``x <= -gamma / 2``, ``1`` for ``x >= gamma / 2``
    and ``-2 x^3 / gamma^3 + 3 x / (2 gamma) + 1 / 2`` in between
    (Hazimeh et al., 2020). Its gradient is zero outside the middle
    interval.

    Args:
        gamma: The width of the interval between 0 and 1.

    Raises:
        ValueError: if ``gamma`` is not finite and strictly positive.

    Shape:
        - Input: ``(*)``, where ``*`` means any number of dimensions.
        - Output: ``(*)``, same shape as the input.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import SmoothStep
        >>> SmoothStep()(torch.tensor([-1.0, 0.0, 0.25, 1.0]))
        tensor([0.0000, 0.5000, 0.8438, 1.0000])

        ```
    """

    def __init__(self, gamma: float = 1.0) -> None:
        super().__init__()
        validate_finite(gamma, name="gamma")
        validate_gt(gamma, 0, name="gamma")
        self.gamma = float(gamma)

    def extra_repr(self) -> str:
        return f"gamma={self.gamma}"

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Apply the function.

        Args:
            input: The input tensor.

        Returns:
            The values in ``[0, 1]``.
        """
        # In units of gamma, the middle interval is [-1/2, 1/2].
        x = (input / self.gamma).clamp(min=-0.5, max=0.5)
        return -2.0 * x * x * x + 1.5 * x + 0.5

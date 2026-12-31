r"""Contain the shape module made of random Fourier features."""

from __future__ import annotations

__all__ = ["FourierShapeModule"]

import math
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_gt
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.slicing import select_rows
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


@register_shape_module
class FourierShapeModule(BaseShapeModule):
    r"""Implement the shape functions as linear combinations of random
    Fourier features, which approximate a Gaussian process with an RBF
    kernel.

    The features of a value ``x`` of a term are
    ``sqrt(2 / S) cos(z_s x / b + c_s)`` for ``s`` in ``1..S``, where
    ``b`` is the kernel width of the term. Only the weights of the linear
    combinations are trained. The frequencies ``z`` and the phases ``c``
    are fixed and shared by the terms: ``z`` are evenly spaced quantiles
    of the standard normal distribution, and ``c`` is a randomly
    permuted uniform grid of ``[0, 2 pi]`` (Zhang et al., 2024).

    Args:
        num_terms: The number of terms.
        out_features: The number of outputs of each term.
        num_frequencies: The number ``S`` of Fourier features.
        kernel_width: The width ``b`` of the RBF kernel, one value or
            one per term. A smaller width gives more wiggly functions.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if a kernel width is not
            finite and strictly positive, or if the number of kernel
            widths is not ``num_terms``.

    Shape:
        - Input: ``(batch_size, num_terms, 1)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import FourierShapeModule
        >>> module = FourierShapeModule(3, 2, num_frequencies=50)
        >>> module(torch.zeros(4, 3, 1)).shape
        torch.Size([4, 3, 2])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        out_features: int,
        *,
        num_frequencies: int = 100,
        kernel_width: float | Sequence[float] = 1.0,
    ) -> None:
        super().__init__(num_terms, 1, out_features)
        validate_positive_int(num_frequencies, name="num_frequencies")
        widths = (
            [kernel_width] * num_terms
            if isinstance(kernel_width, int | float)
            else list(kernel_width)
        )
        if len(widths) != num_terms:
            msg = f"Expected {num_terms} kernel widths but received {len(widths)}"
            raise ValueError(msg)
        for width in widths:
            validate_finite(width, name="kernel_width")
            validate_gt(width, 0.0, name="kernel_width")
        self.num_frequencies = num_frequencies
        self.register_buffer("kernel_width", torch.tensor(widths, dtype=torch.get_default_dtype()))
        self.register_buffer("frequencies", torch.empty(num_frequencies))
        self.register_buffer("phases", torch.empty(num_frequencies))
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty(num_terms, num_frequencies, out_features)
        )
        self.kernel_width: torch.Tensor
        self.frequencies: torch.Tensor
        self.phases: torch.Tensor
        self.reset_parameters()

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_terms": self.num_terms,
            "out_features": self.out_features,
            "num_frequencies": self.num_frequencies,
            "kernel_width": self.kernel_width.tolist(),
        }

    def extra_repr(self) -> str:
        return (
            f"num_terms={self.num_terms}, out_features={self.out_features}, "
            f"num_frequencies={self.num_frequencies}"
        )

    def reset_parameters(self) -> None:
        r"""Sample the weights from their standard normal prior, and
        draw a new permutation of the phases."""
        levels = (torch.arange(self.num_frequencies, dtype=torch.double) + 0.5) / (
            self.num_frequencies
        )
        permutation = torch.randperm(self.num_frequencies)
        with torch.no_grad():
            self.frequencies.copy_(torch.special.ndtri(levels))
            self.phases.copy_(2 * math.pi * levels[permutation])
        nn.init.normal_(self.weight)

    def compute_features(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the Fourier features of the values of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, 1)``.

        Returns:
            The features, of shape
                ``(batch_size, num_terms, num_frequencies)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, 1)``.
        """
        validate_input_shape(input, (self.num_terms, 1))
        scaled = input / self.kernel_width.unsqueeze(-1)
        angles = scaled * self.frequencies + self.phases
        return math.sqrt(2.0 / self.num_frequencies) * torch.cos(angles)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, 1)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, 1)``.
        """
        return torch.einsum("bts,tso->bto", self.compute_features(input), self.weight)

    def select(self, index: torch.Tensor) -> FourierShapeModule:
        r"""Build a module that computes some of the terms only, with the same random features.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("weight", "kernel_width"), index)
        return module

r"""Contain the shape module made of tensor products of sum-to-zero
basis functions."""

from __future__ import annotations

__all__ = ["TensorProductShapeModule"]

import math
from typing import Any

import torch
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.slicing import select_rows
from xainam.utils.validation import (
    validate_initialization_data,
    validate_input_shape,
    validate_positive_int,
)

# The smallest mean of a sigmoid on the reference values, which bounds the basis functions.
_MIN_MEAN = 1e-6


@register_shape_module
class TensorProductShapeModule(BaseShapeModule):
    r"""Implement the shape functions as tensor product neural networks
    whose basis functions sum to zero (Park et al., 2025).

    The basis function of one variable is
    ``phi(x) = 1 - sigmoid((x - b) / gamma) / eta``, where ``b`` and
    ``gamma > 0`` are learned and ``eta`` is the mean of
    ``sigmoid((r - b) / gamma)`` over reference values ``r`` of the
    variable. So ``phi`` has a zero mean on the reference values. A basis
    function of a term is the product of one such function per variable,
    and the function of the term is a linear combination of
    ``num_bases`` of them. Its mean is zero along each of its variables
    on the reference values.

    The reference values are first evenly spaced over ``[-1, 1]``.
    ``initialize`` replaces them with quantiles of the data.

    Args:
        num_terms: The number of terms.
        in_features: The number of features of each term (its order).
        out_features: The number of outputs of each term.
        num_bases: The number of basis functions of each term.
        num_reference: The number of reference values of each variable.
            The zero means are exact on the data if it has this number of
            samples, and approximate otherwise.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1.

    Shape:
        - Input: ``(batch_size, num_terms, in_features)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import TensorProductShapeModule
        >>> module = TensorProductShapeModule(3, 2, 1, num_bases=5)
        >>> module(torch.zeros(4, 3, 2)).shape
        torch.Size([4, 3, 1])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        in_features: int,
        out_features: int,
        *,
        num_bases: int = 30,
        num_reference: int = 1000,
    ) -> None:
        super().__init__(num_terms, in_features, out_features)
        validate_positive_int(num_bases, name="num_bases")
        validate_positive_int(num_reference, name="num_reference")
        self.num_bases = num_bases
        self.num_reference = num_reference
        self.location: nn.Parameter = nn.Parameter(torch.empty(num_terms, num_bases, in_features))
        self.log_scale: nn.Parameter = nn.Parameter(torch.empty(num_terms, num_bases, in_features))
        self.coefficients: nn.Parameter = nn.Parameter(
            torch.empty(num_terms, num_bases, out_features)
        )
        self.register_buffer("reference", torch.empty(num_reference, num_terms, in_features))
        self.reference: torch.Tensor
        self.reset_parameters()

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            **super().config(),
            "num_bases": self.num_bases,
            "num_reference": self.num_reference,
        }

    def extra_repr(self) -> str:
        return (
            f"num_terms={self.num_terms}, in_features={self.in_features}, "
            f"out_features={self.out_features}, num_bases={self.num_bases}, "
            f"num_reference={self.num_reference}"
        )

    def reset_parameters(self) -> None:
        r"""Place the locations uniformly in ``[-1, 1]``, set the scales
        to ``0.2``, sample the coefficients uniformly in ``[-1 /
        sqrt(num_bases), 1 / sqrt(num_bases)]`` and put back the evenly
        spaced reference values."""
        bound = 1.0 / math.sqrt(self.num_bases)
        nn.init.uniform_(self.location, -1.0, 1.0)
        nn.init.constant_(self.log_scale, math.log(0.2))
        nn.init.uniform_(self.coefficients, -bound, bound)
        with torch.no_grad():
            values = torch.linspace(-1.0, 1.0, self.num_reference)
            self.reference.copy_(values[:, None, None])

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the locations and the scales of the basis functions,
        which are not weights.

        Returns:
            ``location`` and ``log_scale``.
        """
        return [self.location, self.log_scale]

    @torch.no_grad()
    def initialize(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        generator: torch.Generator | None = None,  # noqa: ARG002
    ) -> None:
        r"""Set the reference values to evenly spaced quantiles of the
        data.

        Args:
            input: The values of the features of the terms, of shape
                ``(num_samples, num_terms, in_features)``. Missing values
                (NaN) are ignored.
            generator: Not used.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(num_samples, num_terms, in_features)``, a variable has
                no observed value, or a value is infinite.
        """
        validate_initialization_data(input, (self.num_terms, self.in_features))
        values = input.detach().cpu()
        values = values.to(torch.promote_types(values.dtype, torch.float32))
        levels = torch.linspace(0.0, 1.0, self.num_reference, dtype=values.dtype)
        quantiles = torch.nanquantile(values, levels, dim=0)
        self.reference.copy_(quantiles)

    def compute_bases(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the basis functions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, in_features)``.

        Returns:
            The values of the basis functions, of shape
                ``(batch_size, num_terms, num_bases)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, in_features)``.
        """
        validate_input_shape(input, (self.num_terms, self.in_features))
        dtype = torch.promote_types(self.location.dtype, torch.float32)
        location = self.location.to(dtype)
        inverse_scale = torch.exp(-self.log_scale.to(dtype))
        reference = self.reference.to(dtype).unsqueeze(2)
        mean = torch.sigmoid((reference - location) * inverse_scale).mean(dim=0)
        values = torch.sigmoid((input.to(dtype).unsqueeze(2) - location) * inverse_scale)
        return (1 - values / mean.clamp(min=_MIN_MEAN)).prod(dim=-1).to(input.dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, in_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, in_features)``.
        """
        return torch.einsum("btk,tko->bto", self.compute_bases(input), self.coefficients)

    def select(self, index: torch.Tensor) -> TensorProductShapeModule:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("location", "log_scale", "coefficients"), index)
        select_rows(module, ("reference",), index, dim=1)
        return module

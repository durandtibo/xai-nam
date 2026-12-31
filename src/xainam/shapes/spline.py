r"""Contain the shape module made of cubic regression splines with
learnable knots."""

from __future__ import annotations

__all__ = ["SplineShapeModule"]

import math
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_isinstance
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.slicing import select_rows
from xainam.utils.validation import (
    validate_initialization_data,
    validate_input_shape,
    validate_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# The smallest distance between two knots, which keeps the linear system of the spline solvable.
_MIN_SPACING = 1e-3


@register_shape_module
class SplineShapeModule(BaseShapeModule):
    r"""Implement the shape functions as cubic regression splines with
    learnable knot positions.

    Each function is a natural cubic spline, parametrized by its values
    at ``num_knots`` knots (the cubic regression spline of Wood, 2017,
    used by Luber et al., 2023). It is linear outside the knots. The
    knots are sorted before each forward pass and kept at least
    ``0.001`` apart.

    Args:
        num_terms: The number of terms.
        out_features: The number of outputs of each term.
        num_knots: The number of knots of each function, at least 3.
        domain: The interval over which the knots are first placed,
            evenly spaced.
        learnable_knots: If ``True``, the positions of the knots are
            trained with the values.

    Raises:
        TypeError: if a size is not an integer or ``learnable_knots`` is
            not a ``bool``.
        ValueError: if a size is lower than 1, if ``num_knots`` is lower
            than 3, or if ``domain`` is not a pair of finite increasing
            numbers.

    Shape:
        - Input: ``(batch_size, num_terms, 1)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import SplineShapeModule
        >>> module = SplineShapeModule(3, 2, num_knots=8)
        >>> module(torch.zeros(4, 3, 1)).shape
        torch.Size([4, 3, 2])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        out_features: int,
        *,
        num_knots: int = 10,
        domain: Sequence[float] = (-1.0, 1.0),
        learnable_knots: bool = True,
    ) -> None:
        super().__init__(num_terms, 1, out_features)
        validate_positive_int(num_knots, name="num_knots")
        validate_ge(num_knots, 3, name="num_knots")
        validate_isinstance(learnable_knots, bool, name="learnable_knots")
        low, high = domain
        validate_finite(low, name="domain")
        validate_finite(high, name="domain")
        validate_gt(high, low, name="domain")
        self.num_knots = num_knots
        self.learnable_knots = learnable_knots
        self.domain = (float(low), float(high))
        knots = torch.empty(num_terms, num_knots)
        if learnable_knots:
            self.knots: nn.Parameter = nn.Parameter(knots)
        else:
            self.register_buffer("knots", knots)
        self.coefficients: nn.Parameter = nn.Parameter(
            torch.empty(num_terms, num_knots, out_features)
        )
        self.reset_parameters()

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_terms": self.num_terms,
            "out_features": self.out_features,
            "num_knots": self.num_knots,
            "domain": list(self.domain),
            "learnable_knots": self.learnable_knots,
        }

    def extra_repr(self) -> str:
        return (
            f"num_terms={self.num_terms}, out_features={self.out_features}, "
            f"num_knots={self.num_knots}, domain={self.domain}"
        )

    def reset_parameters(self) -> None:
        r"""Place the knots evenly over ``domain`` and sample the values
        at the knots uniformly in
        ``[-1 / sqrt(num_knots), 1 / sqrt(num_knots)]``."""
        bound = 1.0 / math.sqrt(self.num_knots)
        with torch.no_grad():
            self.knots.copy_(torch.linspace(*self.domain, self.num_knots))
        nn.init.uniform_(self.coefficients, -bound, bound)

    def sorted_knots(self) -> torch.Tensor:
        r"""Return the knots used by the splines: sorted and at least
        ``0.001`` apart.

        Returns:
            The knots, of shape ``(num_terms, num_knots)``, in at least
                single precision.
        """
        knots = self.knots.to(torch.promote_types(self.knots.dtype, torch.float32))
        knots = knots.sort(dim=1).values
        spacing = knots.diff(dim=1).clamp(min=_MIN_SPACING)
        offsets = torch.cat([torch.zeros_like(spacing[:, :1]), spacing.cumsum(dim=1)], dim=1)
        return knots[:, :1] + offsets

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
        validate_input_shape(input, (self.num_terms, 1))
        knots = self.sorted_knots()
        values = self.coefficients.to(knots.dtype)
        second, _, _ = self._solve(knots, values)
        # The computations are done with one row per term.
        x = input[..., 0].to(knots.dtype).transpose(0, 1).contiguous()
        clamped = torch.minimum(torch.maximum(x, knots[:, :1]), knots[:, -1:])
        index = torch.searchsorted(knots.detach().contiguous(), clamped.detach(), right=True)
        index = (index - 1).clamp(0, self.num_knots - 2)
        left = knots.gather(1, index)
        right = knots.gather(1, index + 1)
        spacing = (right - left).unsqueeze(-1)
        before = (right - clamped).unsqueeze(-1)
        after = (clamped - left).unsqueeze(-1)
        gather = index.unsqueeze(-1).expand(-1, -1, self.out_features)
        outputs = (
            before / spacing * values.gather(1, gather)
            + after / spacing * values.gather(1, gather + 1)
            + (before**3 / spacing - spacing * before) / 6 * second.gather(1, gather)
            + (after**3 / spacing - spacing * after) / 6 * second.gather(1, gather + 1)
        )
        # The spline is extrapolated linearly with its slope at the closest end.
        first = knots[:, 1:2] - knots[:, :1]
        last = knots[:, -1:] - knots[:, -2:-1]
        low_slope = (values[:, 1] - values[:, 0]) / first - first / 6 * second[:, 1]
        high_slope = (values[:, -1] - values[:, -2]) / last + last / 6 * second[:, -2]
        excess = (x - clamped).unsqueeze(-1)
        slope = torch.where(excess < 0, low_slope.unsqueeze(1), high_slope.unsqueeze(1))
        return (outputs + excess * slope).transpose(0, 1).to(input.dtype)

    def roughness(self) -> torch.Tensor:
        r"""Compute the integral of the squared second derivative of each
        function, the smoothing penalty of the splines.

        Returns:
            The integrals, of shape ``(num_terms, out_features)``.
        """
        knots = self.sorted_knots()
        _, differences, curvature = self._solve(knots, self.coefficients.to(knots.dtype))
        return (differences * curvature).sum(dim=1)

    @torch.no_grad()
    def initialize(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        generator: torch.Generator | None = None,  # noqa: ARG002
    ) -> None:
        r"""Place the knots of each term at evenly spaced quantiles of
        the data. Missing values (NaN) are ignored.

        Args:
            input: The values, of shape
                ``(num_samples, num_terms, 1)``.
            generator: Not used.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(num_samples, num_terms, 1)``, a term has no observed
                value, or a value is infinite.
        """
        validate_initialization_data(input, (self.num_terms, 1))
        values = input[..., 0].detach().cpu()
        values = values.to(torch.promote_types(values.dtype, torch.float32))
        levels = torch.linspace(0.0, 1.0, self.num_knots, dtype=values.dtype)
        self.knots.copy_(torch.nanquantile(values, levels, dim=0).transpose(0, 1))

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the knots, if they are learnable: they are positions,
        not weights.

        Returns:
            The knots, or an empty list.
        """
        return [self.knots] if isinstance(self.knots, nn.Parameter) else []

    def _solve(
        self, knots: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Compute the second derivatives of the splines at the knots.

        With the matrices ``D`` and ``B`` of the cubic regression spline,
        the second derivatives at the interior knots are
        ``B^-1 D values`` and they are zero at the two ends.

        Args:
            knots: The sorted knots, of shape
                ``(num_terms, num_knots)``.
            values: The values at the knots, of shape
                ``(num_terms, num_knots, out_features)``.

        Returns:
            The second derivatives at all the knots, ``D values`` and
                ``B^-1 D values``.
        """
        spacing = knots.diff(dim=1)
        slopes = values.diff(dim=1) / spacing.unsqueeze(-1)
        differences = slopes.diff(dim=1)
        off_diagonal = spacing[:, 1:-1] / 6
        matrix = (
            torch.diag_embed((spacing[:, :-1] + spacing[:, 1:]) / 3)
            + torch.diag_embed(off_diagonal, offset=1)
            + torch.diag_embed(off_diagonal, offset=-1)
        )
        curvature = torch.linalg.solve(matrix, differences)
        zeros = torch.zeros_like(values[:, :1])
        return torch.cat([zeros, curvature, zeros], dim=1), differences, curvature

    def select(self, index: torch.Tensor) -> SplineShapeModule:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("knots", "coefficients"), index)
        return module

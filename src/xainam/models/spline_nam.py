r"""Contain the spline Neural Additive Model.

Reference: Structural Neural Additive Models: Enhanced Interpretable
Machine Learning. Luber M., Thielmann A., Säfken B. 2023. (
https://arxiv.org/pdf/2302.09275)
"""

from __future__ import annotations

__all__ = ["SplineNAM"]

from typing import TYPE_CHECKING

import torch

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import SplineShapeModule
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class SplineNAM(BaseAdditiveModel):
    r"""Implement the Neural Additive Model with one cubic regression
    spline with learnable knots per feature.

    It is the structural NAM of Luber et al. (called SNAM in the paper,
    not to be confused with the sparse NAM). Train it with
    ``SmoothnessPenalty`` to control the wiggliness of the functions.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        num_knots: The number of knots of each function, at least 3.
        domain: The interval over which the knots are first placed.
            Use ``initialize_knots`` to place them at quantiles of the
            data instead.
        learnable_knots: If ``True``, the positions of the knots are
            trained.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size is not an integer or ``learnable_knots`` is
            not a ``bool``.
        ValueError: if a size is lower than 1, if ``num_knots`` is lower
            than 3, if ``domain`` is not a pair of finite increasing
            numbers, or if ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import SplineNAM
        >>> model = SplineNAM(num_features=8, num_knots=10)
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        num_knots: int = 10,
        domain: Sequence[float] = (-1.0, 1.0),
        learnable_knots: bool = True,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        super().__init__(
            num_features,
            [(i,) for i in range(num_features)],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.shape_module: SplineShapeModule = SplineShapeModule(
            num_features,
            num_outputs,
            num_knots=num_knots,
            domain=domain,
            learnable_knots=learnable_knots,
        )

    @torch.no_grad()
    def initialize_knots(self, data: torch.Tensor) -> None:
        r"""Place the knots of each feature at evenly spaced quantiles of
        the data.

        Call it before training. Missing values (NaN) are ignored.

        Args:
            data: The features, usually those of the training data, of
                shape ``(num_samples, num_features)``.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)`` or a feature has no
                observed value.
        """
        validate_input_shape(data, (self.num_features,))
        if data.ndim != 2 or (~torch.isnan(data)).sum(dim=0).amin() == 0:
            msg = (
                f"Expected data of shape (num_samples, {self.num_features}) with observed "
                f"values in each feature but received {tuple(data.shape)}"
            )
            raise ValueError(msg)
        values = data.detach().cpu()
        values = values.to(torch.promote_types(values.dtype, torch.float32))
        levels = torch.linspace(0.0, 1.0, self.shape_module.num_knots, dtype=values.dtype)
        knots = torch.nanquantile(values, levels, dim=0)
        self.shape_module.knots.copy_(knots.transpose(0, 1))

    def compute_roughness(self) -> torch.Tensor:
        r"""Compute the integral of the squared second derivative of each
        function.

        Returns:
            The integrals, of shape ``(num_terms, num_outputs)``.
        """
        return self.shape_module.compute_roughness()

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.shape_module(input.unsqueeze(-1))

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._rows(self.shape_module.term_parameters(), torch.arange(self.num_terms))

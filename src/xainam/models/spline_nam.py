r"""Contain the spline Neural Additive Model.

Reference: Structural Neural Additive Models: Enhanced Interpretable
Machine Learning. Luber M., Thielmann A., Säfken B. 2023. (
https://arxiv.org/pdf/2302.09275)
"""

from __future__ import annotations

__all__ = ["SplineNAM"]

from typing import TYPE_CHECKING

from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import SplineShapeModule
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class SplineNAM(AdditiveModel):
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
            Use ``initialize`` to place them at quantiles of the
            data instead.
        learnable_knots: If ``True``, the positions of the knots are
            trained.
        feature_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, encoded as NaN, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer or ``learnable_knots`` is
            not a ``bool``, or if ``missing_values``
            is not a ``bool``.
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
        missing_values: bool = False,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = SplineShapeModule(
            num_features,
            num_outputs,
            num_knots=num_knots,
            domain=domain,
            learnable_knots=learnable_knots,
        )
        super().__init__(
            num_features,
            [FeatureTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )

    @property
    def shape_module(self) -> SplineShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(SplineShapeModule)

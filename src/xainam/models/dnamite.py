r"""Contain the DNAMite model.

Reference: DNAMite: Interpretable Calibrated Survival Analysis with
Discretized Additive Models. Van Ness M., Block B., Udell M. ML4H 2024.
(
https://arxiv.org/pdf/2411.05923)
"""

from __future__ import annotations

__all__ = ["DNAMite"]

from typing import TYPE_CHECKING

from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import BinnedShapeModule
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class DNAMite(AdditiveModel):
    r"""Implement the DNAMite model: additive functions of discretized
    features, with embeddings smoothed over neighbouring bins.

    It can fit jagged functions, controls their smoothness with
    ``gamma``, and handles the missing values (NaN) with a dedicated bin
    per feature, so ``missing_values`` is not needed. Call
    ``initialize`` on the training data before training.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        num_bins: The maximum number of bins of each feature.
        embedding_dim: The size of the embedding of a bin.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        kernel_size: The number of neighbouring bins used on each side.
        gamma: The strength of the smoothing. ``0`` means no smoothing.
        feature_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, encoded as NaN, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``kernel_size`` is
            negative, if ``gamma`` is negative or not finite, or if
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import DNAMite
        >>> model = DNAMite(num_features=8, num_bins=16, embedding_dim=8)
        >>> data = torch.rand(100, 8, generator=torch.Generator().manual_seed(0))
        >>> model.initialize(data)
        >>> model(data).contributions.shape
        torch.Size([100, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        num_bins: int = 32,
        embedding_dim: int = 32,
        hidden_sizes: Sequence[int] = (32, 32),
        kernel_size: int = 3,
        gamma: float = 1.0,
        feature_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = BinnedShapeModule(
            num_features,
            num_outputs,
            num_bins=num_bins,
            embedding_dim=embedding_dim,
            hidden_sizes=hidden_sizes,
            kernel_size=kernel_size,
            gamma=gamma,
        )
        super().__init__(
            num_features,
            [FeatureTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )

    @property
    def shape_module(self) -> BinnedShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(BinnedShapeModule)

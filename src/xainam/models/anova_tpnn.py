r"""Contain the functional ANOVA tensor product neural network (ANOVA-
TPNN).

Reference: Tensor Product Neural Networks for Functional ANOVA Model.
Park S., Kong I., Choi Y., Park C., Kim Y. ICML 2025. (
https://arxiv.org/pdf/2502.15215)
"""

from __future__ import annotations

__all__ = ["ANOVATPNN"]

from typing import TYPE_CHECKING

import torch

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import TensorProductShapeModule
from xainam.utils.pairs import resolve_pairs
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class ANOVATPNN(BaseAdditiveModel):
    r"""Implement the ANOVA-TPNN: main effects and pairwise interactions
    that are identifiable by construction.

    The mean of a main effect is zero, and the mean of a pair is zero
    along each of its features, on reference values of the features. So
    the split between the main effects and the pairs is unique, without
    purification after training. Call ``fit_reference`` on the training
    data before training. The paper recommends mapping each feature to
    its quantiles first, which avoids large basis functions on outliers.

    The terms are the main effects, in the order of the features,
    followed by the pairs.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        pairs: The pairs of feature indices. ``None`` means all the
            pairs, and an empty sequence means no pair.
        num_bases: The number of basis functions of each term.
        num_reference: The number of reference values of each feature.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size or a feature index is not an integer.
        ValueError: if a size is lower than 1, if a pair is invalid or
            appears twice, or if ``feature_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import ANOVATPNN
        >>> model = ANOVATPNN(num_features=3, pairs=[(0, 2)], num_bases=10)
        >>> model.terms
        ((0,), (1,), (2,), (0, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 4, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        pairs: Sequence[Sequence[int]] | None = None,
        num_bases: int = 30,
        num_reference: int = 1000,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        pairs = resolve_pairs(num_features, pairs)
        super().__init__(
            num_features,
            [(i,) for i in range(num_features)] + list(pairs),
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.pairs = pairs
        self.main_module: TensorProductShapeModule = TensorProductShapeModule(
            num_features, 1, num_outputs, num_bases=num_bases, num_reference=num_reference
        )
        self.pair_module: TensorProductShapeModule | None = None
        if pairs:
            self.pair_module = TensorProductShapeModule(
                len(pairs), 2, num_outputs, num_bases=num_bases, num_reference=num_reference
            )
        self.register_buffer(
            "pair_index", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), persistent=False
        )
        self.pair_index: torch.Tensor

    def fit_reference(self, data: torch.Tensor) -> None:
        r"""Set the reference values of the features to quantiles of the
        data.

        Args:
            data: The features, usually those of the training data, of
                shape ``(num_samples, num_features)``.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)`` or a feature has no
                observed value.
        """
        validate_input_shape(data, (self.num_features,))
        self.main_module.fit_reference(data.unsqueeze(-1))
        if self.pair_module is not None:
            self.pair_module.fit_reference(data[:, self.pair_index])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        contributions = self.main_module(input.unsqueeze(-1))
        if self.pair_module is None:
            return contributions
        return torch.cat([contributions, self.pair_module(input[:, self.pair_index])], dim=1)

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        mains = torch.arange(self.num_features)
        groups = self._rows(self.main_module.parameters(), mains)
        if self.pair_module is not None:
            pairs = torch.arange(self.num_features, self.num_terms)
            groups += self._rows(self.pair_module.parameters(), pairs)
        return groups

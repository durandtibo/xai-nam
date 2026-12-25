r"""Contain the Neural Additive Model with pairwise interactions (NA2M).

It is a GA2M whose shape functions are the subnetworks of the Neural
Additive Models.

Reference: Neural Additive Models: Interpretable Machine Learning with
Neural Nets. Agarwal R., Melnick L., Frosst N., Zhang X., Lengerich B.,
Caruana R., Hinton G. NeurIPS 2021. (
https://arxiv.org/pdf/2004.13912)
"""

from __future__ import annotations

__all__ = ["NA2M"]

from typing import TYPE_CHECKING

import torch

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import MLPShapeModule
from xainam.utils.pairs import resolve_pairs
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class NA2M(BaseAdditiveModel):
    r"""Implement a NAM with pairwise interactions: one subnetwork per
    feature and one subnetwork per pair of features.

    The terms are the main effects, in the order of the features,
    followed by the pairs. The main effects and the pairs are trained
    together, so a pair can absorb a part of the main effects of its
    features: the split between them is not unique.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        pairs: The pairs of feature indices. ``None`` means all the
            pairs, and an empty sequence means no pair.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole subnetwork
            during training.

    Raises:
        TypeError: if a size or a feature index is not an integer.
        ValueError: if a size is lower than 1, if a pair is invalid or
            appears twice, if ``activation`` is not ``'relu'`` or
            ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NA2M
        >>> model = NA2M(num_features=3, hidden_sizes=(8,))
        >>> model.terms
        ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 6, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        pairs: Sequence[Sequence[int]] | None = None,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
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
        self.main_module: MLPShapeModule = MLPShapeModule(
            num_features,
            1,
            num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        self.pair_module: MLPShapeModule | None = None
        if pairs:
            self.pair_module = MLPShapeModule(
                len(pairs),
                2,
                num_outputs,
                hidden_sizes=hidden_sizes,
                activation=activation,
                dropout=dropout,
            )
        self.register_buffer(
            "pair_index", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), persistent=False
        )
        self.pair_index: torch.Tensor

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

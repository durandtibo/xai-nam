r"""Contain the Neural Basis Models (NBM and NB2M).

Reference: Neural Basis Models for Interpretability. Radenovic F., Dubey
A., Mahajan D. NeurIPS 2022. (
https://arxiv.org/pdf/2205.14120)
"""

from __future__ import annotations

__all__ = ["NB2M", "NBM"]

from typing import TYPE_CHECKING

import torch

from xainam.models.additive import AdditiveModel
from xainam.models.base import BaseAdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import BasisShapeModule
from xainam.utils.pairs import resolve_pairs
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class NBM(AdditiveModel):
    r"""Implement the Neural Basis Model: the shape functions of all the
    features are linear combinations of a small set of learned basis
    functions.

    Compared with a ``NAM``, the number of parameters grows much more
    slowly with the number of features. The inputs are expected to be
    preprocessed, for example scaled to ``[0, 1]`` as in the paper.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        num_bases: The number of basis functions.
        hidden_sizes: The number of units of each hidden layer of the
            basis network.
        dropout: The dropout probability inside the basis network.
        basis_dropout: The probability to drop a basis value during
            training.
        batch_norm: If ``True``, the basis network uses batch
            normalization.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size is not an integer or ``batch_norm`` is not
            a ``bool``.
        ValueError: if a size is lower than 1, or if ``dropout``,
            ``basis_dropout`` or ``feature_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NBM
        >>> model = NBM(num_features=8, num_bases=10, hidden_sizes=(16, 8))
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        num_bases: int = 100,
        hidden_sizes: Sequence[int] = (256, 128, 128),
        dropout: float = 0.0,
        basis_dropout: float = 0.0,
        batch_norm: bool = True,
        feature_dropout: float = 0.0,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = BasisShapeModule(
            num_features,
            1,
            num_outputs,
            num_bases=num_bases,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            basis_dropout=basis_dropout,
            batch_norm=batch_norm,
        )
        super().__init__(
            num_features,
            [FeatureTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
        )

    @property
    def shape_module(self) -> BasisShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(BasisShapeModule)


class NB2M(BaseAdditiveModel):
    r"""Implement the Neural Basis Model with pairwise interactions.

    The main effects share a basis of one variable and the pairs share
    a basis of two variables (equation 5 of the paper). The terms are
    the main effects, in the order of the features, followed by the
    pairs. The split between a pair and the main effects of its features
    is not unique.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        pairs: The pairs of feature indices. ``None`` means all the
            pairs, and an empty sequence means no pair.
        num_bases: The number of basis functions of each of the two
            bases.
        hidden_sizes: The number of units of each hidden layer of the
            basis networks.
        dropout: The dropout probability inside the basis networks.
        basis_dropout: The probability to drop a basis value during
            training.
        batch_norm: If ``True``, the basis networks use batch
            normalization.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size or a feature index is not an integer, or if
            ``batch_norm`` is not a ``bool``.
        ValueError: if a size is lower than 1, if a pair is invalid or
            appears twice, or if ``dropout``, ``basis_dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NB2M
        >>> model = NB2M(num_features=3, pairs=[(0, 2)], num_bases=5, hidden_sizes=(8,))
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
        num_bases: int = 100,
        hidden_sizes: Sequence[int] = (256, 128, 128),
        dropout: float = 0.0,
        basis_dropout: float = 0.0,
        batch_norm: bool = True,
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
        self.main_module: BasisShapeModule = BasisShapeModule(
            num_features,
            1,
            num_outputs,
            num_bases=num_bases,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            basis_dropout=basis_dropout,
            batch_norm=batch_norm,
        )
        self.pair_module: BasisShapeModule | None = None
        if pairs:
            self.pair_module = BasisShapeModule(
                len(pairs),
                2,
                num_outputs,
                num_bases=num_bases,
                hidden_sizes=hidden_sizes,
                dropout=dropout,
                basis_dropout=basis_dropout,
                batch_norm=batch_norm,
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
        groups = self._rows(self.main_module.term_parameters(), mains)
        if self.pair_module is not None:
            pairs = torch.arange(self.num_features, self.num_terms)
            groups += self._rows(self.pair_module.term_parameters(), pairs)
        return groups

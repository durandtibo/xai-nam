r"""Contain the blocks of terms of the additive models."""

from __future__ import annotations

__all__ = ["FeatureTerms", "TermBlock"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.shapes import BaseShapeModule


class TermBlock(nn.Module, ABC):
    r"""Define the base class of the blocks of terms.

    An ``AdditiveModel`` is made of blocks. A block says which terms it
    has and computes their contributions.

    A block with ``handles_missing`` set to ``True`` receives the missing
    values (NaN) and computes the contribution of a term with a missing
    feature itself. Otherwise, when the model handles the missing values,
    the block receives ``0`` in their place, and the model replaces the
    contribution of the term.

    A block that knows its number of outputs sets ``num_outputs``, which
    the model checks when it is built.

    Args:
        terms: The terms of the block, as tuples of feature indices.
            The model that holds the block checks the indices.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: ``(batch_size, len(terms), num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import TermBlock
        >>> class Identity(TermBlock):
        ...     def forward(self, input):
        ...         return input.unsqueeze(-1)
        ...
        >>> block = Identity([(0,), (1,)])
        >>> block.terms
        ((0,), (1,))
        >>> block(torch.zeros(4, 2)).shape
        torch.Size([4, 2, 1])

        ```
    """

    handles_missing: bool = False
    num_outputs: int | None = None

    def __init__(self, terms: Sequence[Sequence[int]]) -> None:
        super().__init__()
        self.terms: tuple[tuple[int, ...], ...] = tuple(tuple(term) for term in terms)

    @abstractmethod
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms of the block.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, len(terms), num_outputs)``.
        """

    def initialize(
        self, features: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> None:
        r"""Set what depends on the data, before training.

        The base class does nothing.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            generator: The random number generator, for the blocks that
                draw from the data.
        """

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters that belong to a single term.

        Returns:
            Pairs of a parameter and the index, in ``self.terms``, of the
                term of each of its rows (first dimension). The base
                class returns an empty list: the parameters of the block
                are shared between its terms.
        """
        return []


class FeatureTerms(TermBlock):
    r"""Implement a block that applies a shape module to the features of
    each term.

    The terms of the block have the same order, which is the number of
    input features of the shape module.

    Args:
        terms: The terms, as tuples of feature indices.
        shape_module: The module that computes one function per term.

    Raises:
        ValueError: if the number of terms or their order does not match
            the shape module.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: ``(batch_size, len(terms), num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import FeatureTerms
        >>> from xainam.shapes import MLPShapeModule
        >>> block = FeatureTerms([(0, 2), (1, 2)], MLPShapeModule(2, 2, 1, hidden_sizes=(4,)))
        >>> block(torch.zeros(5, 3)).shape
        torch.Size([5, 2, 1])

        ```
    """

    def __init__(self, terms: Sequence[Sequence[int]], shape_module: BaseShapeModule) -> None:
        super().__init__(terms)
        orders = {len(term) for term in self.terms}
        if len(self.terms) != shape_module.num_terms or orders != {shape_module.in_features}:
            msg = (
                f"The shape module computes {shape_module.num_terms} terms of order "
                f"{shape_module.in_features} but received the terms {self.terms}"
            )
            raise ValueError(msg)
        self.shape_module: BaseShapeModule = shape_module
        self.handles_missing = shape_module.handles_missing
        self.num_outputs = shape_module.out_features
        self.register_buffer("index", torch.tensor(self.terms), persistent=False)
        self.index: torch.Tensor

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.shape_module(input[:, self.index])

    def initialize(
        self,
        features: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Initialize the shape module with the features of the terms.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            generator: The random number generator, given to the shape
                module.
        """
        self.shape_module.initialize(features[:, self.index], generator=generator)

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of the shape module that belong to a
        single term.

        Returns:
            Pairs of a parameter and the index, in ``self.terms``, of the
                term of each of its rows.
        """
        return self.shape_module.term_parameters()

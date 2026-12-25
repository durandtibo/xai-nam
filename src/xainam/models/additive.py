r"""Contain the additive model made of blocks of terms."""

from __future__ import annotations

__all__ = ["AdditiveModel"]

from typing import TYPE_CHECKING, TypeVar

import torch
from torch import nn

from xainam.models.base import BaseAdditiveModel
from xainam.models.blocks import TermBlock

if TYPE_CHECKING:
    from collections.abc import Iterable

ShapeModuleT = TypeVar("ShapeModuleT", bound=nn.Module)


class AdditiveModel(BaseAdditiveModel):
    r"""Implement an additive model made of blocks of terms.

    The terms of the model are the terms of the blocks, in order. The
    model adds the intercept, the feature dropout, the switching off of
    terms and the missing values to what the blocks compute, so a custom
    model only needs to build its blocks, without subclassing.

    Args:
        num_features: The number of input features.
        blocks: The blocks of terms.
        num_outputs: The number of outputs.
        feature_dropout: The probability to drop a term during
            training.

    Raises:
        TypeError: if ``num_features``, ``num_outputs`` or a feature
            index is not an integer.
        ValueError: if ``num_features`` or ``num_outputs`` is lower
            than 1, if there is no term, if a term is empty or has a
            feature index out of range, or if ``feature_dropout`` is not
            in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import AdditiveModel, FeatureTerms
        >>> from xainam.shapes import MLPShapeModule, SplineShapeModule
        >>> model = AdditiveModel(
        ...     num_features=3,
        ...     blocks=[
        ...         FeatureTerms([(0,), (1,)], SplineShapeModule(2, 1)),
        ...         FeatureTerms([(0, 2)], MLPShapeModule(1, 2, 1, hidden_sizes=(4,))),
        ...     ],
        ... )
        >>> model.terms
        ((0,), (1,), (0, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        blocks: Iterable[TermBlock],
        num_outputs: int = 1,
        *,
        feature_dropout: float = 0.0,
    ) -> None:
        blocks = list(blocks)
        super().__init__(
            num_features,
            [term for block in blocks for term in block.terms],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.blocks: nn.ModuleList = nn.ModuleList(blocks)
        handled = [block.handles_missing for block in blocks for _ in block.terms]
        self.register_buffer("handled_terms", torch.tensor(handled), persistent=False)
        self.handled_terms: torch.Tensor

    def append_block(self, block: TermBlock) -> None:
        r"""Add a block of terms after the existing blocks.

        The block is moved to the device and dtype of the model. The
        existing terms do not change.

        Args:
            block: The block, whose outputs must have ``num_outputs``
                values per term.

        Raises:
            TypeError: if a feature index is not an integer.
            ValueError: if the block has no term, or a term with a
                feature index out of range.

        Example:
            ```pycon
            >>> from xainam.models import NAM, FeatureTerms
            >>> from xainam.shapes import SplineShapeModule
            >>> model = NAM(num_features=2, hidden_sizes=(4,))
            >>> model.append_block(FeatureTerms([(1,)], SplineShapeModule(1, 1)))
            >>> model.terms
            ((0,), (1,), (1,))

            ```
        """
        self._extend_terms(block.terms)
        self.blocks.append(block.to(self.bias.device, self.bias.dtype))
        handled = self.handled_terms.new_full((len(block.terms),), block.handles_missing)
        self.handled_terms = torch.cat([self.handled_terms, handled])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term, without feature
        dropout.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions of the blocks, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Raises:
            ValueError: if the blocks do not return one contribution per
                term and output.
        """
        filled = input
        if self.term_features is not None:
            # A shape function must not see NaN, which would also make its gradients NaN.
            filled = torch.where(torch.isnan(input), 0.0, input)
        contributions = torch.cat(
            [block(input if block.handles_missing else filled) for block in self._blocks()], dim=1
        )
        if contributions.shape[1:] != (self.num_terms, self.num_outputs):
            msg = (
                f"Expected contributions of shape (batch_size, {self.num_terms}, "
                f"{self.num_outputs}) but the blocks returned {tuple(contributions.shape)}"
            )
            raise ValueError(msg)
        return contributions

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of the blocks that belong to a single
        term.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows.
        """
        groups = []
        offset = 0
        for block in self._blocks():
            groups += [(parameter, terms + offset) for parameter, terms in block.term_parameters()]
            offset += len(block.terms)
        return groups

    def _blocks(self) -> list[TermBlock]:
        r"""Return the blocks, with their type.

        Returns:
            The blocks.
        """
        return [block for block in self.blocks if isinstance(block, TermBlock)]

    def _get_shape_module(self, cls: type[ShapeModuleT]) -> ShapeModuleT:
        r"""Return the shape module of the first block, with its type.

        Args:
            cls: The expected type of the shape module.

        Returns:
            The shape module.

        Raises:
            TypeError: if the shape module of the first block is not an
                instance of ``cls``.
        """
        module = self.get_submodule("blocks.0.shape_module")
        if not isinstance(module, cls):
            msg = f"Expected a {cls.__name__} but the first block has a {type(module).__name__}"
            raise TypeError(msg)
        return module

    def _compute_terms(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term, handling the missing
        values if they are enabled.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.
        """
        contributions = self.compute_contributions(input)
        if self.term_features is None:
            return contributions
        term_missing = (torch.isnan(input).unsqueeze(1) & self.term_features).any(dim=-1)
        return torch.where(
            (term_missing & ~self.handled_terms).unsqueeze(-1),
            self.compute_missing_contributions(),
            contributions,
        )

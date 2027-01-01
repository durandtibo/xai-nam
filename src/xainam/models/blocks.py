r"""Contain the blocks of terms of the additive models."""

from __future__ import annotations

__all__ = ["Block", "FeatureTerms"]

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from coola.validation import validate_in
from torch import nn

from xainam.models.registry import block_from_config, block_to_config, register_block
from xainam.shapes import shape_module_from_config, shape_module_to_config

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from xainam.shapes import BaseShapeModule


@runtime_checkable
class _HasKLDivergence(Protocol):
    r"""A variational layer."""

    def kl_divergence(self) -> torch.Tensor:
        r"""Return the divergence of the weights from their prior."""
        ...


class Block(nn.Module, ABC):
    r"""Define the base class of the blocks of terms.

    An ``AdditiveModel`` is made of blocks. A block says which terms it
    has and computes their contributions. Every block has the whole
    contract, with a default for each method but ``forward``, so a tool
    never has to look for a method: ``weights`` is empty, ``roughness``
    and ``kl`` are zero where the quantity does not exist.

    A block only receives finite values: the model replaces the missing
    ones by ``0`` and replaces the contributions of the terms that read
    them.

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
        >>> from xainam.models import Block
        >>> class Identity(Block):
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
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Set what depends on the data, before training.

        The base class does nothing.

        Args:
            values: The features, of shape
                ``(num_samples, num_features)``, finite.
            observed: The ``bool`` mask of the values that are not
                missing, of the shape of ``values``.
            generator: The random number generator, for the blocks that
                draw from the data.
        """

    def select(self, terms: Sequence[Sequence[int]]) -> Block:
        r"""Build a block that has some of the terms only.

        The base class copies the block, computes all its terms and
        returns the selected ones, so it works for parameters shared
        between terms. ``weights`` of this new block is empty.

        Args:
            terms: Terms of the block, in their new order, each one once.

        Returns:
            The new block, which shares nothing with this one.

        Raises:
            ValueError: if ``terms`` is empty, or a term is not a term of
                the block or is given twice.

        Example:
            ```pycon
            >>> from xainam.models import FeatureTerms
            >>> from xainam.shapes import MLPShapeModule
            >>> block = FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1, hidden_sizes=(4,)))
            >>> block.select([(1,)]).terms
            ((1,),)

            ```
        """
        return _SelectedTerms(self, self._positions(terms)).train(self.training)

    def _positions(self, terms: Sequence[Sequence[int]]) -> list[int]:
        r"""Find the positions of some terms in the block.

        Args:
            terms: Terms of the block, each one once.

        Returns:
            The index of each term in ``self.terms``.

        Raises:
            ValueError: if ``terms`` is empty, or a term is not a term of
                the block or is given twice.
        """
        selected = [tuple(term) for term in terms]
        if not selected or len(set(selected)) != len(selected):
            msg = f"Expected at least one term, each one once, but received {selected}"
            raise ValueError(msg)
        for term in selected:
            validate_in(term, self.terms, name="term")
        return [self.terms.index(term) for term in selected]

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the block, without its
        parameters and buffers, which are in its ``state_dict``.

        The base class returns the terms, so a block with other
        constructor arguments overrides it. ``block_to_config`` adds the
        type of the block.

        Returns:
            The arguments, as JSON types.

        Example:
            ```pycon
            >>> from xainam.models import FeatureTerms
            >>> from xainam.shapes import FourierShapeModule
            >>> block = FeatureTerms([(0,)], FourierShapeModule(1, 1, num_frequencies=2))
            >>> block.config()["terms"]
            [[0]]

            ```
        """
        return {"terms": [list(term) for term in self.terms]}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Block:
        r"""Build a block from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new block.
        """
        return cls(**config)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the weights that belong to a single term, parameters
        whose value zero switches the term off.

        Returns:
            Pairs of a parameter and the index, in ``self.terms``, of the
                term of each of its rows (first dimension). The base
                class returns an empty list: the parameters of the block
                are shared between its terms.
        """
        return []

    def roughness(self) -> torch.Tensor:
        r"""Compute the roughness of the shape function of each term.

        Returns:
            The roughness, of shape ``(len(terms),)``. The base class
                returns zeros.

        Example:
            ```pycon
            >>> from xainam.models import FeatureTerms
            >>> from xainam.shapes import MLPShapeModule
            >>> FeatureTerms([(0,)], MLPShapeModule(1, 1, 1, hidden_sizes=(4,))).roughness()
            tensor([0.])

            ```
        """
        return torch.zeros(len(self.terms))

    def kl(self) -> torch.Tensor:
        r"""Compute the Kullback-Leibler divergence of the weights of the
        variational layers from their prior.

        A variational layer is any submodule with a ``kl_divergence``
        method, which returns the divergence of its own weights.

        Returns:
            The sum of the divergences, a scalar, zero without
                variational layer.

        Example:
            ```pycon
            >>> from xainam.models import FeatureTerms
            >>> from xainam.shapes import MLPShapeModule
            >>> FeatureTerms([(0,)], MLPShapeModule(1, 1, 1, hidden_sizes=(4,))).kl()
            tensor(0.)

            ```
        """
        divergences = [
            module.kl_divergence()
            for module in self.modules()
            if isinstance(module, _HasKLDivergence)
        ]
        return sum(divergences, torch.zeros(()))


@register_block
class _SelectedTerms(Block):
    r"""A block that returns some of the terms of another block.

    Args:
        block: The block, which is copied.
        positions: The indices of the terms to keep.
    """

    def __init__(self, block: Block, positions: list[int]) -> None:
        super().__init__([block.terms[position] for position in positions])
        self.block: Block = copy.deepcopy(block)
        self.num_outputs = block.num_outputs
        index = torch.tensor(positions)
        device = next((tensor.device for tensor in block.parameters()), index.device)
        self.register_buffer("positions", index.to(device))
        self.positions: torch.Tensor

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.block(input).index_select(1, self.positions)

    def config(self) -> dict[str, Any]:
        r"""Return the configuration of the underlying block and the
        selected terms.

        Returns:
            The arguments, as JSON types.

        Raises:
            TypeError: if the underlying block is not registered.
        """
        return {"block": block_to_config(self.block), **super().config()}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Block:
        r"""Build the block from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new block.
        """
        block = block_from_config(config["block"])
        return cls(block, block._positions(config["terms"]))

    def initialize(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Initialize the underlying block.

        Args:
            values: The features, of shape
                ``(num_samples, num_features)``, finite.
            observed: The mask of the values that are not missing.
            generator: The random number generator.
        """
        self.block.initialize(values, observed, generator=generator)

    def roughness(self) -> torch.Tensor:
        r"""Return the roughness of the selected terms.

        Returns:
            The roughness, of shape ``(len(terms),)``.
        """
        roughness = self.block.roughness()
        return roughness[self.positions.to(roughness.device)]


@register_block
class FeatureTerms(Block):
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
        self.num_outputs = shape_module.out_features
        self.register_buffer("index", torch.tensor(self.terms), persistent=False)
        self.index: torch.Tensor

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.shape_module(input[:, self.index])

    def config(self) -> dict[str, Any]:
        r"""Return the terms and the configuration of the shape module.

        Returns:
            The arguments, as JSON types.

        Raises:
            TypeError: if the shape module is not registered or cannot be
                saved.
        """
        return {**super().config(), "shape_module": shape_module_to_config(self.shape_module)}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Block:
        r"""Build the block from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new block.
        """
        return cls(config["terms"], shape_module_from_config(config["shape_module"]))

    def initialize(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Initialize the shape module with the features of the terms,
        NaN where they are missing.

        Args:
            values: The features, of shape
                ``(num_samples, num_features)``, finite.
            observed: The mask of the values that are not missing.
            generator: The random number generator, given to the shape
                module.
        """
        marked = torch.where(observed, values, torch.nan)
        self.shape_module.initialize(marked[:, self.index], generator=generator)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of the shape module that belong to a
        single term.

        Returns:
            Pairs of a parameter and the index, in ``self.terms``, of the
                term of each of its rows.
        """
        return self.shape_module.weights()

    def roughness(self) -> torch.Tensor:
        r"""Compute the roughness of the shape function of each term,
        summed over the outputs.

        Returns:
            The roughness, of shape ``(len(terms),)``, zeros if the shape
                module has none.
        """
        return self.shape_module.roughness().sum(dim=1)

    def select(self, terms: Sequence[Sequence[int]]) -> Block:
        r"""Build a block that has some of the terms only.

        The parameters of the other terms are dropped, so the cost of the
        block falls with the number of terms. A shape module that cannot
        separate them keeps them, as ``Block.select`` does.

        Args:
            terms: Terms of the block, in their new order, each one once.

        Returns:
            The new block, which shares nothing with this one.

        Raises:
            ValueError: if ``terms`` is empty, or a term is not a term of
                the block or is given twice.
        """
        positions = self._positions(terms)
        shape_module = self.shape_module.select(torch.tensor(positions, device=self.index.device))
        if shape_module is None:
            return super().select(terms)
        selected = [self.terms[position] for position in positions]
        block = FeatureTerms(selected, shape_module).to(self.index.device)
        return block.train(self.training)

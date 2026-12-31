r"""Contain the registry of the blocks, to rebuild them from their
configuration."""

from __future__ import annotations

__all__ = ["block_from_config", "block_to_config", "register_block"]

from typing import TYPE_CHECKING, Any, TypeVar

from coola.registry import Registry

if TYPE_CHECKING:
    from collections.abc import Mapping

    from xainam.models.blocks import Block

_BLOCKS: Registry[str, type[Block]] = Registry()

_Block = TypeVar("_Block", bound="type[Block]")


def register_block(cls: _Block) -> _Block:
    r"""Register a class of blocks, so that it can be rebuilt from its
    configuration.

    It is used as a class decorator.

    Args:
        cls: A subclass of ``Block``.

    Returns:
        The class, unchanged.

    Raises:
        coola.registry.AlreadyRegisteredError: if another class is
            registered with the same ``__qualname__``.

    Example:
        ```pycon
        >>> from xainam.models import Block, register_block
        >>> @register_block
        ... class Features(Block):
        ...     def forward(self, input):
        ...         return input.unsqueeze(-1)
        ...

        ```
    """
    _BLOCKS.register(cls.__qualname__, cls)
    return cls


def block_to_config(block: Block) -> dict[str, Any]:
    r"""Return the configuration of a block, with its type.

    Args:
        block: The block.

    Returns:
        ``block.config()`` with the key ``"type"``, the name of the
            class.

    Raises:
        TypeError: if the class of the block is not registered.

    Example:
        ```pycon
        >>> from xainam.models import FeatureTerms, block_to_config
        >>> from xainam.shapes import FourierShapeModule
        >>> block_to_config(FeatureTerms([(0,)], FourierShapeModule(1, 1)))["type"]
        'FeatureTerms'

        ```
    """
    name = type(block).__qualname__
    if name not in _BLOCKS or _BLOCKS[name] is not type(block):
        msg = f"The block {name} is not registered: use register_block"
        raise TypeError(msg)
    return {"type": name, **block.config()}


def block_from_config(config: Mapping[str, Any]) -> Block:
    r"""Build a block from a configuration with its type.

    The parameters and buffers of the new block are those of a new one:
    load a ``state_dict`` to restore them.

    Args:
        config: A configuration returned by ``block_to_config``.

    Returns:
        The new block.

    Raises:
        coola.registry.KeyNotRegisteredError: if the type is not
            registered.

    Example:
        ```pycon
        >>> from xainam.models import FeatureTerms, block_from_config, block_to_config
        >>> from xainam.shapes import FourierShapeModule
        >>> config = block_to_config(FeatureTerms([(0,)], FourierShapeModule(1, 1)))
        >>> block_from_config(config).terms
        ((0,),)

        ```
    """
    arguments = dict(config)
    return _BLOCKS[arguments.pop("type")].from_config(arguments)

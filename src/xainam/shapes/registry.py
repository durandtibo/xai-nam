r"""Contain the registry of the shape modules, to rebuild them from their
configuration."""

from __future__ import annotations

__all__ = ["register_shape_module", "shape_module_from_config", "shape_module_to_config"]

from typing import TYPE_CHECKING, Any, TypeVar

from coola.registry import Registry

if TYPE_CHECKING:
    from collections.abc import Mapping

    from xainam.shapes.base import BaseShapeModule

_SHAPE_MODULES: Registry[str, type[BaseShapeModule]] = Registry()

_Module = TypeVar("_Module", bound="type[BaseShapeModule]")


def register_shape_module(cls: _Module) -> _Module:
    r"""Register a class of shape modules, so that it can be rebuilt from
    its configuration.

    It is used as a class decorator.

    Args:
        cls: A subclass of ``BaseShapeModule``.

    Returns:
        The class, unchanged.

    Raises:
        coola.registry.AlreadyRegisteredError: if another class is
            registered with the same ``__qualname__``.

    Example:
        ```pycon
        >>> from xainam.shapes import BaseShapeModule, register_shape_module
        >>> @register_shape_module
        ... class Linear(BaseShapeModule):
        ...     def forward(self, input):
        ...         return input
        ...

        ```
    """
    _SHAPE_MODULES.register(cls.__qualname__, cls)
    return cls


def shape_module_to_config(module: BaseShapeModule) -> dict[str, Any]:
    r"""Return the configuration of a shape module, with its type.

    Args:
        module: The shape module.

    Returns:
        ``module.config()`` with the key ``"type"``, the name of the
            class.

    Raises:
        TypeError: if the class of the module is not registered.

    Example:
        ```pycon
        >>> from xainam.shapes import FourierShapeModule, shape_module_to_config
        >>> shape_module_to_config(FourierShapeModule(1, 1, num_frequencies=2))["type"]
        'FourierShapeModule'

        ```
    """
    name = type(module).__qualname__
    if name not in _SHAPE_MODULES or _SHAPE_MODULES[name] is not type(module):
        msg = f"The shape module {name} is not registered: use register_shape_module"
        raise TypeError(msg)
    return {"type": name, **module.config()}


def shape_module_from_config(config: Mapping[str, Any]) -> BaseShapeModule:
    r"""Build a shape module from a configuration with its type.

    The parameters and buffers of the new module are those of a new one:
    load a ``state_dict`` to restore them.

    Args:
        config: A configuration returned by ``shape_module_to_config``.

    Returns:
        The new module.

    Raises:
        coola.registry.KeyNotRegisteredError: if the type is not
            registered.

    Example:
        ```pycon
        >>> from xainam.shapes import FourierShapeModule, shape_module_from_config
        >>> from xainam.shapes import shape_module_to_config
        >>> config = shape_module_to_config(FourierShapeModule(3, 1, num_frequencies=2))
        >>> shape_module_from_config(config).num_terms
        3

        ```
    """
    arguments = dict(config)
    return _SHAPE_MODULES[arguments.pop("type")].from_config(arguments)

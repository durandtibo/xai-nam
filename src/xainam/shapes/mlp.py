r"""Contain the shape module made of one multilayer perceptron per
term."""

from __future__ import annotations

__all__ = ["MLPShapeModule"]

from functools import partial
from typing import TYPE_CHECKING, Any, Self

from coola.validation import validate_in
from torch import nn

from xainam.nn import GroupedExU, GroupedLinear, ReLUn, VariationalGroupedLinear
from xainam.shapes.base import BaseShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.validation import (
    validate_input_shape,
    validate_positive_int,
    validate_probability,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import torch

_ACTIVATIONS = ("relu", "exu")


def _linear_layer_to_config(linear_layer: Callable[..., GroupedLinear]) -> dict[str, Any] | None:
    r"""Describe the factory of the linear layers.

    Args:
        linear_layer: The factory.

    Returns:
        ``None`` for ``GroupedLinear``, and the arguments of the
            ``functools.partial`` for ``VariationalGroupedLinear``.

    Raises:
        TypeError: if the factory is another one.
    """
    if linear_layer is GroupedLinear:
        return None
    if (
        isinstance(linear_layer, partial)
        and linear_layer.func is VariationalGroupedLinear
        and not linear_layer.args
    ):
        return dict(linear_layer.keywords)
    msg = f"The linear_layer {linear_layer} cannot be saved in a configuration"
    raise TypeError(msg)


def _linear_layer_from_config(
    config: Mapping[str, Any] | None,
) -> Callable[..., GroupedLinear]:
    r"""Build the factory of the linear layers from its description.

    Args:
        config: The description of ``_linear_layer_to_config``.

    Returns:
        The factory.
    """
    return GroupedLinear if config is None else partial(VariationalGroupedLinear, **config)


@register_shape_module
class MLPShapeModule(BaseShapeModule):
    r"""Implement one multilayer perceptron (MLP) per term, evaluated in
    one operation.

    This is the subnetwork of the Neural Additive Models: the hidden
    layers are followed by a ReLU and dropout, and the output layer has
    no bias, because the bias of the model is shared by all the terms.
    With ``activation='exu'``, the first hidden layer is an ExU layer
    followed by a ReLU-1, and the other layers are standard ReLU layers,
    as in the reference code of the paper.

    Args:
        num_terms: The number of terms.
        in_features: The number of features of each term (its order).
        out_features: The number of outputs of each term.
        hidden_sizes: The number of units of each hidden layer. If
            empty, each term is a linear function without bias.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability after each hidden layer.
        linear_layer: The class, or factory, of the grouped linear
            layers, called as ``GroupedLinear``, for example
            ``VariationalGroupedLinear``. The ExU layer is not changed.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_terms, in_features)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import MLPShapeModule
        >>> module = MLPShapeModule(3, 1, 1, hidden_sizes=(8, 4))
        >>> module(torch.zeros(5, 3, 1)).shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        in_features: int,
        out_features: int,
        *,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        linear_layer: Callable[..., GroupedLinear] = GroupedLinear,
    ) -> None:
        super().__init__(num_terms, in_features, out_features)
        for size in hidden_sizes:
            validate_positive_int(size, name="hidden_sizes")
        validate_in(activation, _ACTIVATIONS, name="activation")
        validate_probability(dropout, name="dropout")
        if activation == "exu" and not hidden_sizes:
            msg = "activation='exu' requires at least one hidden layer but hidden_sizes is empty"
            raise ValueError(msg)
        self.hidden_sizes = tuple(hidden_sizes)
        self.activation = activation
        self.dropout = float(dropout)
        self.linear_layer = linear_layer

        layers: list[nn.Module] = []
        size = in_features
        for i, hidden_size in enumerate(self.hidden_sizes):
            if i == 0 and activation == "exu":
                layers += [GroupedExU(num_terms, size, hidden_size), ReLUn(1.0)]
            else:
                layers += [linear_layer(num_terms, size, hidden_size), nn.ReLU()]
            layers.append(nn.Dropout(dropout))
            size = hidden_size
        layers.append(linear_layer(num_terms, size, out_features, bias=False))
        self.layers: nn.Sequential = nn.Sequential(*layers)

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.

        Raises:
            TypeError: if ``linear_layer`` is neither ``GroupedLinear``
                nor a ``functools.partial`` of
                ``VariationalGroupedLinear`` with keyword arguments.
        """
        return {
            **super().config(),
            "hidden_sizes": list(self.hidden_sizes),
            "activation": self.activation,
            "dropout": self.dropout,
            "linear_layer": _linear_layer_to_config(self.linear_layer),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        r"""Build a module from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new module.
        """
        arguments = dict(config)
        arguments["linear_layer"] = _linear_layer_from_config(arguments["linear_layer"])
        return cls(**arguments)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, in_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, in_features)``.
        """
        validate_input_shape(input, (self.num_terms, self.in_features))
        return self.layers(input)

    def reset_parameters(self) -> None:
        r"""Reset the parameters of all the layers."""
        for layer in self.layers:
            if isinstance(layer, GroupedExU | GroupedLinear):
                layer.reset_parameters()

    def select(self, index: torch.Tensor) -> MLPShapeModule:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        for layer in module.layers:
            if isinstance(layer, (GroupedExU, GroupedLinear)):
                layer.select_groups(index)
        return module

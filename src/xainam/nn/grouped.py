r"""Contain grouped linear layers, which evaluate several independent
linear layers in one operation."""

from __future__ import annotations

__all__ = ["GroupedLinear"]

import math

import torch
from coola.validation import validate_isinstance
from torch import nn

from xainam.utils.slicing import select_rows
from xainam.utils.validation import validate_input_shape, validate_positive_int


class GroupedLinear(nn.Module):
    r"""Implement independent linear layers, one per group.

    ``GroupedLinear(num_groups, in_features, out_features)`` computes the
    same function as ``num_groups`` separate
    ``torch.nn.Linear(in_features, out_features)`` layers, where the
    layer ``g`` is applied to the group ``g`` of the input.

    Args:
        num_groups: The number of independent linear layers.
        in_features: The size of each input sample of a group.
        out_features: The size of each output sample of a group.
        bias: If set to ``False``, the layers do not learn an additive
            bias.
        device: The device of the parameters.
        dtype: The data type of the parameters.

    Raises:
        TypeError: if ``num_groups``, ``in_features`` or
            ``out_features`` is not an integer, or if ``bias`` is not a
            ``bool``.
        ValueError: if ``num_groups``, ``in_features`` or
            ``out_features`` is lower than 1.

    Shape:
        - Input: ``(*, num_groups, in_features)``, where ``*`` means any
            number of dimensions.
        - Output: ``(*, num_groups, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import GroupedLinear
        >>> layer = GroupedLinear(num_groups=3, in_features=4, out_features=6)
        >>> layer
        GroupedLinear(num_groups=3, in_features=4, out_features=6, bias=True)
        >>> layer(torch.zeros(8, 3, 4)).shape
        torch.Size([8, 3, 6])

        ```
    """

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        validate_positive_int(num_groups, name="num_groups")
        validate_positive_int(in_features, name="in_features")
        validate_positive_int(out_features, name="out_features")
        validate_isinstance(bias, bool, name="bias")
        self.num_groups = num_groups
        self.in_features = in_features
        self.out_features = out_features
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty((num_groups, in_features, out_features), device=device, dtype=dtype)
        )
        if bias:
            self.bias: nn.Parameter = nn.Parameter(
                torch.empty((num_groups, out_features), device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def extra_repr(self) -> str:
        return (
            f"num_groups={self.num_groups}, in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None}"
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Apply the linear layer of each group.

        Args:
            input: The input tensor of shape
                ``(*, num_groups, in_features)``.

        Returns:
            The output tensor of shape ``(*, num_groups, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_groups, in_features)``.
        """
        validate_input_shape(input, (self.num_groups, self.in_features))
        output = torch.einsum("...gi,gio->...go", input, self.weight)
        return output if self.bias is None else output + self.bias

    def reset_parameters(self) -> None:
        r"""Reset the parameters with the initialization of
        ``torch.nn.Linear``.

        The weights and biases are sampled uniformly in
        ``[-1 / sqrt(in_features), 1 / sqrt(in_features)]``.
        """
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def select_groups(self, index: torch.Tensor) -> None:
        r"""Keep some groups only, in place.

        Args:
            index: The indices of the groups to keep, in their new order.
        """
        select_rows(self, ("weight", "bias"), index)
        self.num_groups = len(index)

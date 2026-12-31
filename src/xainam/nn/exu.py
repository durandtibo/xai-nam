r"""Contain the exp-centered (ExU) layer and the ReLU-n activation.

Reference: Neural Additive Models: Interpretable Machine Learning with
Neural Nets. Agarwal R., Melnick L., Frosst N., Zhang X., Lengerich B.,
Caruana R., Hinton G. NeurIPS 2021. (
https://arxiv.org/pdf/2004.13912)
"""

from __future__ import annotations

__all__ = ["GroupedExU", "ReLUn"]

import torch
from coola.validation import validate_finite, validate_gt
from torch import nn

from xainam.utils.slicing import select_rows
from xainam.utils.validation import validate_input_shape, validate_positive_int

# The initialization of the reference code of the paper: truncated normal
# distributions cut at two standard deviations.
_WEIGHT_MEAN = 4.0
_STD = 0.5


class GroupedExU(nn.Module):
    r"""Implement independent exp-centered (ExU) layers, one per group.

    The unit ``o`` of the group ``g`` computes
    ``sum_i exp(W[g, i, o]) * (x[g, i] - b[g, i, o])``. Each unit has its
    own centers, as in the reference code of the paper. The activation
    (ReLU-n in the paper) is not included.

    Note:
        ``exp(W)`` is computed in the dtype of the weights. In
        ``float16`` it overflows when a weight is larger than about
        ``11``. Nothing bounds the weights during training, so use
        ``float32`` or ``bfloat16`` weights, or a weight
        regularization.

    Args:
        num_groups: The number of independent layers.
        in_features: The size of each input sample of a group.
        out_features: The number of units of each group.
        device: The device of the parameters.
        dtype: The data type of the parameters.

    Raises:
        TypeError: if ``num_groups``, ``in_features`` or
            ``out_features`` is not an integer.
        ValueError: if ``num_groups``, ``in_features`` or
            ``out_features`` is lower than 1.

    Shape:
        - Input: ``(*, num_groups, in_features)``.
        - Output: ``(*, num_groups, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import GroupedExU
        >>> layer = GroupedExU(num_groups=3, in_features=1, out_features=6)
        >>> layer
        GroupedExU(num_groups=3, in_features=1, out_features=6)
        >>> layer(torch.zeros(8, 3, 1)).shape
        torch.Size([8, 3, 6])

        ```
    """

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        validate_positive_int(num_groups, name="num_groups")
        validate_positive_int(in_features, name="in_features")
        validate_positive_int(out_features, name="out_features")
        self.num_groups = num_groups
        self.in_features = in_features
        self.out_features = out_features
        shape = (num_groups, in_features, out_features)
        self.weight: nn.Parameter = nn.Parameter(torch.empty(shape, device=device, dtype=dtype))
        self.bias: nn.Parameter = nn.Parameter(torch.empty(shape, device=device, dtype=dtype))
        self.reset_parameters()

    def extra_repr(self) -> str:
        return (
            f"num_groups={self.num_groups}, in_features={self.in_features}, "
            f"out_features={self.out_features}"
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Apply the ExU layer of each group.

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
        centered = input.unsqueeze(-1) - self.bias
        return torch.einsum("...gio,gio->...go", centered, self.weight.exp())

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return ``weight``, a log-scale, and ``bias``, a location: the
        value zero does not switch off a term.

        Returns:
            ``weight`` and ``bias``.
        """
        return [self.weight, self.bias]

    def reset_parameters(self) -> None:
        r"""Reset the parameters as in the reference code of the paper.

        The weights are sampled from ``N(4, 0.5)`` and the centers from
        ``N(0, 0.5)``, both truncated at two standard deviations.
        """
        nn.init.trunc_normal_(
            self.weight,
            mean=_WEIGHT_MEAN,
            std=_STD,
            a=_WEIGHT_MEAN - 2 * _STD,
            b=_WEIGHT_MEAN + 2 * _STD,
        )
        nn.init.trunc_normal_(self.bias, mean=0.0, std=_STD, a=-2 * _STD, b=2 * _STD)

    def select_groups(self, index: torch.Tensor) -> None:
        r"""Keep some groups only, in place.

        Args:
            index: The indices of the groups to keep, in their new order.
        """
        select_rows(self, ("weight", "bias"), index)
        self.num_groups = len(index)


class ReLUn(nn.Module):
    r"""Implement the ReLU-n activation ``min(max(x, 0), n)``.

    Args:
        max_value: The value ``n`` in the equation above.

    Raises:
        ValueError: if ``max_value`` is not finite and strictly
            positive.

    Shape:
        - Input: ``(*)``, where ``*`` means any number of dimensions.
        - Output: ``(*)``, same shape as the input.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import ReLUn
        >>> ReLUn()(torch.tensor([-1.0, 0.5, 2.0]))
        tensor([0.0000, 0.5000, 1.0000])

        ```
    """

    def __init__(self, max_value: float = 1.0) -> None:
        super().__init__()
        validate_finite(max_value, name="max_value")
        validate_gt(max_value, 0, name="max_value")
        self.max_value = float(max_value)

    def extra_repr(self) -> str:
        return f"max_value={self.max_value}"

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Apply the activation.

        Args:
            input: The input tensor.

        Returns:
            The input clipped to ``[0, max_value]``.
        """
        return input.clamp(min=0.0, max=self.max_value)

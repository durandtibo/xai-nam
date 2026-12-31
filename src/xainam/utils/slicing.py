r"""Contain the helpers to keep some terms of a module."""

from __future__ import annotations

__all__ = ["select_rows"]

from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


def select_rows(
    module: nn.Module, names: Sequence[str], index: torch.Tensor, *, dim: int = 0
) -> None:
    r"""Replace parameters and buffers of a module with some of their
    rows.

    A tensor that is ``None``, such as the bias of a layer without bias,
    stays ``None``. A parameter keeps its ``requires_grad`` and loses its
    gradient.

    Args:
        module: The module, changed in place.
        names: The names of the parameters and buffers of the module.
        index: The indices of the rows to keep, in their new order, a
            tensor of type ``long``.
        dim: The dimension of the rows.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.utils.slicing import select_rows
        >>> layer = nn.Linear(2, 3)
        >>> select_rows(layer, ["weight", "bias"], torch.tensor([2, 0]))
        >>> layer.weight.shape, layer.bias.shape
        (torch.Size([2, 2]), torch.Size([2]))

        ```
    """
    for name in names:
        tensor = getattr(module, name)
        if tensor is None:
            continue
        rows = tensor.detach().index_select(dim, index.to(tensor.device))
        if isinstance(tensor, nn.Parameter):
            rows = nn.Parameter(rows, requires_grad=tensor.requires_grad)
        setattr(module, name, rows)

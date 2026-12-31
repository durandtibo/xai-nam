r"""Contain the shape module of the multitask models."""

from __future__ import annotations

__all__ = ["MultitaskShapeModule"]

import math
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.slicing import select_rows
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


@register_shape_module
class MultitaskShapeModule(BaseShapeModule):
    r"""Implement shape functions shared between tasks.

    Each term has ``num_subnets`` independent subnetworks of one
    feature. The function of a term for a task is a weighted sum of
    their outputs, with weights specific to the task.

    Args:
        num_terms: The number of terms.
        out_features: The number of tasks.
        num_subnets: The number of subnetworks of each term.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_terms, 1)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import MultitaskShapeModule
        >>> module = MultitaskShapeModule(3, 2, num_subnets=4, hidden_sizes=(8,))
        >>> module(torch.zeros(5, 3, 1)).shape
        torch.Size([5, 3, 2])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        out_features: int,
        *,
        num_subnets: int,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__(num_terms, 1, out_features)
        validate_positive_int(num_subnets, name="num_subnets")
        self.num_subnets = num_subnets
        # The subnetworks of a term are consecutive groups of the network.
        self.network: MLPShapeModule = MLPShapeModule(
            num_terms * num_subnets,
            1,
            1,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        self.task_weight: nn.Parameter = nn.Parameter(
            torch.empty(num_terms, num_subnets, out_features)
        )
        bound = 1.0 / math.sqrt(num_subnets)
        nn.init.uniform_(self.task_weight, -bound, bound)

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_terms": self.num_terms,
            "out_features": self.out_features,
            "num_subnets": self.num_subnets,
            "hidden_sizes": list(self.network.hidden_sizes),
            "activation": self.network.activation,
            "dropout": self.network.dropout,
        }

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        validate_input_shape(input, (self.num_terms, 1))
        outputs = self.network(input.repeat_interleave(self.num_subnets, dim=1))
        outputs = outputs.reshape(-1, self.num_terms, self.num_subnets)
        return torch.einsum("bfs,fst->bft", outputs, self.task_weight)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of the subnetworks and of the tasks,
        with the term of each of their rows: a term has one row per
        subnetwork.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension).
        """
        terms = torch.arange(self.num_terms, device=self.task_weight.device)
        return [
            # The rows of the network are the subnetworks, ``num_subnets`` per term.
            *[(parameter, rows // self.num_subnets) for parameter, rows in self.network.weights()],
            (self.task_weight, terms),
        ]

    def select(self, index: torch.Tensor) -> MultitaskShapeModule:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("task_weight",), index)
        # The subnetworks of a term are consecutive groups of the network.
        offsets = torch.arange(self.num_subnets, device=index.device)
        module.network = self.network.select(
            (index.unsqueeze(1) * self.num_subnets + offsets).flatten()
        )
        return module

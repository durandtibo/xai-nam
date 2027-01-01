r"""Contain the Higher-Order Neural Additive Model (HONAM).

Reference: Higher-order Neural Additive Models: An Interpretable Machine
Learning Model with Feature Interactions. Kim M., Choi H.-S., Kim J.
2022. (
https://arxiv.org/pdf/2209.15409)
"""

from __future__ import annotations

__all__ = ["HONAM"]

import itertools
import math
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_ge, validate_isinstance
from torch import nn

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import Block
from xainam.models.registry import register_block
from xainam.shapes import MLPShapeModule
from xainam.tasks import Task
from xainam.utils.validation import validate_feature_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


@register_block
class _HONAMTerms(Block):
    r"""Implement the terms of ``HONAM``: all the sets of at most
    ``order`` features.

    Args:
        num_features: The number of input features.
        task: The task of the model, which gives the number of outputs.
        order: The largest number of features of a term.
        embedding_dim: The size of the representation of a feature.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer.
        dropout: The dropout probability inside the subnetworks.
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int,
        *,
        order: int,
        embedding_dim: int,
        hidden_sizes: Sequence[int],
        activation: str,
        dropout: float,
    ) -> None:
        terms = [
            term
            for size in range(1, order + 1)
            for term in itertools.combinations(range(num_features), size)
        ]
        super().__init__(terms)
        self.num_features = num_features
        self.num_outputs = num_outputs
        self.order = order
        self.embedding_dim = embedding_dim
        self.shape_module: MLPShapeModule = MLPShapeModule(
            num_features,
            1,
            embedding_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        self.order_weight: nn.Parameter = nn.Parameter(
            torch.empty(order, embedding_dim, num_outputs)
        )
        bound = 1.0 / math.sqrt(embedding_dim)
        nn.init.uniform_(self.order_weight, -bound, bound)
        for size in range(1, order + 1):
            index = torch.tensor([term for term in terms if len(term) == size])
            self.register_buffer(f"term_index_{size}", index, persistent=False)

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the block.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_features": self.num_features,
            "num_outputs": self.num_outputs,
            "order": self.order,
            "embedding_dim": self.embedding_dim,
            "hidden_sizes": list(self.shape_module.hidden_sizes),
            "activation": self.shape_module.activation,
            "dropout": self.shape_module.dropout,
        }

    def compute_embeddings(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the representation of each feature.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The representations, of shape
                ``(batch_size, num_features, embedding_dim)``.
        """
        return self.shape_module(input.unsqueeze(-1))

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        embeddings = self.compute_embeddings(input)
        contributions = []
        for size, weight in enumerate(self.order_weight.unbind(dim=0), start=1):
            index = self.get_buffer(f"term_index_{size}")
            products = embeddings[:, index].prod(dim=2)
            contributions.append(products @ weight)
        return torch.cat(contributions, dim=1)


class HONAM(AdditiveModel):
    r"""Implement the Higher-Order NAM: interactions of any order built
    from one representation per feature.

    A subnetwork maps each feature to a vector of size
    ``embedding_dim``. The interaction of distinct features is the
    elementwise product of their vectors, and a linear layer per order
    maps it to the outputs. There is one term per subset of at most
    ``order`` distinct features, so the number of terms grows as
    ``num_features ** order``. The number of parameters only grows
    linearly with ``num_features`` and ``order``.

    The sum of the terms of an order equals the elementary symmetric
    polynomial that the paper computes recursively.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        order: The largest number of features of a term, at most
            ``num_features``.
        embedding_dim: The size of the representation of a feature.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``order`` is larger
            than ``num_features``, if ``activation`` is not ``'relu'`` or
            ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import HONAM
        >>> from xainam.tasks import Regression
        >>> model = HONAM(schema=Schema.numeric(3), task=Regression(), order=3, embedding_dim=8, hidden_sizes=(16,))
        >>> model.terms
        ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 7, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        order: int = 2,
        embedding_dim: int = 32,
        hidden_sizes: Sequence[int] = (32, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_positive_int(order, name="order")
        validate_ge(num_features, order, name="num_features")
        validate_positive_int(embedding_dim, name="embedding_dim")
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        block = _HONAMTerms(
            num_features,
            num_outputs,
            order=order,
            embedding_dim=embedding_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        super().__init__(
            schema,
            [block],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        self.order = order
        self.embedding_dim = embedding_dim

    def compute_embeddings(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the representation of each feature.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The representations, of shape
                ``(batch_size, num_features, embedding_dim)``.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        validate_feature_shape(input, self.num_features)
        block = self._find_block(_HONAMTerms)
        return block.compute_embeddings(self._scale(input))

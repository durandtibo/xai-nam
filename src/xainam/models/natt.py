r"""Contain the Neural Additive Tabular Transformer Network (NATT).

Reference: Interpretable Additive Tabular Transformer Networks.
Thielmann A., Reuter A., Kneib T., Rügamer D., Säfken B. TMLR 2024. (
https://openreview.net/forum?id=TdJ7lpzAkD)
"""

from __future__ import annotations

__all__ = ["NATT"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_lt
from torch import nn

from xainam.models.base import BaseAdditiveModel
from xainam.nn import TransformerBlock
from xainam.shapes import MLPShapeModule
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class NATT(BaseAdditiveModel):
    r"""Implement the Neural Additive Tabular Transformer Network: one
    subnetwork per numerical feature and one transformer for all the
    categorical features.

    The terms are the numerical features, one by one and in their order,
    followed by one term with all the categorical features, which can
    model any interaction between them. That term is computed from the
    ``[cls]`` token of a transformer over the embeddings of the
    categories, followed by a multilayer perceptron.

    A categorical feature is a column of the input holding category codes
    ``0``, ``1``, ... (values are rounded down). A code out of range or a
    missing value (NaN) has the embedding of the unknown category.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        categorical_features: The number of categories of each
            categorical feature, indexed by the feature. The other
            features are numerical.
        embedding_dim: The size of the embeddings of the categories.
        num_layers: The number of transformer blocks.
        num_heads: The number of attention heads.
        attention_dropout: The dropout probability of the attention
            weights.
        ff_dropout: The dropout probability in the feed-forward networks.
        head_hidden_sizes: The number of units of each hidden layer of
            the network applied to the ``[cls]`` token.
        head_dropout: The dropout probability in that network.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks of the numerical features.
        dropout: The dropout probability inside those subnetworks.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size or a feature index is not an integer.
        ValueError: if a size is lower than 1, if
            ``categorical_features`` is empty or has an index out of
            range, if ``num_heads`` does not divide ``embedding_dim``, or
            if a dropout probability is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NATT
        >>> model = NATT(num_features=4, categorical_features={1: 3, 3: 5}, embedding_dim=8)
        >>> model.terms
        ((0,), (2,), (1, 3))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        categorical_features: Mapping[int, int],
        embedding_dim: int = 64,
        num_layers: int = 4,
        num_heads: int = 4,
        attention_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        head_hidden_sizes: Sequence[int] = (64, 32),
        head_dropout: float = 0.1,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        validate_positive_int(num_layers, name="num_layers")
        validate_positive_int(embedding_dim, name="embedding_dim")
        for size in head_hidden_sizes:
            validate_positive_int(size, name="head_hidden_sizes")
        validate_ge(head_dropout, 0.0, name="head_dropout")
        validate_lt(head_dropout, 1.0, name="head_dropout")
        if not categorical_features:
            msg = "Expected at least one categorical feature"
            raise ValueError(msg)
        for index, cardinality in categorical_features.items():
            validate_int(index, name="feature index")
            validate_ge(index, 0, name="feature index")
            validate_lt(index, num_features, name="feature index")
            validate_positive_int(cardinality, name="number of categories")
        categorical = dict(sorted(categorical_features.items()))
        numerical = [i for i in range(num_features) if i not in categorical]
        super().__init__(
            num_features,
            [(i,) for i in numerical] + [tuple(categorical)],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.categorical_features = categorical
        self.numerical_features = tuple(numerical)
        self.shape_module: MLPShapeModule | None = None
        if numerical:
            self.shape_module = MLPShapeModule(
                len(numerical), 1, num_outputs, hidden_sizes=hidden_sizes, dropout=dropout
            )
        # Each feature has its categories followed by the unknown category in one table.
        sizes = [cardinality + 1 for cardinality in categorical.values()]
        self.embedding: nn.Embedding = nn.Embedding(sum(sizes), embedding_dim)
        self.cls_token: nn.Parameter = nn.Parameter(torch.empty(embedding_dim))
        nn.init.normal_(self.cls_token)
        self.blocks: nn.ModuleList = nn.ModuleList(
            TransformerBlock(
                embedding_dim,
                num_heads,
                attention_dropout=attention_dropout,
                ff_dropout=ff_dropout,
            )
            for _ in range(num_layers)
        )
        layers: list[nn.Module] = [nn.LayerNorm(embedding_dim)]
        size = embedding_dim
        for hidden_size in head_hidden_sizes:
            layers += [nn.Linear(size, hidden_size), nn.ReLU(), nn.Dropout(head_dropout)]
            size = hidden_size
        output = nn.Linear(size, num_outputs, bias=False)
        # The reference code starts with a categorical term close to zero.
        nn.init.normal_(output.weight, std=1e-4)
        self.head: nn.Sequential = nn.Sequential(*layers, output)
        for name, values in (
            ("numerical_index", numerical),
            ("categorical_index", list(categorical)),
            ("cardinalities", list(categorical.values())),
            ("table_offsets", [sum(sizes[:i]) for i in range(len(sizes))]),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=torch.long), persistent=False)
        self.numerical_index: torch.Tensor
        self.categorical_index: torch.Tensor
        self.cardinalities: torch.Tensor
        self.table_offsets: torch.Tensor

    def compute_codes(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the category code of each categorical feature.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The codes, of shape
                ``(batch_size, num_categorical_features)``. The unknown
                category of a feature is its number of categories.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        self._validate_features(input)
        values = input[:, self.categorical_index].floor()
        known = (values >= 0) & (values < self.cardinalities)
        return torch.where(known, values, self.cardinalities).long()

    def compute_attention(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002
        r"""Apply the transformer to the categorical features.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The ``[cls]`` token after the last block, of shape
                ``(batch_size, embedding_dim)``, and the attention of
                the ``[cls]`` token to each categorical feature,
                averaged over the blocks and the heads, of shape
                ``(batch_size, num_categorical_features)``.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        embeddings = self.embedding(self.compute_codes(input) + self.table_offsets)
        cls_token = self.cls_token.expand(input.shape[0], 1, -1)
        tokens = torch.cat([cls_token, embeddings], dim=1)
        attentions = []
        for block in self.blocks:
            tokens, attention = block(tokens, return_attention=True)
            attentions.append(attention[:, :, 0, 1:])
        return tokens[:, 0], torch.stack(attentions, dim=2).mean(dim=(1, 2))

    @torch.no_grad()
    def categorical_importance(self, data: torch.Tensor) -> torch.Tensor:
        r"""Compute the importance of each categorical feature from the
        attention of the ``[cls]`` token.

        Args:
            data: The features, of shape
                ``(num_samples, num_features)``.

        Returns:
            The mean attention to each categorical feature, in increasing
                order of the features, of shape
                ``(num_categorical_features,)``. The values do not sum to
                one: the ``[cls]`` token also attends to itself.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)``.
        """
        with module_mode(self):
            self.eval()
            return self.compute_attention(data)[1].mean(dim=0)

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        cls_token, _ = self.compute_attention(input)
        categorical = self.head(cls_token).unsqueeze(1)
        if self.shape_module is None:
            return categorical
        numerical = self.shape_module(input[:, self.numerical_index].unsqueeze(-1))
        return torch.cat([numerical, categorical], dim=1)

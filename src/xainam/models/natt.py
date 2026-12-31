r"""Contain the Neural Additive Tabular Transformer Network (NATT).

Reference: Interpretable Additive Tabular Transformer Networks.
Thielmann A., Reuter A., Kneib T., Rügamer D., Säfken B. TMLR 2024. (
https://openreview.net/forum?id=TdJ7lpzAkD)
"""

from __future__ import annotations

__all__ = ["NATT"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_isinstance
from torch import nn

from xainam.data import MinMaxScaler
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import Block, FeatureTerms
from xainam.models.registry import register_block
from xainam.nn import TransformerBlock
from xainam.shapes import MLPShapeModule
from xainam.tasks import Task
from xainam.utils.device import move_to_module
from xainam.utils.missing import split_with_mask, validate_features
from xainam.utils.mode import module_mode
from xainam.utils.state import save_config
from xainam.utils.validation import (
    validate_feature_shape,
    validate_index,
    validate_positive_int,
    validate_probability,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@register_block
class _CategoricalTerms(Block):
    r"""Implement the term of the categorical features of ``NATT``, one
    transformer for all of them.

    Args:
        categorical: The number of categories of each categorical
            feature, in increasing order of the features.
        num_outputs: The number of outputs.
        embedding_dim: The size of the embedding of a category.
        num_layers: The number of transformer layers.
        num_heads: The number of attention heads.
        attention_dropout: The dropout probability of the attention.
        ff_dropout: The dropout probability of the feed forward layers.
        head_hidden_sizes: The number of units of each hidden layer of
            the head.
        head_dropout: The dropout probability of the head.

    A missing category (NaN) is the unknown category, so the block
    handles the missing values itself. The ``state_dict`` stores the
    numbers of categories, so it only loads into a block with the same
    ones.
    """

    handles_missing = True

    def __init__(
        self,
        categorical: Mapping[int, int],
        num_outputs: int,
        *,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        attention_dropout: float,
        ff_dropout: float,
        head_hidden_sizes: Sequence[int],
        head_dropout: float,
    ) -> None:
        super().__init__([tuple(categorical)])
        sizes = [cardinality + 1 for cardinality in categorical.values()]
        self.embedding: nn.Embedding = nn.Embedding(sum(sizes), embedding_dim)
        self.cls_token: nn.Parameter = nn.Parameter(torch.empty(embedding_dim))
        nn.init.normal_(self.cls_token)
        self.layers: nn.ModuleList = nn.ModuleList(
            TransformerBlock(
                embedding_dim,
                num_heads,
                attention_dropout=attention_dropout,
                ff_dropout=ff_dropout,
            )
            for _ in range(num_layers)
        )
        head: list[nn.Module] = [nn.LayerNorm(embedding_dim)]
        size = embedding_dim
        for hidden_size in head_hidden_sizes:
            head += [nn.Linear(size, hidden_size), nn.ReLU(), nn.Dropout(head_dropout)]
            size = hidden_size
        output = nn.Linear(size, num_outputs, bias=False)
        # The reference code starts with a categorical term close to zero.
        nn.init.normal_(output.weight, std=1e-4)
        self.head: nn.Sequential = nn.Sequential(*head, output)
        for name, values in (
            ("categorical_index", list(categorical)),
            ("table_offsets", [sum(sizes[:i]) for i in range(len(sizes))]),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=torch.long), persistent=False)
        # Saved: they say which rows of the embedding belong to each feature.
        self.register_buffer(
            "cardinalities", torch.tensor(list(categorical.values())), persistent=False
        )
        self.arguments: dict[str, Any] = {
            # A list of pairs: the keys of a JSON object are strings.
            "categorical": [[index, cardinality] for index, cardinality in categorical.items()],
            "num_outputs": num_outputs,
            "embedding_dim": embedding_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "attention_dropout": float(attention_dropout),
            "ff_dropout": float(ff_dropout),
            "head_hidden_sizes": list(head_hidden_sizes),
            "head_dropout": float(head_dropout),
        }
        save_config(self, cardinalities=list(categorical.values()))
        self.categorical_index: torch.Tensor
        self.cardinalities: torch.Tensor
        self.table_offsets: torch.Tensor

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the block.

        Returns:
            The arguments, as JSON types.
        """
        return dict(self.arguments)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> _CategoricalTerms:
        r"""Build the block from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new block.
        """
        arguments = dict(config)
        return cls(dict(arguments.pop("categorical")), **arguments)

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the ``[cls]`` token, which is not a weight.

        Returns:
            ``cls_token``.
        """
        return [self.cls_token]

    def compute_codes(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the category code of each categorical feature.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The codes, of shape
                ``(batch_size, num_categorical_features)``. The unknown
                category of a feature is its number of categories.
        """
        values = input[:, self.categorical_index].floor()
        known = (values >= 0) & (values < self.cardinalities)
        return torch.where(known, values, self.cardinalities).long()

    def compute_attention(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: A002
        r"""Apply the transformer to the categorical features.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The ``[cls]`` token after the last layer, and the attention
                of the ``[cls]`` token to each categorical feature.
        """
        embeddings = self.embedding(self.compute_codes(input) + self.table_offsets)
        cls_token = self.cls_token.expand(input.shape[0], 1, -1)
        tokens = torch.cat([cls_token, embeddings], dim=1)
        attentions = []
        for layer in self.layers:
            tokens, attention = layer(tokens, return_attention=True)
            attentions.append(attention[:, :, 0, 1:])
        return tokens[:, 0], torch.stack(attentions, dim=2).mean(dim=(1, 2))

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        cls_token, _ = self.compute_attention(input)
        return self.head(cls_token).unsqueeze(1)


class NATT(AdditiveModel):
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
    value marked as missing has the embedding of the unknown category,
    also with ``missing_values=True``: the other categories of the sample
    keep their effect.

    The ``state_dict`` stores the numbers of categories, so it only loads
    into a model with the same ones.

    Args:
        num_features: The number of input features.
        task: The task of the model, which gives the number of outputs.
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
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values of the numerical features, encoded as NaN, with a
            learned contribution per term.

    Raises:
        TypeError: if a size or a feature index is not an integer, or if ``missing_values``
            is not a ``bool``.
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
        >>> from xainam.tasks import Regression
        >>> model = NATT(num_features=4, task=Regression(), categorical_features={1: 3, 3: 5}, embedding_dim=8)
        >>> model.terms
        ((0,), (2,), (1, 3))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        task: Task,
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
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        validate_positive_int(num_layers, name="num_layers")
        validate_positive_int(embedding_dim, name="embedding_dim")
        for size in head_hidden_sizes:
            validate_positive_int(size, name="head_hidden_sizes")
        validate_probability(head_dropout, name="head_dropout")
        if not categorical_features:
            msg = "Expected at least one categorical feature"
            raise ValueError(msg)
        for index, cardinality in categorical_features.items():
            validate_index(index, num_features, name="feature index")
            validate_positive_int(cardinality, name="number of categories")
        categorical = dict(sorted(categorical_features.items()))
        numerical = [i for i in range(num_features) if i not in categorical]
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        blocks: list[Block] = []
        if numerical:
            module = MLPShapeModule(
                len(numerical), 1, num_outputs, hidden_sizes=hidden_sizes, dropout=dropout
            )
            blocks.append(FeatureTerms([(i,) for i in numerical], module))
        blocks.append(
            _CategoricalTerms(
                categorical,
                num_outputs,
                embedding_dim=embedding_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                attention_dropout=attention_dropout,
                ff_dropout=ff_dropout,
                head_hidden_sizes=head_hidden_sizes,
                head_dropout=head_dropout,
            )
        )
        super().__init__(
            num_features,
            blocks,
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        # The category codes are not scaled.
        self.scaler = MinMaxScaler(num_features, features=numerical)
        self.categorical_features = categorical
        self.numerical_features = tuple(numerical)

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
        validate_feature_shape(input, self.num_features)
        return self._categorical_block().compute_codes(input)

    @torch.no_grad()
    def compute_attention(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Apply the transformer to the categorical features.

        The transformer is evaluated without dropout and without
        gradients, and the mode of the model is restored.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            missing: The mask of the missing values of ``input``, of the
                same shape and type ``bool``. ``input`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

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
        validate_feature_shape(input, self.num_features)
        validate_features(input, missing)
        with module_mode(self):
            self.eval()
            cls_token, attention = self._categorical_block().compute_attention(
                move_to_module(input, self)
            )
        return cls_token.to(input.device), attention.to(input.device)

    @torch.no_grad()
    def categorical_importance(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the importance of each categorical feature from the
        attention of the ``[cls]`` token.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            batch_size: The number of rows evaluated at once.
            missing: The mask of the missing values of ``features``, of the
                same shape and type ``bool``. ``features`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

        Returns:
            The mean attention to each categorical feature, in increasing
                order of the features, of shape
                ``(num_categorical_features,)``. The values do not sum to
                one: the ``[cls]`` token also attends to itself.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1,
                or if ``features`` does not have the shape
                ``(num_samples, num_features)`` or has no sample.
        """
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(features, self.num_features, min_samples=1)
        validate_features(features, missing)
        with module_mode(self):
            self.eval()
            totals = [
                self.compute_attention(
                    batch,
                    missing=mask,
                )[1].sum(dim=0)
                for batch, mask in split_with_mask(features, missing, batch_size)
            ]
            return (torch.stack(totals).sum(dim=0) / len(features)).to(features.device)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return no parameter: the categorical features share one
        transformer, so a penalty on whole terms would not act on them.

        Returns:
            An empty list.
        """
        return []

    def _categorical_block(self) -> _CategoricalTerms:
        r"""Return the block of the categorical features.

        Returns:
            The block.
        """
        return self._find_block(_CategoricalTerms)

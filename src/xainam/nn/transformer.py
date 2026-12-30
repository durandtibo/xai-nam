r"""Contain a transformer encoder block that returns its attention
weights."""

from __future__ import annotations

__all__ = ["TransformerBlock"]

import math

import torch
from torch import nn
from torch.nn import functional

from xainam.utils.state import save_config
from xainam.utils.validation import (
    validate_input_shape,
    validate_positive_int,
    validate_probability,
)


class TransformerBlock(nn.Module):
    r"""Implement a pre-normalization transformer encoder block with
    multi-head self-attention, which can return the attention weights.

    It computes ``h = x + attention(norm(x))`` followed by
    ``h + feed_forward(norm(h))``, with a GELU feed-forward network.

    The ``state_dict`` stores ``num_heads``, so it only loads into a
    block with the same number of heads.

    Args:
        embedding_dim: The size of the tokens.
        num_heads: The number of attention heads, which must divide
            ``embedding_dim``.
        ff_dim: The size of the hidden layer of the feed-forward
            network. ``None`` means ``4 * embedding_dim``.
        attention_dropout: The dropout probability of the attention
            weights.
        ff_dropout: The dropout probability in the feed-forward network.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``num_heads`` does not
            divide ``embedding_dim``, or if a dropout probability is not
            in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_tokens, embedding_dim)``.
        - Output: the tokens, with the shape of the input.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import TransformerBlock
        >>> block = TransformerBlock(8, 2)
        >>> block(torch.zeros(5, 3, 8)).shape
        torch.Size([5, 3, 8])
        >>> tokens, attention = block(torch.zeros(5, 3, 8), return_attention=True)
        >>> tokens.shape, attention.shape
        (torch.Size([5, 3, 8]), torch.Size([5, 2, 3, 3]))

        ```
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        *,
        ff_dim: int | None = None,
        attention_dropout: float = 0.0,
        ff_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        validate_positive_int(embedding_dim, name="embedding_dim")
        validate_positive_int(num_heads, name="num_heads")
        if embedding_dim % num_heads:
            msg = f"num_heads ({num_heads}) must divide embedding_dim ({embedding_dim})"
            raise ValueError(msg)
        ff_dim = 4 * embedding_dim if ff_dim is None else ff_dim
        validate_positive_int(ff_dim, name="ff_dim")
        validate_probability(attention_dropout, name="attention_dropout")
        validate_probability(ff_dropout, name="ff_dropout")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        save_config(self, num_heads=num_heads)
        self.attention_norm: nn.LayerNorm = nn.LayerNorm(embedding_dim)
        self.query_key_value: nn.Linear = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.output: nn.Linear = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout: nn.Dropout = nn.Dropout(attention_dropout)
        self.feed_forward_norm: nn.LayerNorm = nn.LayerNorm(embedding_dim)
        self.feed_forward: nn.Sequential = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(ff_dropout),
            nn.Linear(ff_dim, embedding_dim),
        )

    def forward(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        r"""Apply the block to a batch of sequences of tokens.

        Args:
            input: The tokens, of shape
                ``(batch_size, num_tokens, embedding_dim)``.
            return_attention: If ``True``, the attention weights are
                returned too.

        Returns:
            The new tokens, of the same shape. With
                ``return_attention``, a pair of the new tokens and the
                attention weights, before dropout, of shape
                ``(batch_size, num_heads, num_tokens, num_tokens)``.

        Raises:
            ValueError: if ``input`` does not have 3 dimensions or its
                last one is not ``embedding_dim``.
        """
        validate_input_shape(input, (self.embedding_dim,))
        if input.ndim != 3:
            msg = (
                f"Expected an input of shape (batch_size, num_tokens, {self.embedding_dim}) "
                f"but received {tuple(input.shape)}"
            )
            raise ValueError(msg)
        head_dim = self.embedding_dim // self.num_heads
        projected = self.query_key_value(self.attention_norm(input))
        query, key, value = (
            projected.reshape(input.shape[0], input.shape[1], 3, self.num_heads, head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(dim=0)
        )
        scores = query @ key.transpose(-2, -1) / math.sqrt(head_dim)
        attention = functional.softmax(scores, dim=-1)
        attended = torch.matmul(self.attention_dropout(attention), value)
        hidden = input + self.output(attended.transpose(1, 2).flatten(2))
        tokens = hidden + self.feed_forward(self.feed_forward_norm(hidden))
        return (tokens, attention) if return_attention else tokens

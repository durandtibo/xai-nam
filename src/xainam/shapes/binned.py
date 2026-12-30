r"""Contain the shape module made of embeddings of bins."""

from __future__ import annotations

__all__ = ["BinnedShapeModule"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.utils.bins import compute_bin_edges
from xainam.utils.state import save_config
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class BinnedShapeModule(BaseShapeModule):
    r"""Implement the shape functions of DNAMite: a small network applied
    to embeddings of the bins of a feature, smoothed over neighbouring
    bins.

    The value of a feature is replaced by the index of its bin. Its
    representation is the sum of the embeddings of the bins at most
    ``kernel_size`` bins away, weighted by ``exp(-d**2 / (2 gamma))``
    where ``d`` is the distance in bins (the weights are not
    normalized). A network specific to the term maps it to the
    contribution. Missing values (NaN) have their own bin, ``0``, which
    is not smoothed with the other bins.

    The bins are first evenly spaced over ``[-1, 1]``. ``fit_bins``
    places them at quantiles of the data.

    The ``state_dict`` stores ``kernel_size`` and ``gamma``, so it only
    loads into a module with the same values.

    Args:
        num_terms: The number of terms.
        out_features: The number of outputs of each term.
        num_bins: The maximum number of bins of each feature, without
            the missing bin.
        embedding_dim: The size of the embedding of a bin.
        hidden_sizes: The number of units of each hidden layer of the
            networks.
        kernel_size: The number of neighbouring bins used on each side.
        gamma: The strength of the smoothing. ``0`` means no smoothing.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``kernel_size`` is
            negative, or if ``gamma`` is negative or not finite.

    Shape:
        - Input: ``(batch_size, num_terms, 1)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import BinnedShapeModule
        >>> module = BinnedShapeModule(3, 2, num_bins=16, embedding_dim=8)
        >>> module(torch.zeros(4, 3, 1)).shape
        torch.Size([4, 3, 2])

        ```
    """

    handles_missing = True

    def __init__(
        self,
        num_terms: int,
        out_features: int,
        *,
        num_bins: int = 32,
        embedding_dim: int = 32,
        hidden_sizes: Sequence[int] = (32, 32),
        kernel_size: int = 3,
        gamma: float = 1.0,
    ) -> None:
        super().__init__(num_terms, 1, out_features)
        validate_positive_int(num_bins, name="num_bins")
        validate_positive_int(embedding_dim, name="embedding_dim")
        validate_int(kernel_size, name="kernel_size")
        validate_ge(kernel_size, 0, name="kernel_size")
        validate_finite(gamma, name="gamma")
        validate_ge(gamma, 0.0, name="gamma")
        self.num_bins = num_bins
        self.embedding_dim = embedding_dim
        self.kernel_size = kernel_size
        self.gamma = float(gamma)
        save_config(self, gamma=self.gamma, kernel_size=kernel_size)
        # The first embedding of each term is the one of the missing values.
        self.embeddings: nn.Parameter = nn.Parameter(
            torch.empty(num_terms, num_bins + 1, embedding_dim)
        )
        self.network: MLPShapeModule = MLPShapeModule(
            num_terms, embedding_dim, out_features, hidden_sizes=hidden_sizes
        )
        self.register_buffer("edges", torch.empty(num_terms, num_bins - 1))
        self.register_buffer("bin_counts", torch.empty(num_terms, dtype=torch.long))
        offsets = torch.arange(-kernel_size, kernel_size + 1)
        if gamma > 0:
            weights = torch.exp(-offsets.to(torch.get_default_dtype()).square() / (2 * gamma))
        else:
            weights = (offsets == 0).to(torch.get_default_dtype())
        self.register_buffer("kernel_offsets", offsets, persistent=False)
        self.register_buffer("kernel_weights", weights, persistent=False)
        self.edges: torch.Tensor
        self.bin_counts: torch.Tensor
        self.kernel_offsets: torch.Tensor
        self.kernel_weights: torch.Tensor
        self._reset_buffers()
        nn.init.normal_(self.embeddings)

    def extra_repr(self) -> str:
        return (
            f"num_terms={self.num_terms}, out_features={self.out_features}, "
            f"num_bins={self.num_bins}, embedding_dim={self.embedding_dim}, "
            f"kernel_size={self.kernel_size}, gamma={self.gamma}"
        )

    def reset_parameters(self) -> None:
        r"""Reset the embeddings and the networks, and put back the
        evenly spaced bins."""
        self._reset_buffers()
        nn.init.normal_(self.embeddings)
        self.network.reset_parameters()

    def initialize(self, input: torch.Tensor) -> None:  # noqa: A002
        r"""Place the bins at quantiles of the data, with ``fit_bins``.

        Args:
            input: The values, of shape
                ``(num_samples, num_terms, 1)``.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(num_samples, num_terms, 1)`` or a term has no observed
                value.
        """
        validate_input_shape(input, (self.num_terms, 1))
        self.fit_bins(input[..., 0])

    @torch.no_grad()
    def fit_bins(self, data: torch.Tensor) -> None:
        r"""Place the bins of each term at quantiles of the data.

        A feature with at most ``num_bins`` distinct values has one bin
        per value. The missing values (NaN) are ignored.

        Args:
            data: The values, of shape ``(num_samples, num_terms)``.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_terms)`` or a term has no observed
                value.
        """
        validate_input_shape(data, (self.num_terms,))
        if data.ndim != 2 or (~torch.isnan(data)).sum(dim=0).amin() == 0:
            msg = (
                f"Expected data of shape (num_samples, {self.num_terms}) with observed "
                f"values in each column but received {tuple(data.shape)}"
            )
            raise ValueError(msg)
        self.edges.fill_(torch.inf)
        for term, column in enumerate(data.unbind(dim=1)):
            edges = compute_bin_edges(column[~torch.isnan(column)], self.num_bins)
            self.edges[term, : len(edges)] = edges
            self.bin_counts[term] = len(edges) + 1

    def compute_bins(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the bin of each value.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, 1)``.

        Returns:
            The indices of the bins, of shape
                ``(batch_size, num_terms)``: ``0`` for a missing value,
                otherwise from ``1`` to the number of bins of the term.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, 1)``.
        """
        validate_input_shape(input, (self.num_terms, 1))
        bins = 1 + (input > self.edges).sum(dim=-1)
        return torch.where(torch.isnan(input[..., 0]), 0, bins)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, 1)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, 1)``.
        """
        bins = self.compute_bins(input).unsqueeze(-1)
        neighbors = bins + self.kernel_offsets
        observed = (neighbors >= 1) & (neighbors <= self.bin_counts.unsqueeze(-1))
        used = torch.where(bins == 0, self.kernel_offsets == 0, observed)
        neighbors = torch.where(bins == 0, 0, neighbors.clamp(0, self.num_bins))
        terms = torch.arange(self.num_terms, device=input.device).unsqueeze(-1)
        weights = (self.kernel_weights * used).to(self.embeddings.dtype)
        embedded = torch.einsum("btk,btkd->btd", weights, self.embeddings[terms, neighbors])
        return self.network(embedded)

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters specific to each term: the embeddings
        and the parameters of the networks.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension).
        """
        terms = torch.arange(self.num_terms, device=self.embeddings.device)
        return [(parameter, terms) for parameter in (self.embeddings, *self.network.parameters())]

    def _reset_buffers(self) -> None:
        r"""Place the bins evenly over ``[-1, 1]``."""
        with torch.no_grad():
            self.edges.copy_(torch.linspace(-1.0, 1.0, self.num_bins + 1)[1:-1])
            self.bin_counts.fill_(self.num_bins)

r"""Contain the shape module made of embeddings of bins."""

from __future__ import annotations

__all__ = ["BinnedShapeModule"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_ge, validate_int
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.bins import compute_bin_edges
from xainam.utils.slicing import select_rows
from xainam.utils.state import save_config
from xainam.utils.validation import (
    validate_initialization_data,
    validate_input_shape,
    validate_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


@register_shape_module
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

    The bins are first evenly spaced over ``[-1, 1]``. ``initialize``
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
        self.hidden_sizes = tuple(hidden_sizes)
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

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_terms": self.num_terms,
            "out_features": self.out_features,
            "num_bins": self.num_bins,
            "embedding_dim": self.embedding_dim,
            "hidden_sizes": list(self.hidden_sizes),
            "kernel_size": self.kernel_size,
            "gamma": self.gamma,
        }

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

    @torch.no_grad()
    def initialize(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        generator: torch.Generator | None = None,  # noqa: ARG002
    ) -> None:
        r"""Place the bins of each term at quantiles of the data.

        A feature with at most ``num_bins`` distinct values has one bin
        per value. The missing values (NaN) are ignored.

        Args:
            input: The values, of shape
                ``(num_samples, num_terms, 1)``.
            generator: Not used.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(num_samples, num_terms, 1)``, a term has no observed
                value, or a value is infinite.
        """
        validate_initialization_data(input, (self.num_terms, 1))
        self.edges.fill_(torch.inf)
        for term, column in enumerate(input[..., 0].unbind(dim=1)):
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

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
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

    def select(self, index: torch.Tensor) -> BinnedShapeModule:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("embeddings", "edges", "bin_counts"), index)
        module.network = self.network.select(index)
        return module

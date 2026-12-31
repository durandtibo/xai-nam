r"""Contain the shape module made of a basis shared by all the terms."""

from __future__ import annotations

__all__ = ["BasisShapeModule"]

import math
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_isinstance
from torch import nn

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.registry import register_shape_module
from xainam.utils.slicing import select_rows
from xainam.utils.validation import (
    validate_input_shape,
    validate_positive_int,
    validate_probability,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


@register_shape_module
class BasisShapeModule(BaseShapeModule):
    r"""Implement the shape functions as linear combinations of basis
    functions shared by all the terms.

    This is the Neural Basis Model. A single multilayer perceptron (MLP)
    maps the features of a term to ``num_bases`` basis values, and the
    function of a term is a linear combination of them, with
    coefficients specific to the term. With several outputs, the
    function of a term is shared by the outputs and multiplied by a
    weight specific to the term and the output.

    Each hidden layer of the basis network is a linear layer followed by
    batch normalization, dropout and ReLU, and the output layer is
    followed by batch normalization and ReLU, as in the reference code.
    With batch normalization, the output of a sample depends on the
    other samples of the batch in training mode only.

    Args:
        num_terms: The number of terms.
        in_features: The number of features of each term (its order).
        out_features: The number of outputs of each term.
        num_bases: The number of basis functions.
        hidden_sizes: The number of units of each hidden layer of the
            basis network.
        dropout: The dropout probability after each hidden layer.
        basis_dropout: The probability to drop a basis value, for each
            sample and term, during training.
        batch_norm: If ``True``, the basis network uses batch
            normalization.

    Raises:
        TypeError: if a size is not an integer or ``batch_norm`` is not
            a ``bool``.
        ValueError: if a size is lower than 1, or if ``dropout`` or
            ``basis_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_terms, in_features)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import BasisShapeModule
        >>> module = BasisShapeModule(3, 1, 2, num_bases=5, hidden_sizes=(8,))
        >>> module(torch.zeros(4, 3, 1)).shape
        torch.Size([4, 3, 2])

        ```
    """

    def __init__(
        self,
        num_terms: int,
        in_features: int,
        out_features: int,
        *,
        num_bases: int = 100,
        hidden_sizes: Sequence[int] = (256, 128, 128),
        dropout: float = 0.0,
        basis_dropout: float = 0.0,
        batch_norm: bool = True,
    ) -> None:
        super().__init__(num_terms, in_features, out_features)
        validate_positive_int(num_bases, name="num_bases")
        for size in hidden_sizes:
            validate_positive_int(size, name="hidden_sizes")
        validate_probability(dropout, name="dropout")
        validate_probability(basis_dropout, name="basis_dropout")
        validate_isinstance(batch_norm, bool, name="batch_norm")
        self.num_bases = num_bases
        self.hidden_sizes = tuple(hidden_sizes)
        self.dropout = float(dropout)
        self.batch_norm = batch_norm

        layers: list[nn.Module] = []
        size = in_features
        for hidden_size in self.hidden_sizes:
            layers.append(nn.Linear(size, hidden_size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            layers += [nn.Dropout(dropout), nn.ReLU()]
            size = hidden_size
        layers.append(nn.Linear(size, num_bases))
        if batch_norm:
            layers.append(nn.BatchNorm1d(num_bases))
        layers.append(nn.ReLU())
        self.basis: nn.Sequential = nn.Sequential(*layers)
        self.basis_dropout: nn.Dropout = nn.Dropout(basis_dropout)
        self.coefficients: nn.Parameter = nn.Parameter(torch.empty(num_terms, num_bases))
        if out_features > 1:
            self.output_weight: nn.Parameter = nn.Parameter(torch.empty(num_terms, out_features))
        else:
            self.register_parameter("output_weight", None)
        self._reset_weights()

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module.

        Returns:
            The arguments, as JSON types.
        """
        return {
            **super().config(),
            "num_bases": self.num_bases,
            "hidden_sizes": list(self.hidden_sizes),
            "dropout": self.dropout,
            "basis_dropout": float(self.basis_dropout.p),
            "batch_norm": self.batch_norm,
        }

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, in_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_terms, in_features)``.
        """
        validate_input_shape(input, (self.num_terms, self.in_features))
        bases = self.basis(input.reshape(-1, self.in_features))
        bases = self.basis_dropout(bases.reshape(-1, self.num_terms, self.num_bases))
        # A product and a sum, not an ``einsum``, whose backward fails when compiled with
        # ``aot_eager`` and ``basis_dropout``.
        outputs = (bases * self.coefficients).sum(dim=-1, keepdim=True)
        return outputs if self.output_weight is None else outputs * self.output_weight

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters specific to each term: the coefficients
        and, with several outputs, the output weights.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension).
        """
        parameters = [self.coefficients]
        if self.output_weight is not None:
            parameters.append(self.output_weight)
        terms = torch.arange(self.num_terms, device=self.coefficients.device)
        return [(parameter, terms) for parameter in parameters]

    def reset_parameters(self) -> None:
        r"""Reset the parameters of the basis network and of the
        combinations."""
        for layer in self.basis:
            if isinstance(layer, nn.Linear | nn.BatchNorm1d):
                layer.reset_parameters()
        self._reset_weights()

    def _reset_weights(self) -> None:
        r"""Reset the coefficients and the output weights with the
        initialization of ``torch.nn.Linear``.

        The coefficients are sampled uniformly in
        ``[-1 / sqrt(num_bases), 1 / sqrt(num_bases)]`` and the output
        weights in ``[-1 / sqrt(num_terms), 1 / sqrt(num_terms)]``.
        """
        bound = 1.0 / math.sqrt(self.num_bases)
        nn.init.uniform_(self.coefficients, -bound, bound)
        if self.output_weight is not None:
            bound = 1.0 / math.sqrt(self.num_terms)
            nn.init.uniform_(self.output_weight, -bound, bound)

    def select(self, index: torch.Tensor) -> BasisShapeModule:
        r"""Build a module that computes some of the terms only, with the same shared bases.

        Args:
            index: The indices of the terms to keep, in their new order.

        Returns:
            The new module.
        """
        module = self._copy_with_num_terms(len(index))
        select_rows(module, ("coefficients", "output_weight"), index)
        return module

r"""Contain the Scalable Polynomial Additive Model (SPAM) of degree 2.

Reference: Scalable Interpretability via Polynomials. Dubey A.,
Radenovic F., Mahajan D. NeurIPS 2022. (
https://arxiv.org/pdf/2205.14108)
"""

from __future__ import annotations

__all__ = ["SPAM"]

import math
from typing import Any

import torch
from coola.validation import validate_isinstance
from torch import nn

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import Block
from xainam.models.registry import register_block
from xainam.tasks import Task
from xainam.utils.pairs import resolve_pairs
from xainam.utils.state import save_config
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int, validate_probability


@register_block
class _PolynomialTerms(Block):
    r"""Implement the terms of ``SPAM``: the main effects and all the
    pairs of a low-rank polynomial.

    Args:
        num_features: The number of input features.
        task: The task of the model, which gives the number of outputs.
        rank: The number of directions of the interactions.
        geometric_rescaling: If ``True``, the interactions use the signed
            square root of the features.
        basis_dropout: The probability to drop a direction during
            training.

    Raises:
        TypeError: if ``rank`` is not an integer or
            ``geometric_rescaling`` is not a ``bool``.
        ValueError: if ``rank`` is lower than 1 or ``basis_dropout`` is
            not in ``[0, 1)``.
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int,
        *,
        rank: int,
        geometric_rescaling: bool,
        basis_dropout: float,
    ) -> None:
        pairs = resolve_pairs(num_features)
        super().__init__([*main_effect_terms(num_features), *pairs])
        self.num_features = num_features
        self.num_outputs = num_outputs
        validate_positive_int(rank, name="rank")
        validate_isinstance(geometric_rescaling, bool, name="geometric_rescaling")
        validate_probability(basis_dropout, name="basis_dropout")
        self.rank = rank
        self.geometric_rescaling = geometric_rescaling
        save_config(self, geometric_rescaling=geometric_rescaling)
        self.basis_dropout: nn.Dropout = nn.Dropout(basis_dropout)
        self.linear_weight: nn.Parameter = nn.Parameter(torch.empty(num_features, num_outputs))
        self.directions: nn.Parameter = nn.Parameter(torch.empty(rank, num_features))
        self.singular_values: nn.Parameter = nn.Parameter(torch.empty(rank, num_outputs))
        self.register_buffer(
            "pair_index", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), persistent=False
        )
        self.pair_index: torch.Tensor
        self.reset_parameters()

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the block.

        Returns:
            The arguments, as JSON types.
        """
        return {
            "num_features": self.num_features,
            "num_outputs": self.num_outputs,
            "rank": self.rank,
            "geometric_rescaling": self.geometric_rescaling,
            "basis_dropout": float(self.basis_dropout.p),
        }

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        values = _signed_sqrt(input) if self.geometric_rescaling else input
        singular_values = self.basis_dropout(self.singular_values)
        first, second = self.pair_index[:, 0], self.pair_index[:, 1]
        # The entries of the matrix of the quadratic form, on and above its diagonal.
        diagonal = torch.einsum("ri,ro->io", self.directions.square(), singular_values)
        products = self.directions[:, first] * self.directions[:, second]
        upper = torch.einsum("rp,ro->po", products, singular_values)
        mains = input.unsqueeze(-1) * self.linear_weight + values.square().unsqueeze(-1) * diagonal
        # Each pair appears twice in the symmetric matrix.
        pairs = (values[:, first] * values[:, second]).unsqueeze(-1) * (2.0 * upper)
        return torch.cat([mains, pairs], dim=1)

    def reset_parameters(self) -> None:
        r"""Reset the weights.

        The linear weights and the directions are sampled uniformly in
        ``[-1 / sqrt(num_features), 1 / sqrt(num_features)]`` and the
        singular values in ``[-1 / sqrt(rank), 1 / sqrt(rank)]``.
        """
        bound = 1.0 / math.sqrt(self.num_features)
        nn.init.uniform_(self.linear_weight, -bound, bound)
        nn.init.uniform_(self.directions, -bound, bound)
        bound = 1.0 / math.sqrt(self.rank)
        nn.init.uniform_(self.singular_values, -bound, bound)


class SPAM(AdditiveModel):
    r"""Implement the Scalable Polynomial Additive Model of degree 2,
    with low-rank pairwise interactions.

    The prediction is
    ``bias + <u1, x> + sum over r of lambda_r <u_r, z>^2``, where ``z``
    is ``sign(x) * sqrt(|x|)`` with the geometric rescaling of the paper
    (equation 3) and ``x`` without it. The directions ``u_r`` are shared
    by the outputs; ``u1`` and ``lambda`` are specific to each output.

    The quadratic form is expanded into the terms of an additive model:
    the main effect of the feature ``i`` contains its linear part and its
    squared part, and there is one term per pair ``(i, j)`` with
    ``i < j``. The number of parameters grows linearly with the number
    of features, but the contributions, one per pair, grow
    quadratically.

    The ``state_dict`` stores ``geometric_rescaling``, so it only loads
    into a model with the same value.

    The model is for unit-bounded inputs, for example scaled to
    ``[-1, 1]``. The polynomials of higher degree and the neural variant
    of the paper are not implemented.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        rank: The number of directions of the pairwise interactions.
        geometric_rescaling: If ``True``, the interactions use
            ``sign(x) * sqrt(|x|)``, so that the product of two features
            has the scale of a feature.
        basis_dropout: The probability to drop a direction, through its
            ``lambda``, during training.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer or
            ``geometric_rescaling`` is not a ``bool``, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, or if ``basis_dropout``
            or ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import SPAM
        >>> from xainam.tasks import Regression
        >>> model = SPAM(schema=Schema.numeric(3), task=Regression(), rank=4)
        >>> model.terms
        ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 6, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        rank: int = 8,
        geometric_rescaling: bool = True,
        basis_dropout: float = 0.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        block = _PolynomialTerms(
            num_features,
            num_outputs,
            rank=rank,
            geometric_rescaling=geometric_rescaling,
            basis_dropout=basis_dropout,
        )
        super().__init__(
            schema,
            [block],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        self.rank = rank
        self.geometric_rescaling = geometric_rescaling

    def reset_parameters(self) -> None:
        r"""Initialize the weights of the polynomial again.

        The bias does not change.
        """
        block = self._find_block(_PolynomialTerms)
        block.reset_parameters()


def _signed_sqrt(values: torch.Tensor) -> torch.Tensor:
    r"""Compute ``sign(x) * sqrt(|x|)``, with a zero gradient at zero.

    Args:
        values: The input values.

    Returns:
        The signed square roots, with the shape of ``values``.
    """
    magnitude = values.abs()
    # The gradient of the square root is infinite at zero.
    nonzero = magnitude > 0
    roots = torch.where(nonzero, torch.where(nonzero, magnitude, 1.0).sqrt(), 0.0)
    return values.sign() * roots

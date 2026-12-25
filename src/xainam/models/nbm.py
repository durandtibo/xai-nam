r"""Contain the Neural Basis Model (NBM).

Reference: Neural Basis Models for Interpretability. Radenovic F., Dubey
A., Mahajan D. NeurIPS 2022. (
https://arxiv.org/pdf/2205.14120)
"""

from __future__ import annotations

__all__ = ["NBM"]

from typing import TYPE_CHECKING

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import BasisShapeModule
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class NBM(BaseAdditiveModel):
    r"""Implement the Neural Basis Model: the shape functions of all the
    features are linear combinations of a small set of learned basis
    functions.

    Compared with a ``NAM``, the number of parameters grows much more
    slowly with the number of features. The inputs are expected to be
    preprocessed, for example scaled to ``[0, 1]`` as in the paper.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        num_bases: The number of basis functions.
        hidden_sizes: The number of units of each hidden layer of the
            basis network.
        dropout: The dropout probability inside the basis network.
        basis_dropout: The probability to drop a basis value during
            training.
        batch_norm: If ``True``, the basis network uses batch
            normalization.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size is not an integer or ``batch_norm`` is not
            a ``bool``.
        ValueError: if a size is lower than 1, or if ``dropout``,
            ``basis_dropout`` or ``feature_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NBM
        >>> model = NBM(num_features=8, num_bases=10, hidden_sizes=(16, 8))
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        num_bases: int = 100,
        hidden_sizes: Sequence[int] = (256, 128, 128),
        dropout: float = 0.0,
        basis_dropout: float = 0.0,
        batch_norm: bool = True,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        super().__init__(
            num_features,
            [(i,) for i in range(num_features)],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.shape_module: BasisShapeModule = BasisShapeModule(
            num_features,
            1,
            num_outputs,
            num_bases=num_bases,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            basis_dropout=basis_dropout,
            batch_norm=batch_norm,
        )

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.shape_module(input.unsqueeze(-1))

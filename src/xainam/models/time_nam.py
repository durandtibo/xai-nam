r"""Contain the time-dependent Neural Additive Model of survival
analysis.

Reference: Extending the Neural Additive Model for Survival Analysis
with EHR Data. 2022. (
https://arxiv.org/pdf/2211.07814)
"""

from __future__ import annotations

__all__ = ["TimeNAM"]

from typing import TYPE_CHECKING

import torch

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import MLPShapeModule
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class TimeNAM(BaseAdditiveModel):
    r"""Implement the TimeNAM: a Cox-Time model whose log relative hazard
    is a sum of one function of each feature and the time.

    The input has one column per feature followed by the time, so the
    ``num_features`` attribute of the model is one more than the
    argument. The terms are the pairs ``(feature, time)``: the effect of
    a feature changes with time, without the proportional hazards
    assumption. Train it with ``CoxTimeLoss`` on the rows built by
    ``sample_risk_sets``. Scale the time like the features.

    Args:
        num_features: The number of features, without the time.
        num_outputs: The number of outputs.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features + 1)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import TimeNAM
        >>> model = TimeNAM(num_features=3, hidden_sizes=(16,))
        >>> model.terms
        ((0, 3), (1, 3), (2, 3))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        hidden_sizes: Sequence[int] = (64, 64),
        activation: str = "relu",
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        super().__init__(
            num_features + 1,
            [(i, num_features) for i in range(num_features)],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.time_index = num_features
        self.shape_module: MLPShapeModule = MLPShapeModule(
            num_features,
            2,
            num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        features = input[:, : self.time_index]
        time = input[:, self.time_index :].expand_as(features)
        return self.shape_module(torch.stack([features, time], dim=-1))

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._rows(self.shape_module.parameters(), torch.arange(self.num_terms))

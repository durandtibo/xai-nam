r"""Contain the time-dependent Neural Additive Model of survival
analysis.

Reference: Extending the Neural Additive Model for Survival Analysis
with EHR Data. 2022. (
https://arxiv.org/pdf/2211.07814)
"""

from __future__ import annotations

__all__ = ["TimeNAM"]

from typing import TYPE_CHECKING

from coola.validation import validate_ge

from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import MLPShapeModule
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class TimeNAM(AdditiveModel):
    r"""Implement the TimeNAM: a Cox-Time model whose log relative hazard
    is a sum of one function of each feature and the time.

    The input has one column per feature followed by the time, and
    ``num_features`` counts all of them. The terms are the pairs ``(feature, time)``: the effect of
    a feature changes with time, without the proportional hazards
    assumption. Train it with ``CoxTimeLoss`` on the rows built by
    ``sample_risk_sets``. Scale the time like the features.

    Args:
        num_features: The number of columns of the input: the
            features, followed by the time. At least 2.
        num_outputs: The number of outputs.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, encoded as NaN, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import TimeNAM
        >>> model = TimeNAM(num_features=4, hidden_sizes=(16,))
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
        missing_values: bool = False,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        validate_ge(num_features, 2, name="num_features")
        time_index = num_features - 1
        terms = [(i, time_index) for (i,) in main_effect_terms(time_index)]
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = MLPShapeModule(
            time_index,
            2,
            num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        super().__init__(
            num_features,
            [FeatureTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )
        self.time_index = time_index

    @property
    def shape_module(self) -> MLPShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(MLPShapeModule)

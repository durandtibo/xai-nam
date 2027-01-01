r"""Contain the time-dependent Neural Additive Model of survival
analysis.

Reference: Extending the Neural Additive Model for Survival Analysis
with EHR Data. 2022. (
https://arxiv.org/pdf/2211.07814)
"""

from __future__ import annotations

__all__ = ["TimeNAM"]

from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import MLPShapeModule
from xainam.tasks import Task
from xainam.utils.terms import main_effect_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class TimeNAM(AdditiveModel):
    r"""Implement the TimeNAM: a Cox-Time model whose log relative hazard
    is a sum of one function of each feature and the time.

    The input has one column per feature followed by the time, and the
    schema describes all of them. The terms are the pairs ``(feature, time)``: the effect of
    a feature changes with time, without the proportional hazards
    assumption. Train it with the ``CoxTime`` task on the rows built by
    ``sample_risk_sets``. Scale the time like the features.

    Args:
        schema: The schema of the columns of the input: the features,
            followed by the time. At least 2 columns.
        task: The task of the model, which gives the number of outputs.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import TimeNAM
        >>> from xainam.tasks import Regression
        >>> model = TimeNAM(schema=Schema.numeric(4), task=Regression(), hidden_sizes=(16,))
        >>> model.terms
        ((0, 3), (1, 3), (2, 3))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        hidden_sizes: Sequence[int] = (64, 64),
        activation: str = "relu",
        dropout: float = 0.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_ge(num_features, 2, name="num_features")
        time_index = num_features - 1
        terms = [(i, time_index) for (i,) in main_effect_terms(time_index)]
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        shape_module = MLPShapeModule(
            time_index,
            2,
            num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        super().__init__(
            schema,
            [FeatureTerms(terms, shape_module)],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        self.time_index = time_index

r"""Contain the spline Neural Additive Model.

Reference: Structural Neural Additive Models: Enhanced Interpretable
Machine Learning. Luber M., Thielmann A., Säfken B. 2023. (
https://arxiv.org/pdf/2302.09275)
"""

from __future__ import annotations

__all__ = ["SplineNAM"]

from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import SplineShapeModule
from xainam.tasks import Task
from xainam.utils.terms import main_effect_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class SplineNAM(AdditiveModel):
    r"""Implement the Neural Additive Model with one cubic regression
    spline with learnable knots per feature.

    It is the structural NAM of Luber et al. (called SNAM in the paper,
    not to be confused with the sparse NAM). Train it with
    ``SmoothnessPenalty`` to control the wiggliness of the functions.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        num_knots: The number of knots of each function, at least 3.
        domain: The interval over which the knots are first placed.
            Use ``initialize`` to place them at quantiles of the
            data instead.
        learnable_knots: If ``True``, the positions of the knots are
            trained.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer or ``learnable_knots`` is
            not a ``bool``, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``num_knots`` is lower
            than 3, if ``domain`` is not a pair of finite increasing
            numbers, or if ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import SplineNAM
        >>> from xainam.tasks import Regression
        >>> model = SplineNAM(schema=Schema.numeric(8), task=Regression(), num_knots=10)
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        num_knots: int = 10,
        domain: Sequence[float] = (-1.0, 1.0),
        learnable_knots: bool = True,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        terms = main_effect_terms(num_features)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        shape_module = SplineShapeModule(
            num_features,
            num_outputs,
            num_knots=num_knots,
            domain=domain,
            learnable_knots=learnable_knots,
        )
        super().__init__(
            schema,
            [FeatureTerms(terms, shape_module)],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

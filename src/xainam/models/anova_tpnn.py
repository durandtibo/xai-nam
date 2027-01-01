r"""Contain the functional ANOVA tensor product neural network (ANOVA-
TPNN).

Reference: Tensor Product Neural Networks for Functional ANOVA Model.
Park S., Kong I., Choi Y., Park C., Kim Y. ICML 2025. (
https://arxiv.org/pdf/2502.15215)
"""

from __future__ import annotations

__all__ = ["ANOVATPNN"]

from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import TensorProductShapeModule
from xainam.tasks import Task
from xainam.utils.pairs import resolve_pairs
from xainam.utils.terms import main_effect_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class ANOVATPNN(AdditiveModel):
    r"""Implement the ANOVA-TPNN: main effects and pairwise interactions
    that are identifiable by construction.

    The mean of a main effect is zero, and the mean of a pair is zero
    along each of its features, on reference values of the features. So
    the split between the main effects and the pairs is unique, without
    purification after training. Call ``initialize`` on the training
    data before training. The paper recommends mapping each feature to
    its quantiles first, which avoids large basis functions on outliers.

    The terms are the main effects, in the order of the features,
    followed by the pairs.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        pairs: The pairs of feature indices, or ``'all'`` for all of
            them. An empty sequence means no pair.
        num_bases: The number of basis functions of each term.
        num_reference: The number of reference values of each feature.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size or a feature index is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if a pair is invalid or
            appears twice, or if ``term_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import ANOVATPNN
        >>> from xainam.tasks import Regression
        >>> model = ANOVATPNN(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)], num_bases=10)
        >>> model.terms
        ((0,), (1,), (2,), (0, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 4, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        pairs: str | Sequence[Sequence[int]] = "all",
        num_bases: int = 30,
        num_reference: int = 1000,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        pairs = resolve_pairs(num_features, pairs)
        blocks = [
            FeatureTerms(
                terms,
                TensorProductShapeModule(
                    len(terms),
                    len(terms[0]),
                    num_outputs,
                    num_bases=num_bases,
                    num_reference=num_reference,
                ),
            )
            for terms in (main_effect_terms(num_features), pairs)
            if terms
        ]
        super().__init__(
            schema,
            blocks,
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

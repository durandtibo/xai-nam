r"""Contain the Neural Basis Models (NBM).

Reference: Neural Basis Models for Interpretability. Radenovic F., Dubey
A., Mahajan D. NeurIPS 2022. (
https://arxiv.org/pdf/2205.14120)
"""

from __future__ import annotations

__all__ = ["NBM"]

from functools import partial
from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import BasisShapeModule
from xainam.tasks import Task
from xainam.utils.pairs import resolve_pairs
from xainam.utils.terms import main_effect_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class NBM(AdditiveModel):
    r"""Implement the Neural Basis Model: the shape functions of all the
    features are linear combinations of a small set of learned basis
    functions.

    Compared with a ``NAM``, the number of parameters grows much more
    slowly with the number of features. The inputs are expected to be
    preprocessed, for example scaled to ``[0, 1]`` as in the paper.

    With ``pairs``, the terms are the main effects, in the order of the
    features, followed by the pairs. The main effects and the pairs have
    their own shape module. The split between a pair and the main effects
    of its features is not unique: use ``purify`` before reading them.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        pairs: The pairs of features that have an interaction term,
            after the main effects: ``'all'`` or a list of pairs of
            feature indices. Empty by default: no interaction.
        num_bases: The number of basis functions.
        hidden_sizes: The number of units of each hidden layer of the
            basis network.
        dropout: The dropout probability inside the basis network.
        basis_dropout: The probability to drop a basis value during
            training.
        batch_norm: If ``True``, the basis network uses batch
            normalization.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer or ``batch_norm`` is not
            a ``bool``, or if ``missing_values``
            is not a ``bool``.
        ValueError: if ``pairs`` is invalid or a pair appears twice,
            if a size is lower than 1, or if ``dropout``,
            ``basis_dropout`` or ``term_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NBM
        >>> from xainam.tasks import Regression
        >>> model = NBM(schema=Schema.numeric(8), task=Regression(), num_bases=10, hidden_sizes=(16, 8))
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])
        >>> model = NBM(schema=Schema.numeric(3), task=Regression(), pairs="all", num_bases=5, hidden_sizes=(8,))
        >>> model.pairs
        ((0, 1), (0, 2), (1, 2))

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        pairs: str | Sequence[Sequence[int]] = (),
        num_bases: int = 100,
        hidden_sizes: Sequence[int] = (256, 128, 128),
        dropout: float = 0.0,
        basis_dropout: float = 0.0,
        batch_norm: bool = True,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        terms = main_effect_terms(num_features)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        pairs = resolve_pairs(num_features, pairs)
        build = partial(
            BasisShapeModule,
            out_features=num_outputs,
            num_bases=num_bases,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            basis_dropout=basis_dropout,
            batch_norm=batch_norm,
        )
        blocks = [FeatureTerms(terms, build(len(terms), 1))]
        if pairs:
            blocks.append(FeatureTerms(pairs, build(len(pairs), 2)))
        super().__init__(
            schema,
            blocks,
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

r"""Contain the Neural Additive Models (NAM and multitask NAM).

Reference: Neural Additive Models: Interpretable Machine Learning with
Neural Nets. Agarwal R., Melnick L., Frosst N., Zhang X., Lengerich B.,
Caruana R., Hinton G. NeurIPS 2021. (
https://arxiv.org/pdf/2004.13912)
"""

from __future__ import annotations

__all__ = ["NAM", "MultitaskNAM"]

from functools import partial
from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import MLPShapeModule, MultitaskShapeModule
from xainam.tasks import Task
from xainam.utils.pairs import resolve_pairs
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class NAM(AdditiveModel):
    r"""Implement the Neural Additive Model, with one subnetwork per
    feature.

    The inputs are expected to be preprocessed, usually scaled to
    ``[-1, 1]`` as in the paper.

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
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a whole subnetwork
            during training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if ``pairs`` is invalid or a pair appears twice,
            if a size is lower than 1, if ``activation`` is not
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
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(8), task=Regression(), hidden_sizes=(16, 8), activation="exu")
        >>> output = model(torch.zeros(5, 8))
        >>> output.outputs.shape
        torch.Size([5, 1])
        >>> output.contributions.shape
        torch.Size([5, 8, 1])
        >>> model = NAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)], hidden_sizes=(4,))
        >>> model.terms
        ((0,), (1,), (2,), (0, 2))

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        pairs: str | Sequence[Sequence[int]] = (),
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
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
            MLPShapeModule,
            out_features=num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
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


class MultitaskNAM(AdditiveModel):
    r"""Implement the multitask Neural Additive Model.

    Each feature has ``num_subnets`` independent subnetworks shared by
    the tasks. The shape function of a feature for a task is a weighted
    sum of the outputs of its subnetworks, with weights specific to the
    task. Each task has its own bias. The outputs of the model are the
    tasks.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of
            outputs, one per learned task, such as ``Regression(3)``.
        num_subnets: The number of subnetworks of each feature. It can
            be lower or larger than the number of tasks. ``None`` means
            ``num_outputs``, so each task can learn its own shapes.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a feature, for all the
            tasks, during training.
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
        - Output: an ``AdditiveOutput`` with ``num_outputs`` outputs.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import MultitaskNAM
        >>> from xainam.tasks import Regression
        >>> model = MultitaskNAM(schema=Schema.numeric(4), task=Regression(3), hidden_sizes=(8,))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 4, 3])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        num_subnets: int | None = None,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        num_subnets = num_outputs if num_subnets is None else num_subnets
        validate_positive_int(num_subnets, name="num_subnets")
        module = MultitaskShapeModule(
            num_features,
            num_outputs,
            num_subnets=num_subnets,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        block = FeatureTerms(main_effect_terms(num_features), module)
        super().__init__(
            schema,
            [block],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        self.num_subnets = num_subnets

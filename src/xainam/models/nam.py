r"""Contain the Neural Additive Models (NAM and multitask NAM).

Reference: Neural Additive Models: Interpretable Machine Learning with
Neural Nets. Agarwal R., Melnick L., Frosst N., Zhang X., Lengerich B.,
Caruana R., Hinton G. NeurIPS 2021. (
https://arxiv.org/pdf/2004.13912)
"""

from __future__ import annotations

__all__ = ["NAM", "MultitaskNAM"]

import math
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn

from xainam.models.additive import AdditiveModel
from xainam.models.base import BaseAdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import MLPShapeModule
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
        num_features: The number of input features.
        num_outputs: The number of outputs.
        pairs: The pairs of features that have an interaction term,
            after the main effects: ``'all'`` or a list of pairs of
            feature indices. Empty by default: no interaction.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole subnetwork
            during training.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if ``pairs`` is invalid or a pair appears twice,
            if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=8, hidden_sizes=(16, 8), activation="exu")
        >>> output = model(torch.zeros(5, 8))
        >>> output.prediction.shape
        torch.Size([5, 1])
        >>> output.contributions.shape
        torch.Size([5, 8, 1])
        >>> model = NAM(num_features=3, pairs=[(0, 2)], hidden_sizes=(4,))
        >>> model.terms
        ((0,), (1,), (2,), (0, 2))

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        pairs: str | Sequence[Sequence[int]] | None = (),
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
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
        super().__init__(num_features, blocks, num_outputs, feature_dropout=feature_dropout)

    @property
    def pairs(self) -> tuple[tuple[int, ...], ...]:
        r"""The terms of two features."""
        return tuple(term for term in self.terms if len(term) == 2)

    @property
    def shape_module(self) -> MLPShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(MLPShapeModule)


class MultitaskNAM(BaseAdditiveModel):
    r"""Implement the multitask Neural Additive Model.

    Each feature has ``num_subnets`` independent subnetworks shared by
    the tasks. The shape function of a feature for a task is a weighted
    sum of the outputs of its subnetworks, with weights specific to the
    task. Each task has its own bias. The outputs of the model are the
    tasks.

    Args:
        num_features: The number of input features.
        num_tasks: The number of tasks.
        num_subnets: The number of subnetworks of each feature. It can
            be lower or larger than the number of tasks. ``None`` means
            ``num_tasks``, so each task can learn its own shapes.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a feature, for all the
            tasks, during training.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput`` with ``num_tasks`` outputs.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import MultitaskNAM
        >>> model = MultitaskNAM(num_features=4, num_tasks=3, hidden_sizes=(8,))
        >>> model(torch.zeros(5, 4)).contributions.shape
        torch.Size([5, 4, 3])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_tasks: int,
        *,
        num_subnets: int | None = None,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        validate_positive_int(num_tasks, name="num_tasks")
        num_subnets = num_tasks if num_subnets is None else num_subnets
        validate_positive_int(num_subnets, name="num_subnets")
        super().__init__(
            num_features,
            [(i,) for i in range(num_features)],
            num_tasks,
            feature_dropout=feature_dropout,
        )
        self.num_subnets = num_subnets
        # The subnetworks of a feature are consecutive groups of the shape module.
        self.shape_module: MLPShapeModule = MLPShapeModule(
            num_features * num_subnets,
            1,
            1,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        self.task_weight: nn.Parameter = nn.Parameter(
            torch.empty(num_features, num_subnets, num_tasks)
        )
        bound = 1.0 / math.sqrt(num_subnets)
        nn.init.uniform_(self.task_weight, -bound, bound)

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        inputs = input.repeat_interleave(self.num_subnets, dim=1).unsqueeze(-1)
        outputs = self.shape_module(inputs).reshape(-1, self.num_features, self.num_subnets)
        return torch.einsum("bfs,fst->bft", outputs, self.task_weight)

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        features = torch.arange(self.num_terms)
        subnets = features.repeat_interleave(self.num_subnets)
        return [
            *self._rows(self.shape_module.parameters(), subnets),
            *self._rows([self.task_weight], features),
        ]

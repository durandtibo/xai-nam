r"""Contain the penalties that regularize a model."""

from __future__ import annotations

__all__ = [
    "BasePenalty",
    "GroupLassoPenalty",
    "MarginalClarityPenalty",
    "OutputPenalty",
    "WeightDecayPenalty",
]

from xainam.penalties.base import BasePenalty
from xainam.penalties.group_lasso import GroupLassoPenalty
from xainam.penalties.marginal_clarity import MarginalClarityPenalty
from xainam.penalties.output import OutputPenalty
from xainam.penalties.weight_decay import WeightDecayPenalty

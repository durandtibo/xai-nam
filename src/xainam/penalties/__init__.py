r"""Contain the penalties that regularize a model."""

from __future__ import annotations

__all__ = [
    "BasePenalty",
    "ConcurvityPenalty",
    "GateEntropyPenalty",
    "GateSelectionPenalty",
    "GaussianPriorPenalty",
    "GroupLassoPenalty",
    "KLDivergencePenalty",
    "MarginalClarityPenalty",
    "MonotonicityPenalty",
    "OutputPenalty",
    "SmoothnessPenalty",
    "WeightDecayPenalty",
]

from xainam.penalties.base import BasePenalty
from xainam.penalties.concurvity import ConcurvityPenalty
from xainam.penalties.gates import GateEntropyPenalty, GateSelectionPenalty
from xainam.penalties.gaussian_prior import GaussianPriorPenalty
from xainam.penalties.group_lasso import GroupLassoPenalty
from xainam.penalties.kl_divergence import KLDivergencePenalty
from xainam.penalties.marginal_clarity import MarginalClarityPenalty
from xainam.penalties.monotonicity import MonotonicityPenalty
from xainam.penalties.output import OutputPenalty
from xainam.penalties.smoothness import SmoothnessPenalty
from xainam.penalties.weight_decay import WeightDecayPenalty

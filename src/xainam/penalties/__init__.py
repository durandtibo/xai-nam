r"""Contain the penalties that regularize a model."""

from __future__ import annotations

__all__ = ["BasePenalty", "OutputPenalty", "WeightDecayPenalty"]

from xainam.penalties.base import BasePenalty
from xainam.penalties.output import OutputPenalty
from xainam.penalties.weight_decay import WeightDecayPenalty

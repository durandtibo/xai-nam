r"""Contain the training of the additive models.

``AdditiveLightningModule`` needs the optional dependency ``lightning``.
"""

from __future__ import annotations

__all__ = ["AdditiveLightningModule", "Ensemble", "prune_terms", "train_gaminet"]

from xainam.training.ensemble import Ensemble
from xainam.training.gaminet import train_gaminet
from xainam.training.lightning import AdditiveLightningModule
from xainam.training.pruning import prune_terms

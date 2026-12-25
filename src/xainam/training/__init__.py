r"""Contain the training of the additive models.

``AdditiveLightningModule`` needs the optional dependency ``lightning``.
It is imported from ``xainam.training.lightning``, so this package does
not import ``lightning``.
"""

from __future__ import annotations

__all__ = ["Ensemble", "prune_terms", "train_gaminet"]

from xainam.training.ensemble import Ensemble
from xainam.training.gaminet import train_gaminet
from xainam.training.pruning import prune_terms

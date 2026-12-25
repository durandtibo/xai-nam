r"""Contain the training of the additive models.

``AdditiveLightningModule`` needs the optional dependency ``lightning``.
"""

from __future__ import annotations

__all__ = ["AdditiveLightningModule", "Ensemble"]

from xainam.training.ensemble import Ensemble
from xainam.training.lightning import AdditiveLightningModule

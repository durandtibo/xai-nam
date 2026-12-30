r"""Contain the training of the additive models.

``fit`` is the training loop of the library, and ``fit_ridge`` the
closed-form solution of the models that are linear in their weights.
``train_gaminet`` takes any loop, and ``prune_terms`` switches off the terms that do not help.
"""

from __future__ import annotations

__all__ = ["fit", "fit_ridge", "prune_terms", "train_gaminet"]

from xainam.training.gaminet import train_gaminet
from xainam.training.loop import fit
from xainam.training.pruning import prune_terms
from xainam.training.ridge import fit_ridge

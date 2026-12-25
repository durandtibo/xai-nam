r"""Contain the screening and the selection of the pairwise
interactions."""

from __future__ import annotations

__all__ = ["interaction_strength", "satisfies_heredity", "select_pairs"]

from xainam.interactions.screening import interaction_strength
from xainam.interactions.selection import satisfies_heredity, select_pairs

r"""Contain the tools that read a fitted additive model."""

from __future__ import annotations

__all__ = [
    "LaplaceApproximation",
    "LocalExplanation",
    "PatternGAM",
    "PurifiedModel",
    "ShapeCurve",
    "ShapeSurface",
    "compute_contributions_in_batches",
    "feature_importance",
    "group_importance",
    "local_contributions",
    "pattern_gam",
    "purify",
    "shape_curves",
    "shape_surfaces",
]

from xainam.explain.importance import feature_importance, group_importance
from xainam.explain.laplace import LaplaceApproximation
from xainam.explain.local import LocalExplanation, local_contributions
from xainam.explain.pattern import PatternGAM, pattern_gam
from xainam.explain.purification import PurifiedModel, purify
from xainam.explain.shape import ShapeCurve, ShapeSurface, shape_curves, shape_surfaces
from xainam.utils.contributions import compute_contributions_in_batches

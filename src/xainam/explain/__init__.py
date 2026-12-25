r"""Contain the tools that read a fitted additive model."""

from __future__ import annotations

__all__ = ["ShapeCurve", "feature_importance", "shape_curves"]

from xainam.explain.importance import feature_importance
from xainam.explain.shape import ShapeCurve, shape_curves

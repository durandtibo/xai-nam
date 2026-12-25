r"""Contain shape modules, which compute the contributions of the terms
of an additive model."""

from __future__ import annotations

__all__ = [
    "BaseShapeModule",
    "BasisShapeModule",
    "MLPShapeModule",
    "SplineShapeModule",
]

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.basis import BasisShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.shapes.spline import SplineShapeModule

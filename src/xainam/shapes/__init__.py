r"""Contain shape modules, which compute the contributions of the terms
of an additive model."""

from __future__ import annotations

__all__ = [
    "BaseShapeModule",
    "BasisShapeModule",
    "BinnedShapeModule",
    "FourierShapeModule",
    "MLPShapeModule",
    "SplineShapeModule",
]

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.basis import BasisShapeModule
from xainam.shapes.binned import BinnedShapeModule
from xainam.shapes.fourier import FourierShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.shapes.spline import SplineShapeModule

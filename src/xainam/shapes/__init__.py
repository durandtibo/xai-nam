r"""Contain shape modules, which compute the contributions of the terms
of an additive model."""

from __future__ import annotations

__all__ = ["BaseShapeModule", "MLPShapeModule"]

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.mlp import MLPShapeModule

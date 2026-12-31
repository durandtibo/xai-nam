r"""Contain shape modules, which compute the contributions of the terms
of an additive model."""

from __future__ import annotations

__all__ = [
    "BaseShapeModule",
    "BasisShapeModule",
    "BinnedShapeModule",
    "FourierShapeModule",
    "MLPShapeModule",
    "MultitaskShapeModule",
    "SplineShapeModule",
    "TensorProductShapeModule",
    "register_shape_module",
    "shape_module_from_config",
    "shape_module_to_config",
]

from xainam.shapes.base import BaseShapeModule
from xainam.shapes.basis import BasisShapeModule
from xainam.shapes.binned import BinnedShapeModule
from xainam.shapes.fourier import FourierShapeModule
from xainam.shapes.mlp import MLPShapeModule
from xainam.shapes.multitask import MultitaskShapeModule
from xainam.shapes.registry import (
    register_shape_module,
    shape_module_from_config,
    shape_module_to_config,
)
from xainam.shapes.spline import SplineShapeModule
from xainam.shapes.tensor_product import TensorProductShapeModule

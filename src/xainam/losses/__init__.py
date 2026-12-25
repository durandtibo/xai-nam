r"""Contain the losses that fit the target."""

from __future__ import annotations

__all__ = ["BCEWithLogitsLoss", "BaseLoss", "MSELoss"]

from xainam.losses.base import BaseLoss
from xainam.losses.classification import BCEWithLogitsLoss
from xainam.losses.regression import MSELoss

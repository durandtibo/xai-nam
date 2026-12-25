r"""Contain the additive models."""

from __future__ import annotations

__all__ = ["NAM", "NBM", "AdditiveOutput", "BaseAdditiveModel", "MultitaskNAM"]

from xainam.models.base import AdditiveOutput, BaseAdditiveModel
from xainam.models.nam import NAM, MultitaskNAM
from xainam.models.nbm import NBM

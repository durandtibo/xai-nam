r"""Contain the additive models."""

from __future__ import annotations

__all__ = [
    "NA2M",
    "NAM",
    "NB2M",
    "NBM",
    "AdditiveOutput",
    "BaseAdditiveModel",
    "GrandSlamin",
    "MultitaskNAM",
]

from xainam.models.base import AdditiveOutput, BaseAdditiveModel
from xainam.models.grand_slamin import GrandSlamin
from xainam.models.na2m import NA2M
from xainam.models.nam import NAM, MultitaskNAM
from xainam.models.nbm import NB2M, NBM

r"""Contain the losses that fit the target."""

from __future__ import annotations

__all__ = [
    "BCEWithLogitsLoss",
    "BaseDistributionalLoss",
    "BaseLoss",
    "EvidentialClassificationLoss",
    "EvidentialRegressionLoss",
    "InverseGammaNLLLoss",
    "MSELoss",
    "NormalNLLLoss",
]

from xainam.losses.base import BaseLoss
from xainam.losses.classification import BCEWithLogitsLoss
from xainam.losses.distributional import (
    BaseDistributionalLoss,
    InverseGammaNLLLoss,
    NormalNLLLoss,
)
from xainam.losses.evidential import EvidentialClassificationLoss, EvidentialRegressionLoss
from xainam.losses.regression import MSELoss

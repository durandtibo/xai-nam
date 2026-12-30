r"""Contain the losses that fit the target."""

from __future__ import annotations

__all__ = [
    "BCEWithLogitsLoss",
    "BaseDistributionalLoss",
    "BaseLoss",
    "CoxLoss",
    "CoxTimeLoss",
    "CrossEntropyLoss",
    "EvidentialClassificationLoss",
    "EvidentialRegressionLoss",
    "IPCWBrierLoss",
    "InverseGammaNLLLoss",
    "MSELoss",
    "NormalNLLLoss",
]

from xainam.losses.base import BaseLoss
from xainam.losses.classification import BCEWithLogitsLoss, CrossEntropyLoss
from xainam.losses.distributional import (
    BaseDistributionalLoss,
    InverseGammaNLLLoss,
    NormalNLLLoss,
)
from xainam.losses.evidential import EvidentialClassificationLoss, EvidentialRegressionLoss
from xainam.losses.regression import MSELoss
from xainam.losses.survival import CoxLoss, CoxTimeLoss, IPCWBrierLoss

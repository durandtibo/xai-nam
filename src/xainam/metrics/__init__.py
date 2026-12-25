r"""Contain the metrics that evaluate a model."""

from __future__ import annotations

__all__ = ["auroc", "rmse"]

from xainam.metrics.classification import auroc
from xainam.metrics.regression import rmse

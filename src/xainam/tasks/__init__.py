r"""Contain the tasks: what the target of a model is, and how its
outputs are trained and read."""

from __future__ import annotations

__all__ = [
    "Binary",
    "Cox",
    "CoxTime",
    "DiscreteTime",
    "EvidentialClassification",
    "EvidentialRegression",
    "Gaussian",
    "InverseGamma",
    "Multiclass",
    "Regression",
    "Task",
]

from xainam.tasks.base import Task
from xainam.tasks.classification import Binary, Multiclass
from xainam.tasks.distributional import Gaussian, InverseGamma
from xainam.tasks.evidential import EvidentialClassification, EvidentialRegression
from xainam.tasks.regression import Regression
from xainam.tasks.survival import Cox, CoxTime, DiscreteTime

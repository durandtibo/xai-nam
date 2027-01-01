r"""Contain the preprocessing of the features, the conversion of a
DataFrame to tensors and the helpers of survival data.

The synthetic datasets are in ``xainam.data.synthetic``."""

from __future__ import annotations

__all__ = [
    "Categorical",
    "MinMaxScaler",
    "MissingIndicatorImputer",
    "Numeric",
    "Schema",
    "TableData",
    "TabularData",
    "kaplan_meier",
    "sample_risk_sets",
    "split_data",
    "to_tensors",
]

from xainam.data.core import TabularData, split_data
from xainam.data.missing import MissingIndicatorImputer
from xainam.data.preprocessing import MinMaxScaler
from xainam.data.schema import Categorical, Numeric, Schema
from xainam.data.survival import kaplan_meier, sample_risk_sets
from xainam.data.table import TableData
from xainam.data.tensors import to_tensors

r"""Contain the real-world datasets and the interface to download and
load them.

The information that ``xainam`` gives about a dataset (its license,
source, terms of use and description) is provided for convenience only.
It may be inaccurate, incomplete or out of date, and it is not legal
advice. The original source is the reference: before you use a dataset,
read its current license, terms and documentation, and make sure that
they allow your use case.
"""

from __future__ import annotations

__all__ = [
    "BaseDataset",
    "CaliforniaHousingDataset",
    "CompasDataset",
    "CreditCardFraudDataset",
    "FicoHelocDataset",
    "RawData",
    "RemoteFile",
    "TabularData",
    "fetch_california_housing",
    "fetch_compas",
    "fetch_credit_card_fraud",
    "fetch_dataset",
    "fetch_fico_heloc",
    "get_data_dir",
    "list_datasets",
    "to_tensors",
]

from xainam.datasets.base import (
    BaseDataset,
    RawData,
    RemoteFile,
    TabularData,
    get_data_dir,
)
from xainam.datasets.california import (
    CaliforniaHousingDataset,
    fetch_california_housing,
)
from xainam.datasets.compas import CompasDataset, fetch_compas
from xainam.datasets.credit import CreditCardFraudDataset, fetch_credit_card_fraud
from xainam.datasets.fico import FicoHelocDataset, fetch_fico_heloc
from xainam.datasets.registry import fetch_dataset, list_datasets
from xainam.datasets.tensors import to_tensors

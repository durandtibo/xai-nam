r"""Contain the FICO HELOC credit score dataset.

It has the Home Equity Line of Credit (HELOC) applications of the FICO
Explainable Machine Learning Challenge
(https://community.fico.com/s/explainable-machine-learning-challenge).
It is used to evaluate NAMs, for example by Chen and Zhang
(https://arxiv.org/pdf/2301.07060). The file is downloaded from a
public copy of the challenge data
(https://github.com/5teffen/FICO-xML-Challenge), not from FICO.
"""

from __future__ import annotations

__all__ = ["FicoHelocDataset", "fetch_fico_heloc"]

import csv
from typing import TYPE_CHECKING

import torch

from xainam.datasets.base import BaseDataset, RemoteFile, TabularData

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

FILENAME = "heloc_dataset_v1.csv"
URL = (
    "https://raw.githubusercontent.com/5teffen/FICO-xML-Challenge/"
    "056ca9505910db184c10d20457551ab48925e317/"
    "xML%20Challenge%20Dataset%20and%20Data%20Dictionary/heloc_dataset_v1.csv"
)
SHA256 = "e5a914f742ad7f8472c5417902ec06b321ebc5de1d68ec13f136d62c87a7fbf3"
TARGET_NAME = "RiskPerformance"
CLASS_NAMES = ("Good", "Bad")
# -7: condition not met, -8: no usable trade or inquiry, -9: no bureau record.
SPECIAL_VALUES = (-9, -8, -7)


class FicoHelocDataset(BaseDataset):
    r"""The FICO HELOC credit score dataset.

    It has 10459 applications and 23 integer features from a credit
    bureau report. The target is 1 if the applicant was at least 90 days
    past due once in the 24 months after the account was opened
    (``Bad``), and 0 otherwise (``Good``). The examples and features are
    in the order of the file.

    The features use special values: -7 (condition not met, for
    example no delinquency), -8 (no usable trade or inquiry) and -9 (no
    bureau record or no investigation). 588 examples have -9 for all
    the features; they are kept.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        special_as_nan: If ``True``, the special values are replaced by
            NaN, the encoding of a missing value in ``xainam``. The
            three reasons are then not distinguished.

    Example:
        ```pycon
        >>> from xainam.datasets import FicoHelocDataset
        >>> dataset = FicoHelocDataset()
        >>> data = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "fico_heloc"
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def __init__(
        self,
        *,
        data_dir: Path | str | None = None,
        special_as_nan: bool = False,
    ) -> None:
        super().__init__(data_dir=data_dir)
        self.special_as_nan = special_as_nan

    def _read(self, paths: Mapping[str, Path]) -> TabularData:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The dataset.
        """
        with paths[FILENAME].open(newline="", encoding="utf-8") as stream:
            header, *rows = csv.reader(stream)
        target = header.index(TARGET_NAME)
        features = torch.tensor(
            [[float(value) for i, value in enumerate(row) if i != target] for row in rows]
        )
        if self.special_as_nan:
            features[torch.isin(features, torch.tensor(SPECIAL_VALUES))] = torch.nan
        targets = torch.tensor([[float(CLASS_NAMES.index(row[target]))] for row in rows])
        return TabularData(
            features=features,
            targets=targets,
            feature_names=tuple(name for name in header if name != TARGET_NAME),
            target_names=(TARGET_NAME,),
            class_names=CLASS_NAMES,
        )


def fetch_fico_heloc(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
    special_as_nan: bool = False,
) -> TabularData:
    r"""Load the FICO HELOC credit score dataset, after downloading it if
    it is not available.

    See ``FicoHelocDataset`` for the description of the data.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.
        special_as_nan: If ``True``, the special values -7, -8 and -9
            are replaced by NaN.

    Returns:
        The dataset.

    Raises:
        OSError: if the file cannot be downloaded.
        RuntimeError: if the downloaded file does not have the expected
            content, or if ``download`` is ``False`` and the dataset is
            not available.

    Example:
        ```pycon
        >>> from xainam.datasets import fetch_fico_heloc
        >>> data = fetch_fico_heloc()  # doctest: +SKIP
        >>> data.features.shape  # doctest: +SKIP
        torch.Size([10459, 23])

        ```
    """
    dataset = FicoHelocDataset(data_dir=data_dir, special_as_nan=special_as_nan)
    return dataset.fetch(download=download)

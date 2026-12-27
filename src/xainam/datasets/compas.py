r"""Contain the COMPAS recidivism dataset.

It has the defendants of Broward County (Florida) that ProPublica
studied in "Machine Bias" (
https://github.com/propublica/compas-analysis).
 It is used to evaluate NAMs, for example by Agarwal et al. (
https://arxiv.org/pdf/2004.13912).
It is downloaded from the
repository of ProPublica.

The data describes real people, with their names, dates of birth, sex
and race, and it is known to be biased. Do not use a model trained on it
to make decisions about people.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CompasDataset", "fetch_compas"]

import importlib
from typing import TYPE_CHECKING

from xainam.datasets.base import BaseDataset, RawData, RemoteFile

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import polars as pl

FILENAME = "compas-scores-two-years.csv"
URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv"
)
SHA256 = "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d"
TARGET_NAME = "two_year_recid"
# The categorical columns and their categories, the ordered ones from the lowest.
CATEGORIES = {
    "sex": ("Female", "Male"),
    "race": ("African-American", "Asian", "Caucasian", "Hispanic", "Native American", "Other"),
    "age_cat": ("Less than 25", "25 - 45", "Greater than 45"),
    "c_charge_degree": ("M", "F"),
    "score_text": ("Low", "Medium", "High"),
    "v_score_text": ("Low", "Medium", "High"),
}


class CompasDataset(BaseDataset):
    r"""The COMPAS recidivism dataset of ProPublica.

    It has 7214 defendants and the columns of the file
    ``compas-scores-two-years.csv``. The target ``two_year_recid`` is 1
    if the defendant committed a new offense within two years, and 0
    otherwise. ``sex``, ``race``, ``age_cat``, ``c_charge_degree``,
    ``score_text`` and ``v_score_text`` are enums, the other columns
    have the values of the file. The file has two columns named
    ``decile_score`` and two named ``priors_count``: the second ones
    are suffixed with ``_duplicated_0``.

    No row is filtered and no feature is selected. Some columns, such
    as ``is_recid``, give the target away: choose the features.

    The data has sensitive attributes and the names and dates of birth
    of real people, and it is known to be biased. Do not use a model
    trained on it to make decisions about people.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xainam.datasets import CompasDataset
        >>> dataset = CompasDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "compas"
    license = "No license declared by ProPublica (https://github.com/propublica/compas-analysis)."
    target_names = (TARGET_NAME,)
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, where the categorical columns are enums.
        """
        pl = importlib.import_module("polars")
        # The whole file is read to find the types: some columns are empty for many rows.
        frame = pl.read_csv(paths[FILENAME], infer_schema_length=None)
        return frame.with_columns(
            pl.col(name).cast(pl.Enum(categories)) for name, categories in CATEGORIES.items()
        )


def fetch_compas(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
) -> RawData:
    r"""Load the COMPAS recidivism dataset, after downloading it if it is
    not available.

    See ``CompasDataset`` for the description of the data, in particular
    its sensitive attributes and biases.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.

    Returns:
        The dataset.

    Raises:
        MissingPackageError: if ``polars`` is not installed.
        OSError: if the file cannot be downloaded.
        RuntimeError: if the downloaded file does not have the expected
            content, or if ``download`` is ``False`` and the dataset is
            not available.

    Example:
        ```pycon
        >>> from xainam.datasets import fetch_compas
        >>> raw = fetch_compas()  # doctest: +SKIP
        >>> raw.frame.shape  # doctest: +SKIP
        (7214, 53)

        ```
    """
    return CompasDataset(data_dir=data_dir).fetch(download=download)

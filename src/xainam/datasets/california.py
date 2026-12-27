r"""Contain the California Housing dataset.

It has the block groups of the 1990 California census of Pace and Barry,
Sparse Spatial Autoregressions (1997). It is used to evaluate NAMs, for
example by Agarwal et al. (
https://arxiv.org/pdf/2004.13912).
It is downloaded with
``sklearn.datasets.fetch_california_housing``.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CaliforniaHousingDataset", "fetch_california_housing"]

import importlib
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from xainam.datasets.base import BaseDataset, RawData
from xainam.utils.imports import check_sklearn

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import polars as pl


class CaliforniaHousingDataset(BaseDataset):
    r"""The California Housing dataset.

    It has 20640 block groups and 8 numerical features. The target
    ``MedHouseVal`` is the median house value, in units of 100,000
    dollars. The columns are the ones of scikit-learn, which derives
    some features from the census values (for example the average
    number of rooms per household), and the rows are in its order.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xainam.datasets import CaliforniaHousingDataset
        >>> dataset = CaliforniaHousingDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "california_housing"
    license = (
        "No license declared by StatLib, the original host. The licenses of mirrors are not "
        "from the authors."
    )
    target_names = ("MedHouseVal",)

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Download the data with scikit-learn.

        The cache of scikit-learn is in a temporary directory, which is
        deleted.

        Args:
            paths: Not used, the dataset has no file.

        Returns:
            The features and the target, as ``Float64`` columns.

        Raises:
            MissingPackageError: if ``scikit-learn`` is not installed.
            OSError: if the dataset cannot be downloaded.
        """
        del paths  # The dataset has no file.
        check_sklearn()
        datasets = importlib.import_module("sklearn.datasets")
        pl = importlib.import_module("polars")
        with TemporaryDirectory(dir=self.path) as data_home:
            bunch = datasets.fetch_california_housing(data_home=data_home)
        columns = {name: bunch.data[:, i] for i, name in enumerate(bunch.feature_names)}
        columns[self.target_names[0]] = bunch.target
        return pl.DataFrame(columns)


def fetch_california_housing(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
) -> RawData:
    r"""Load the California Housing dataset, after downloading it if it
    is not available.

    See ``CaliforniaHousingDataset`` for the description of the data.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.

    Returns:
        The dataset.

    Raises:
        MissingPackageError: if a package of the ``datasets`` extra
            that is needed is not installed.
        OSError: if the data cannot be downloaded.
        RuntimeError: if ``download`` is ``False`` and the dataset is
            not available.

    Example:
        ```pycon
        >>> from xainam.datasets import fetch_california_housing
        >>> raw = fetch_california_housing()  # doctest: +SKIP
        >>> raw.frame.shape  # doctest: +SKIP
        (20640, 9)

        ```
    """
    return CaliforniaHousingDataset(data_dir=data_dir).fetch(download=download)

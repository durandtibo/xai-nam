r"""Contain the download of the datasets of OpenML
(https://www.openml.org) with scikit-learn."""

from __future__ import annotations

__all__ = ["load_openml_frame"]

import importlib
import math
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from coola.utils.imports import check_polars

from xainam.utils.imports import check_sklearn

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import polars as pl


def load_openml_frame(data_id: int, *, data_dir: Path) -> pl.DataFrame:
    r"""Download a dataset of OpenML as a ``polars`` DataFrame.

    The download goes through the cache of scikit-learn in a temporary
    directory, which is deleted: the caller saves the frame.

    The data is read with the ``liac-arff`` parser of scikit-learn,
    which does not need ``pandas``. It does not support the datasets
    with free-text columns.

    Args:
        data_id: The identifier of the dataset. A name is not enough,
            several datasets can have the same one.
        data_dir: The existing directory where the temporary directory
            is created.

    Returns:
        The features then the targets. The numeric columns are
            ``Float64``, the categorical columns are strings and the
            missing values are null.

    Raises:
        MissingPackageError: if ``scikit-learn`` or ``polars`` is not
            installed.
        OSError: if the dataset cannot be downloaded.

    Example:
        ```pycon
        >>> from pathlib import Path
        >>> from xainam.datasets.openml import load_openml_frame
        >>> frame = load_openml_frame(46932, data_dir=Path("/tmp"))  # doctest: +SKIP

        ```
    """
    check_sklearn()
    check_polars()
    datasets = importlib.import_module("sklearn.datasets")
    pl = importlib.import_module("polars")
    with TemporaryDirectory(dir=data_dir) as data_home:
        bunch = datasets.fetch_openml(
            data_id=data_id, as_frame=False, parser="liac-arff", data_home=data_home
        )
    columns = [
        _to_series(name, bunch.data[:, i], categories=bunch.categories.get(name))
        for i, name in enumerate(bunch.feature_names)
    ]
    if bunch.target_names:
        # One target gives a 1D array, several targets give a 2D array.
        targets = bunch.target.reshape(len(bunch.data), -1)
        columns.extend(
            _to_series(name, targets[:, i], categories=bunch.categories.get(name))
            for i, name in enumerate(bunch.target_names)
        )
    return pl.DataFrame(columns)


def _to_series(name: str, values: np.ndarray, *, categories: list[str] | None) -> pl.Series:
    r"""Convert a column of an OpenML dataset to a ``polars`` Series.

    Args:
        name: The name of the column.
        values: The values of the column: numbers, where ``NaN`` is a
            missing value, or strings, where ``None`` is a missing value.
        categories: The labels of a categorical column, whose values are
            then the indices of the labels. ``None`` for the other
            columns.

    Returns:
        The column, with the labels of the categorical values and null
            for the missing values.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from xainam.datasets.openml import _to_series
        >>> _to_series("x", np.array([1.0, np.nan]), categories=["a", "b"]).to_list()
        ['b', None]

        ```
    """
    pl = importlib.import_module("polars")
    if categories is not None:
        labels = [None if math.isnan(v) else categories[int(v)] for v in values.tolist()]
        return pl.Series(name, labels, dtype=pl.String)
    if values.dtype == object:
        return pl.Series(name, values.tolist(), dtype=pl.String)
    return pl.Series(name, values, nan_to_null=True)

r"""Contain the download of the datasets of OpenML
(https://www.openml.org) with scikit-learn."""

from __future__ import annotations

__all__ = ["load_openml_frame"]

import importlib
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from coola.utils.imports import check_pandas

from xainam.utils.imports import check_polars, check_pyarrow, check_sklearn

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl


def load_openml_frame(data_id: int, *, data_dir: Path) -> pl.DataFrame:
    r"""Download a dataset of OpenML as a ``polars`` DataFrame.

    The download goes through the cache of scikit-learn in a temporary
    directory, which is deleted: the caller saves the frame.

    Args:
        data_id: The identifier of the dataset. A name is not enough,
            several datasets can have the same one.
        data_dir: The existing directory where the temporary directory
            is created.

    Returns:
        The features and targets, with the types of OpenML.

    Raises:
        MissingPackageError: if ``scikit-learn``, ``polars``,
            ``pandas`` or ``pyarrow`` is not installed.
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
    check_pandas()
    check_pyarrow()
    datasets = importlib.import_module("sklearn.datasets")
    pl = importlib.import_module("polars")
    with TemporaryDirectory(dir=data_dir) as data_home:
        bunch = datasets.fetch_openml(
            data_id=data_id, as_frame=True, parser="auto", data_home=data_home
        )
    return pl.from_pandas(bunch.frame)

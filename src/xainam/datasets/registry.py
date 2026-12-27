r"""Contain the loading of the datasets by name."""

from __future__ import annotations

__all__ = ["fetch_dataset", "list_datasets"]

from typing import TYPE_CHECKING, Any

from coola.validation import validate_in

from xainam.datasets.california import fetch_california_housing
from xainam.datasets.compas import fetch_compas
from xainam.datasets.credit import fetch_credit_card_fraud
from xainam.datasets.fico import fetch_fico_heloc

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from xainam.datasets.base import RawData

# The name of each dataset and its ``fetch_*`` function.
_FETCHERS: dict[str, Callable[..., RawData]] = {
    "california_housing": fetch_california_housing,
    "compas": fetch_compas,
    "credit_card_fraud": fetch_credit_card_fraud,
    "fico_heloc": fetch_fico_heloc,
}


def list_datasets() -> tuple[str, ...]:
    r"""Return the names of the datasets.

    Returns:
        The names that ``fetch_dataset`` accepts, sorted.

    Example:
        ```pycon
        >>> from xainam.datasets import list_datasets
        >>> "fico_heloc" in list_datasets()
        True

        ```
    """
    return tuple(sorted(_FETCHERS))


def fetch_dataset(
    name: str,
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
    **kwargs: Any,
) -> RawData:
    r"""Load a dataset by name, after downloading it if it is not
    available.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        name: The name of the dataset, see ``list_datasets``.
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.
        kwargs: The options of the dataset, for example ``source`` for
            ``fico_heloc``. See its ``fetch_*`` function.

    Returns:
        The dataset.

    Raises:
        ValueError: if the name or the value of an option is unknown.
        TypeError: if the dataset does not have an option of
            ``kwargs``.
        MissingPackageError: if a package of the ``datasets`` extra
            that is needed is not installed.
        OSError: if the data cannot be downloaded.
        RuntimeError: if a downloaded file does not have the expected
            content, or if ``download`` is ``False`` and the dataset is
            not available.

    Example:
        ```pycon
        >>> from xainam.datasets import fetch_dataset
        >>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP

        ```
    """
    validate_in(name, tuple(_FETCHERS), name="name")
    return _FETCHERS[name](data_dir=data_dir, download=download, **kwargs)

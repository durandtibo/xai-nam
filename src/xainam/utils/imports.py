r"""Contain the availability checks of the optional libraries.

``is_<package>_available`` indicates if a library can be imported and
``check_<package>`` raises a ``MissingPackageError`` if it cannot. The
checks of ``numpy``, ``pandas``, ``polars`` and ``pyarrow`` are in
``coola.utils.imports``. ``check_polars`` is defined here to name the extra
that installs ``polars``.
"""

from __future__ import annotations

__all__ = [
    "check_matplotlib",
    "check_polars",
    "check_sklearn",
    "is_matplotlib_available",
    "is_sklearn_available",
]

from coola.utils.imports import (
    availability_cache,
    is_polars_available,
    module_available,
    raise_package_missing_error,
)


@availability_cache
def is_matplotlib_available() -> bool:
    r"""Indicate if the ``matplotlib`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``matplotlib`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xainam.utils.imports import is_matplotlib_available
        >>> is_matplotlib_available() in (True, False)
        True

        ```
    """
    return module_available("matplotlib")


def check_matplotlib() -> None:
    r"""Check if the ``matplotlib`` package is installed.

    Raises:
        MissingPackageError: if the ``matplotlib`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_matplotlib, is_matplotlib_available
        >>> if is_matplotlib_available():
        ...     check_matplotlib()
        ...

        ```
    """
    if not is_matplotlib_available():
        raise_package_missing_error("matplotlib")


def check_polars() -> None:
    r"""Check if the ``polars`` package is installed.

    Raises:
        MissingPackageError: if the ``polars`` package is not installed.

    Example:
        ```pycon
        >>> from coola.utils.imports import is_polars_available
        >>> from xainam.utils.imports import check_polars
        >>> if is_polars_available():
        ...     check_polars()
        ...

        ```
    """
    if not is_polars_available():
        raise_package_missing_error("polars", install="xainam[datasets]")


@availability_cache
def is_sklearn_available() -> bool:
    r"""Indicate if the ``scikit-learn`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``sklearn`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xainam.utils.imports import is_sklearn_available
        >>> is_sklearn_available() in (True, False)
        True

        ```
    """
    return module_available("sklearn")


def check_sklearn() -> None:
    r"""Check if the ``scikit-learn`` package is installed.

    Raises:
        MissingPackageError: if the ``scikit-learn`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_sklearn, is_sklearn_available
        >>> if is_sklearn_available():
        ...     check_sklearn()
        ...

        ```
    """
    if not is_sklearn_available():
        raise_package_missing_error("sklearn", install="xainam[datasets]")

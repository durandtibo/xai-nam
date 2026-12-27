r"""Contain the availability checks of the optional libraries.

``is_<package>_available`` indicates if a library can be imported and
``check_<package>`` raises a ``MissingPackageError`` if it cannot. The
checks of ``numpy`` and ``pandas`` are in ``coola.utils.imports``.
"""

from __future__ import annotations

__all__ = [
    "check_matplotlib",
    "check_polars",
    "check_pyarrow",
    "check_sklearn",
    "is_matplotlib_available",
    "is_polars_available",
    "is_pyarrow_available",
    "is_sklearn_available",
]

from coola.utils.imports import (
    availability_cache,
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


@availability_cache
def is_polars_available() -> bool:
    r"""Indicate if the ``polars`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``polars`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xainam.utils.imports import is_polars_available
        >>> is_polars_available() in (True, False)
        True

        ```
    """
    return module_available("polars")


def check_polars() -> None:
    r"""Check if the ``polars`` package is installed.

    Raises:
        MissingPackageError: if the ``polars`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_polars, is_polars_available
        >>> if is_polars_available():
        ...     check_polars()
        ...

        ```
    """
    if not is_polars_available():
        raise_package_missing_error("polars", install="xainam[datasets]")


@availability_cache
def is_pyarrow_available() -> bool:
    r"""Indicate if the ``pyarrow`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``pyarrow`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xainam.utils.imports import is_pyarrow_available
        >>> is_pyarrow_available() in (True, False)
        True

        ```
    """
    return module_available("pyarrow")


def check_pyarrow() -> None:
    r"""Check if the ``pyarrow`` package is installed.

    Raises:
        MissingPackageError: if the ``pyarrow`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_pyarrow, is_pyarrow_available
        >>> if is_pyarrow_available():
        ...     check_pyarrow()
        ...

        ```
    """
    if not is_pyarrow_available():
        raise_package_missing_error("pyarrow", install="xainam[datasets]")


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

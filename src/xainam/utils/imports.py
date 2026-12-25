r"""Contain the availability checks of the optional libraries.

``is_<package>_available`` indicates if a library can be imported and
``check_<package>`` raises a ``MissingPackageError`` if it cannot. The
checks of ``numpy`` and ``pandas`` are in ``coola.utils.imports``.
"""

from __future__ import annotations

__all__ = [
    "check_lightning",
    "check_matplotlib",
    "check_sklearn",
    "is_lightning_available",
    "is_matplotlib_available",
    "is_sklearn_available",
]

from coola.utils.imports import (
    availability_cache,
    module_available,
    raise_package_missing_error,
)


@availability_cache
def is_lightning_available() -> bool:
    r"""Indicate if the ``lightning`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``lightning`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xainam.utils.imports import is_lightning_available
        >>> is_lightning_available() in (True, False)
        True

        ```
    """
    return module_available("lightning")


def check_lightning() -> None:
    r"""Check if the ``lightning`` package is installed.

    Raises:
        MissingPackageError: if the ``lightning`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_lightning, is_lightning_available
        >>> if is_lightning_available():
        ...     check_lightning()
        ...

        ```
    """
    if not is_lightning_available():
        raise_package_missing_error("lightning")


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
def is_sklearn_available() -> bool:
    r"""Indicate if the ``sklearn`` package (``scikit-learn``) is
    installed and can be imported.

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
    r"""Check if the ``sklearn`` package (``scikit-learn``) is installed.

    Raises:
        MissingPackageError: if the ``sklearn`` package is not installed.

    Example:
        ```pycon
        >>> from xainam.utils.imports import check_sklearn, is_sklearn_available
        >>> if is_sklearn_available():
        ...     check_sklearn()
        ...

        ```
    """
    if not is_sklearn_available():
        raise_package_missing_error("sklearn", install="scikit-learn")

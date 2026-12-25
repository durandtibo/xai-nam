from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from coola.utils.imports import MissingPackageError, clear_availability_caches

from xainam.utils import imports

if TYPE_CHECKING:
    from collections.abc import Generator

MODULE = "xainam.utils.imports"
PACKAGES = ["lightning", "matplotlib", "sklearn"]


@pytest.fixture(autouse=True)
def _clear_caches() -> Generator[None]:
    clear_availability_caches()
    yield
    clear_availability_caches()


############################################
#     Tests for is_<package>_available     #
############################################


@pytest.mark.parametrize("package", PACKAGES)
def test_is_package_available_true(package: str) -> None:
    with patch(f"{MODULE}.module_available", return_value=True) as mock:
        assert getattr(imports, f"is_{package}_available")()
    mock.assert_called_once_with(package)


@pytest.mark.parametrize("package", PACKAGES)
def test_is_package_available_false(package: str) -> None:
    with patch(f"{MODULE}.module_available", return_value=False):
        assert not getattr(imports, f"is_{package}_available")()


@pytest.mark.parametrize("package", PACKAGES)
def test_is_package_available_is_cached(package: str) -> None:
    function = getattr(imports, f"is_{package}_available")
    with patch(f"{MODULE}.module_available", return_value=True) as mock:
        function()
        function()
    assert mock.call_count == 1


#####################################
#     Tests for check_<package>     #
#####################################


@pytest.mark.parametrize("package", PACKAGES)
def test_check_package_installed(package: str) -> None:
    with patch(f"{MODULE}.module_available", return_value=True):
        assert getattr(imports, f"check_{package}")() is None


@pytest.mark.parametrize("package", PACKAGES)
def test_check_package_missing(package: str) -> None:
    with (
        patch(f"{MODULE}.module_available", return_value=False),
        pytest.raises(MissingPackageError, match=rf"'{package}' package is required"),
    ):
        getattr(imports, f"check_{package}")()


def test_check_sklearn_missing_names_the_distribution_to_install() -> None:
    with (
        patch(f"{MODULE}.module_available", return_value=False),
        pytest.raises(MissingPackageError, match=r"pip install scikit-learn"),
    ):
        imports.check_sklearn()

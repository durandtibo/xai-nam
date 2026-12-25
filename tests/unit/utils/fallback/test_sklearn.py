from __future__ import annotations

from types import ModuleType

import pytest
from coola.utils.imports import MissingPackageError

from xainam.utils.fallback.sklearn import sklearn

##################################
#     Tests for fake sklearn     #
##################################


def test_sklearn_is_module() -> None:
    assert isinstance(sklearn, ModuleType)


def test_sklearn_fetch_california_housing_raises() -> None:
    with pytest.raises(MissingPackageError, match=r"'sklearn' package is required"):
        sklearn.datasets.fetch_california_housing()

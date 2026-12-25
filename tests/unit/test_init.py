from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import xainam

#################################
#     Tests for __version__     #
#################################


def test_version_matches_installed_metadata() -> None:
    assert xainam.__version__ == version("xainam")


def test_version_without_installed_metadata() -> None:
    with patch("importlib.metadata.version", side_effect=PackageNotFoundError("xainam")):
        importlib.reload(xainam)
        fallback = xainam.__version__
    importlib.reload(xainam)
    assert fallback == "0.0.0+unknown"

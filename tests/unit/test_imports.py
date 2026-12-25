from __future__ import annotations

import importlib
import pkgutil

import pytest

import xainam

MODULE_NAMES = [
    "xainam",
    *sorted(m.name for m in pkgutil.walk_packages(xainam.__path__, "xainam.")),
]

#################################
#     Tests for all modules     #
#################################


@pytest.mark.parametrize("name", MODULE_NAMES)
def test_import_module(name: str) -> None:
    assert importlib.import_module(name).__name__ == name

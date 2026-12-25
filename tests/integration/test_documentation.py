r"""Test that the documentation covers the public API."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import pytest

import xainam

REFS = Path(__file__).parents[2] / "docs" / "docs" / "refs"
REFERENCED = sorted(
    name
    for path in REFS.glob("*.md")
    for name in re.findall(r"^::: (\S+)", path.read_text(), flags=re.MULTILINE)
)
MODULES = sorted(m.name for m in pkgutil.walk_packages(xainam.__path__, "xainam."))
PUBLIC_OBJECTS = sorted(
    f"{module}.{name}"
    for module in MODULES
    for name in getattr(importlib.import_module(module), "__all__", [])
    if inspect.isclass(getattr(importlib.import_module(module), name))
    or inspect.isfunction(getattr(importlib.import_module(module), name))
)

################################
#     Tests for the docs     #
################################


@pytest.mark.parametrize("module", [m for m in MODULES if not m.rsplit(".", 1)[-1].startswith("_")])
def test_module_is_in_the_reference(module: str) -> None:
    assert module in REFERENCED


@pytest.mark.parametrize("name", REFERENCED)
def test_reference_points_to_a_module(name: str) -> None:
    assert importlib.import_module(name).__name__ == name


@pytest.mark.parametrize("name", PUBLIC_OBJECTS)
def test_public_object_has_an_example(name: str) -> None:
    module, attribute = name.rsplit(".", 1)
    docstring = inspect.getdoc(getattr(importlib.import_module(module), attribute))
    assert docstring is not None
    assert "```pycon" in docstring

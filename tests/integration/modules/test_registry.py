from __future__ import annotations

import importlib
import inspect

import pytest
from torch import nn

from tests.registry import CASES, EXEMPT_MODULES

PUBLIC_MODULES = [
    name
    for package in ("xainam.nn", "xainam.shapes", "xainam.models", "xainam.training")
    for name in importlib.import_module(package).__all__
    if inspect.isclass(getattr(importlib.import_module(package), name))
    and issubclass(getattr(importlib.import_module(package), name), nn.Module)
]

##################################
#     Tests for the registry     #
##################################


@pytest.mark.parametrize("name", PUBLIC_MODULES)
def test_public_module_is_registered_or_exempt(name: str) -> None:
    registered = {type(case.build()).__qualname__ for case in CASES}
    assert name in registered | set(EXEMPT_MODULES)


def test_case_names_are_unique() -> None:
    names = [case.name for case in CASES]
    assert len(names) == len(set(names))

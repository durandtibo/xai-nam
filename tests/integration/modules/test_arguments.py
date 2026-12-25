from __future__ import annotations

import inspect
from typing import Any

import pytest

from tests.helpers import get_scalar_parameters
from tests.registry import CASES, ModuleCase

CLASSES = {type(case.build()).__qualname__: case for case in CASES}
SCALARS = [
    (case, name) for case in CLASSES.values() for name in get_scalar_parameters(type(case.build()))
]

###############################
#     Tests for arguments     #
###############################


@pytest.mark.parametrize("case", CLASSES.values(), ids=repr)
def test_only_structural_arguments_are_positional(case: ModuleCase) -> None:
    parameters = inspect.signature(type(case.build())).parameters.values()
    positional = tuple(
        p.name for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    assert positional == case.positional


@pytest.mark.parametrize(("case", "name"), SCALARS, ids=str)
def test_scalar_argument_is_validated(case: ModuleCase, name: str) -> None:
    cls = type(case.build())
    build: Any = case.build
    kwargs = inspect.signature(cls).bind(*build.args, **build.keywords).arguments
    with pytest.raises(TypeError, match=r"."):
        cls(**(kwargs | {name: "wrong"}))

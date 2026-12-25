r"""Define utility functions shared by the tests."""

from __future__ import annotations

__all__ = ["SIZES", "get_scalar_parameters", "make_generator"]

import inspect
from typing import Any

import torch

# The sizes used to check that the modules work whatever their dimensions.
SIZES = (1, 2, 3)


def make_generator(seed: int = 42) -> torch.Generator:
    r"""Create a seeded CPU random number generator."""
    return torch.Generator().manual_seed(seed)


def get_scalar_parameters(target: Any) -> dict[str, str]:
    r"""Return the parameters of a class annotated as ``int``, ``float``
    or ``bool`` (optionally with ``None``), with their type."""
    scalars = {}
    for name, parameter in inspect.signature(target).parameters.items():
        kinds = {part.strip() for part in str(parameter.annotation).split("|")} - {"None"}
        if len(kinds) == 1 and kinds <= {"int", "float", "bool"}:
            scalars[name] = kinds.pop()
    return scalars

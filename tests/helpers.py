r"""Define utility functions shared by the tests."""

from __future__ import annotations

__all__ = [
    "SIZES",
    "ComputedModel",
    "get_scalar_parameters",
    "get_shape_module",
    "make_generator",
]

import inspect
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from xainam.models import AdditiveModel, TermBlock

if TYPE_CHECKING:
    from collections.abc import Sequence

T = TypeVar("T")

# The sizes used to check that the modules work whatever their dimensions.
SIZES = (1, 2)


def make_generator(seed: int = 42) -> torch.Generator:
    r"""Create a seeded CPU random number generator."""
    return torch.Generator().manual_seed(seed)


def get_shape_module(model: AdditiveModel, cls: type[T], *, index: int = 0) -> T:
    r"""Return the shape module of a block of a model, with its type."""
    module = model.get_submodule(f"blocks.{index}.shape_module")
    assert isinstance(module, cls), f"the block has a {type(module).__qualname__}"
    return module


def get_scalar_parameters(target: Any) -> dict[str, str]:
    r"""Return the parameters of a class annotated as ``int``, ``float``
    or ``bool`` (optionally with ``None``), with their type."""
    scalars = {}
    for name, parameter in inspect.signature(target).parameters.items():
        kinds = {part.strip() for part in str(parameter.annotation).split("|")} - {"None"}
        if len(kinds) == 1 and kinds <= {"int", "float", "bool"}:
            scalars[name] = kinds.pop()
    return scalars


class _ComputedTerms(TermBlock):
    r"""A block that only names the terms of a ``ComputedModel``."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        msg = "A ComputedModel computes its contributions itself"
        raise NotImplementedError(msg)


class ComputedModel(AdditiveModel):
    r"""An additive model whose subclasses implement
    ``_compute_contributions``, to control the values of the terms."""

    def __init__(
        self,
        num_features: int,
        terms: Sequence[Sequence[int]],
        num_outputs: int = 1,
        *,
        feature_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        super().__init__(
            num_features,
            [_ComputedTerms(terms)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )

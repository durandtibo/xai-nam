r"""Define utility functions shared by the tests."""

from __future__ import annotations

__all__ = [
    "SIZES",
    "ComputedModel",
    "get_scalar_parameters",
    "get_shape_module",
    "make_generator",
    "make_missing_data",
    "make_missing_model",
]

import inspect
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from xainam.models import NAM, AdditiveModel, TermBlock
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Sequence

T = TypeVar("T")

# The sizes used to check that the modules work whatever their dimensions.
SIZES = (1, 2)


def make_generator(seed: int = 42) -> torch.Generator:
    r"""Create a seeded CPU random number generator."""
    return torch.Generator().manual_seed(seed)


def make_missing_data(
    num_samples: int = 8, num_features: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Create features where some values of the first feature are
    missing, and their mask."""
    features = torch.rand(num_samples, num_features, generator=make_generator())
    missing = torch.zeros_like(features, dtype=torch.bool)
    missing[1::3, 0] = True
    return torch.where(missing, torch.nan, features), missing


def make_missing_model(num_features: int = 2, **kwargs: Any) -> NAM:
    r"""Create a seeded NAM that handles missing values, whose
    contributions of the missing values are not zero."""
    torch.manual_seed(0)
    model = NAM(num_features, Regression(), hidden_sizes=(4,), missing_values=True, **kwargs).eval()
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(0.5)
    return model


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
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        super().__init__(
            num_features,
            [_ComputedTerms(terms)],
            Regression(num_outputs),
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

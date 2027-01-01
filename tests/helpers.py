r"""Define utility functions shared by the tests."""

from __future__ import annotations

__all__ = [
    "SIZES",
    "ComputedModel",
    "as_table",
    "get_scalar_parameters",
    "get_shape_module",
    "make_codes",
    "make_generator",
    "make_missing_data",
    "make_missing_model",
]

import inspect
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from xainam.data import Categorical, Numeric, Schema, TableData
from xainam.models import NAM, AdditiveModel, Block
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tests.registry import ModuleCase

T = TypeVar("T")

# The sizes used to check that the modules work whatever their dimensions.
SIZES = (1, 2)


def make_generator(seed: int = 42) -> torch.Generator:
    r"""Create a seeded CPU random number generator."""
    return torch.Generator().manual_seed(seed)


def as_table(
    source: Schema | AdditiveModel,
    features: torch.Tensor,
    target: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
) -> TableData:
    r"""Create the data of some tensors, with a schema or that of a
    model."""
    if isinstance(source, Schema):
        schema = source
    else:
        # A module without a schema stands for a model that no tool accepts.
        schema = getattr(source, "schema", None) or Schema.numeric(features.shape[1])
    return TableData(schema, features, target, weight)


def make_codes(module: object, features: torch.Tensor) -> torch.Tensor:
    r"""Replace the values of the categorical features of a model by
    category codes, and return the other inputs unchanged."""
    schema = getattr(module, "schema", None)
    if schema is None or not schema.categorical:
        return features
    features = features.clone()
    for column in schema.categorical:
        features[:, column] = features[:, column].abs().floor() % len(schema[column].categories)
    return features


def make_missing_data(
    num_samples: int = 8, num_features: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Create features where some values of the first feature are
    missing, and their mask."""
    features = torch.rand(num_samples, num_features, generator=make_generator())
    missing = torch.zeros_like(features, dtype=torch.bool)
    missing[1::3, 0] = True
    return torch.where(missing, torch.nan, features), missing


def categorical_schema(
    num_features: int, categorical: Mapping[int, int], *, nullable: bool = False
) -> Schema:
    r"""Create a schema with categorical features at some positions, given
    with their numbers of categories."""
    return Schema(
        [
            Categorical(
                f"x{i}", tuple(str(code) for code in range(categorical[i])), nullable=nullable
            )
            if i in categorical
            else Numeric(f"x{i}", nullable=nullable)
            for i in range(num_features)
        ]
    )


def build_nullable(case: ModuleCase) -> AdditiveModel:
    r"""Build the model of a case with all its features nullable."""
    build = case.build
    assert isinstance(build, partial)
    schema = Schema([replace(feature, nullable=True) for feature in build.args[0]])
    model = partial(build.func, schema, *build.args[1:], **build.keywords)()
    assert isinstance(model, AdditiveModel)
    return model


def make_missing_model(num_features: int = 2, **kwargs: Any) -> NAM:
    r"""Create a seeded NAM of nullable features, whose effects of the
    missing values are not zero."""
    torch.manual_seed(0)
    model = NAM(
        Schema.numeric(num_features, nullable=True), Regression(), hidden_sizes=(4,), **kwargs
    ).eval()
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.fill_(0.5)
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


class _ComputedTerms(Block):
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
        nullable: bool = False,
    ) -> None:
        super().__init__(
            Schema.numeric(num_features, nullable=nullable),
            [_ComputedTerms(terms)],
            Regression(num_outputs),
            term_dropout=term_dropout,
        )

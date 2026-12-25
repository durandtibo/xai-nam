r"""Define one test case per layer, shape module and model.

The contract tests of ``tests/integration/modules`` run on every case,
so a new module is covered by adding one entry to ``CASES``.
"""

from __future__ import annotations

__all__ = ["CASES", "EXEMPT_MODULES", "FLOAT16_OVERFLOWS", "MODEL_CASES", "ModuleCase"]

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

from tests.helpers import make_generator
from xainam.models import NAM
from xainam.nn import GroupedExU, GroupedLinear, ReLUn, TermDropout
from xainam.shapes import MLPShapeModule

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class ModuleCase:
    r"""Describe how to build a module and what to feed it.

    Attributes:
        name: The identifier of the case.
        build: A function that returns a new module. Two calls return
            modules with different parameters (random initialization).
        shape: The shape of the input.
        positional: The constructor arguments that may be positional.
        wrong_shape: A shape that must be rejected with a
            ``ValueError``, or ``None`` if the module accepts any shape.
    """

    name: str
    build: Callable[[], nn.Module]
    shape: tuple[int, ...]
    positional: tuple[str, ...] = ()
    wrong_shape: tuple[int, ...] | None = None

    def make_input(self) -> torch.Tensor:
        r"""Create a seeded ``float32`` input in ``[-1, 1)``."""
        return torch.rand(self.shape, generator=make_generator()) * 2 - 1

    def __repr__(self) -> str:
        return self.name


_SIZES = ("num_groups", "in_features", "out_features")
_SHAPE_SIZES = ("num_terms", "in_features", "out_features")

LAYER_CASES = [
    ModuleCase(
        "GroupedLinear",
        partial(GroupedLinear, 3, 2, 4),
        (5, 3, 2),
        positional=_SIZES,
        wrong_shape=(5, 2, 2),
    ),
    ModuleCase(
        "GroupedExU",
        partial(GroupedExU, 3, 2, 4),
        (5, 3, 2),
        positional=_SIZES,
        wrong_shape=(5, 3, 1),
    ),
    ModuleCase("ReLUn", partial(ReLUn), (5, 3), positional=("max_value",)),
    ModuleCase(
        "TermDropout", partial(TermDropout, 0.5), (5, 3, 2), positional=("p",), wrong_shape=(5, 3)
    ),
]

SHAPE_CASES = [
    ModuleCase(
        f"MLPShapeModule-{activation}",
        partial(MLPShapeModule, 3, 1, 2, hidden_sizes=(8, 4), activation=activation),
        (5, 3, 1),
        positional=_SHAPE_SIZES,
        wrong_shape=(5, 2, 1),
    )
    for activation in ("relu", "exu")
]

MODEL_CASES = [
    ModuleCase(
        f"NAM-{activation}-{num_outputs}",
        partial(
            NAM,
            3,
            num_outputs,
            hidden_sizes=(8, 4),
            activation=activation,
            dropout=0.1,
            feature_dropout=0.1,
        ),
        (5, 3),
        positional=("num_features", "num_outputs"),
        wrong_shape=(5, 4),
    )
    for activation in ("relu", "exu")
    for num_outputs in (1, 3)
]

CASES = LAYER_CASES + SHAPE_CASES + MODEL_CASES

# The public modules that have no case, with the reason.
EXEMPT_MODULES = {
    "BaseAdditiveModel": "abstract class",
    "BaseShapeModule": "abstract class",
}

# The cases whose outputs overflow in ``float16`` for large inputs, with the magnitude of the input.
# ExU computes ``exp(W) x`` with ``W`` up to 5, so ``exp(5) * 1000`` is larger than 65504. The ReLU-1
# that follows it in a model clips the value, so only the layer alone is concerned.
FLOAT16_OVERFLOWS = {("GroupedExU", 1e3)}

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

from tests.helpers import categorical_schema, make_generator
from xainam.data import Schema
from xainam.models import (
    ANOVATPNN,
    GPNAM,
    HONAM,
    NAM,
    NATT,
    NBM,
    NODEGAM,
    SPAM,
    AdditiveModel,
    BayesNAM,
    DNAMite,
    Ensemble,
    FeatureTerms,
    GrandSlamin,
    MultitaskNAM,
    SplineNAM,
    TimeNAM,
)
from xainam.nn import (
    GroupedExU,
    GroupedLinear,
    ReLUn,
    SmoothStep,
    TermDropout,
    TransformerBlock,
    VariationalGroupedLinear,
)
from xainam.shapes import (
    BasisShapeModule,
    BinnedShapeModule,
    FourierShapeModule,
    MLPShapeModule,
    MultitaskShapeModule,
    SplineShapeModule,
    TensorProductShapeModule,
)
from xainam.tasks import EvidentialClassification, EvidentialRegression, Regression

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
        differentiable_input: ``False`` if the output is piecewise
            constant in the input, which then has no gradient.
        changed: Functions that return a module with another value of an
            argument that no shape reveals: its state dict must not load
            into the module.
    """

    name: str
    build: Callable[..., nn.Module]
    shape: tuple[int, ...]
    positional: tuple[str, ...] = ()
    wrong_shape: tuple[int, ...] | None = None
    differentiable_input: bool = True
    changed: tuple[Callable[..., nn.Module], ...] = ()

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
    ModuleCase(
        "VariationalGroupedLinear",
        partial(VariationalGroupedLinear, 3, 2, 4),
        (5, 3, 2),
        positional=_SIZES,
        wrong_shape=(5, 2, 2),
    ),
    ModuleCase("SmoothStep", partial(SmoothStep), (5, 3), positional=("gamma",)),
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

SHAPE_CASES.append(
    ModuleCase(
        "MultitaskShapeModule",
        partial(MultitaskShapeModule, 3, 2, num_subnets=4, hidden_sizes=(8,)),
        (5, 3, 1),
        positional=("num_terms", "out_features"),
        wrong_shape=(5, 2, 1),
    )
)

SHAPE_CASES += [
    ModuleCase(
        f"BasisShapeModule-{out_features}",
        partial(BasisShapeModule, 3, 1, out_features, num_bases=4, hidden_sizes=(8,)),
        (5, 3, 1),
        positional=_SHAPE_SIZES,
        wrong_shape=(5, 2, 1),
    )
    for out_features in (1, 2)
]

MODEL_CASES = [
    ModuleCase(
        f"NAM-{activation}-{num_outputs}",
        partial(
            NAM,
            Schema.numeric(3),
            Regression(num_outputs),
            hidden_sizes=(8, 4),
            activation=activation,
            dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for activation in ("relu", "exu")
    for num_outputs in (1, 3)
]

MODEL_CASES += [
    ModuleCase(
        f"MultitaskNAM-{activation}",
        partial(
            MultitaskNAM,
            Schema.numeric(3),
            Regression(2),
            num_subnets=4,
            hidden_sizes=(8, 4),
            activation=activation,
            dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for activation in ("relu", "exu")
]

MODEL_CASES += [
    ModuleCase(
        f"NBM-{num_outputs}",
        partial(
            NBM,
            Schema.numeric(3),
            Regression(num_outputs),
            num_bases=4,
            hidden_sizes=(8, 4),
            dropout=0.1,
            basis_dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

MODEL_CASES += [
    ModuleCase(
        f"NAM-pairs-{num_outputs}",
        partial(
            NAM,
            Schema.numeric(3),
            Regression(num_outputs),
            pairs="all",
            hidden_sizes=(8, 4),
            dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

MODEL_CASES.append(
    ModuleCase(
        "NBM-pairs",
        partial(
            NBM,
            Schema.numeric(3),
            Regression(),
            pairs=[(0, 1), (1, 2)],
            num_bases=4,
            hidden_sizes=(8,),
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
)

MODEL_CASES += [
    ModuleCase(
        f"GrandSlamin-{hierarchy}",
        partial(
            GrandSlamin,
            Schema.numeric(3),
            Regression(),
            hierarchy=hierarchy,
            hidden_sizes=(8, 4),
            dropout=0.1,
        ),
        (5, 3),
        changed=(
            partial(
                GrandSlamin, Schema.numeric(3), Regression(), hierarchy=other, hidden_sizes=(8, 4)
            ),
            partial(
                GrandSlamin,
                Schema.numeric(3),
                Regression(),
                hierarchy=hierarchy,
                gamma=2.0,
                hidden_sizes=(8, 4),
            ),
        ),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for hierarchy, other in (("none", "weak"), ("weak", "strong"), ("strong", "none"))
] + [
    ModuleCase(
        "GrandSlamin-2",
        partial(GrandSlamin, Schema.numeric(3), Regression(2), hidden_sizes=(8, 4), dropout=0.1),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
]

MODEL_CASES += [
    ModuleCase(
        f"SPAM-{num_outputs}",
        partial(
            SPAM,
            Schema.numeric(3),
            Regression(num_outputs),
            rank=4,
            basis_dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        changed=(
            partial(
                SPAM, Schema.numeric(3), Regression(num_outputs), rank=4, geometric_rescaling=False
            ),
        ),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]


MODEL_CASES += [
    ModuleCase(
        f"BayesNAM-{num_outputs}",
        partial(
            BayesNAM,
            Schema.numeric(3),
            Regression(num_outputs),
            hidden_sizes=(8, 4),
            dropout=0.1,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]


MODEL_CASES += [
    ModuleCase(
        "BayesNAM-pairs",
        partial(BayesNAM, Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(8, 4)),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
]


MODEL_CASES += [
    ModuleCase(
        f"NAM-{type(task).__qualname__}",
        partial(NAM, Schema.numeric(3), task, hidden_sizes=(8, 4), dropout=0.1, term_dropout=0.1),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for task in (EvidentialRegression(), EvidentialClassification(3))
]


def _build_additive_model(
    num_features: int,
    num_outputs: int = 1,
    *,
    term_dropout: float = 0.0,
    missing_values: bool = False,
) -> AdditiveModel:
    r"""Create a small model with a block of main effects and a block of
    a pair."""
    return AdditiveModel(
        Schema.numeric(num_features),
        [
            FeatureTerms([(0,), (1,), (2,)], SplineShapeModule(3, 2, num_knots=5)),
            FeatureTerms([(0, 2)], MLPShapeModule(1, 2, 2, hidden_sizes=(4,), dropout=0.1)),
        ],
        Regression(num_outputs),
        term_dropout=term_dropout,
        missing_values=missing_values,
    )


MODEL_CASES.append(
    ModuleCase(
        "AdditiveModel",
        partial(_build_additive_model, 3, 2, term_dropout=0.1),
        (5, 3),
        positional=("schema", "blocks", "task"),
        wrong_shape=(5, 4),
    )
)


def _build_feature_terms() -> FeatureTerms:
    r"""Create a small block of two pairs."""
    return FeatureTerms([(0, 2), (1, 2)], MLPShapeModule(2, 2, 1, hidden_sizes=(4,)))


LAYER_CASES.append(
    ModuleCase(
        "FeatureTerms",
        _build_feature_terms,
        (5, 3),
        positional=("terms", "shape_module"),
    )
)


def _build_ensemble() -> Ensemble:
    r"""Create an ensemble of two small NAMs."""
    return Ensemble(
        [NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,), dropout=0.1) for _ in range(2)]
    )


MODEL_CASES.append(
    ModuleCase("Ensemble", _build_ensemble, (5, 3), positional=("models",), wrong_shape=(5, 4))
)

SHAPE_CASES += [
    ModuleCase(
        f"SplineShapeModule-{out_features}",
        partial(SplineShapeModule, 3, out_features, num_knots=5),
        (5, 3, 1),
        positional=("num_terms", "out_features"),
        wrong_shape=(5, 2, 1),
    )
    for out_features in (1, 2)
]

MODEL_CASES += [
    ModuleCase(
        f"SplineNAM-{num_outputs}",
        partial(
            SplineNAM, Schema.numeric(3), Regression(num_outputs), num_knots=5, term_dropout=0.1
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

SHAPE_CASES += [
    ModuleCase(
        f"FourierShapeModule-{out_features}",
        partial(FourierShapeModule, 3, out_features, num_frequencies=8),
        (5, 3, 1),
        positional=("num_terms", "out_features"),
        wrong_shape=(5, 2, 1),
    )
    for out_features in (1, 2)
]

MODEL_CASES += [
    ModuleCase(
        f"GPNAM-{num_outputs}",
        partial(
            GPNAM, Schema.numeric(3), Regression(num_outputs), num_frequencies=8, term_dropout=0.1
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

SHAPE_CASES += [
    ModuleCase(
        f"BinnedShapeModule-{out_features}",
        partial(BinnedShapeModule, 3, out_features, num_bins=5, embedding_dim=4, hidden_sizes=(8,)),
        (5, 3, 1),
        changed=(
            partial(
                BinnedShapeModule,
                3,
                out_features,
                num_bins=5,
                embedding_dim=4,
                hidden_sizes=(8,),
                gamma=2.0,
            ),
            partial(
                BinnedShapeModule,
                3,
                out_features,
                num_bins=5,
                embedding_dim=4,
                hidden_sizes=(8,),
                kernel_size=1,
            ),
        ),
        positional=("num_terms", "out_features"),
        wrong_shape=(5, 2, 1),
        differentiable_input=False,
    )
    for out_features in (1, 2)
]

MODEL_CASES += [
    ModuleCase(
        f"DNAMite-{num_outputs}",
        partial(
            DNAMite,
            Schema.numeric(3),
            Regression(num_outputs),
            num_bins=5,
            embedding_dim=4,
            hidden_sizes=(8,),
        ),
        (5, 3),
        changed=(
            partial(
                DNAMite,
                Schema.numeric(3),
                Regression(num_outputs),
                num_bins=5,
                embedding_dim=4,
                hidden_sizes=(8,),
                gamma=2.0,
            ),
            partial(
                DNAMite,
                Schema.numeric(3),
                Regression(num_outputs),
                num_bins=5,
                embedding_dim=4,
                hidden_sizes=(8,),
                kernel_size=1,
            ),
        ),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
        differentiable_input=False,
    )
    for num_outputs in (1, 3)
]

LAYER_CASES.append(
    ModuleCase(
        "TransformerBlock",
        partial(TransformerBlock, 4, 2, attention_dropout=0.1, ff_dropout=0.1),
        (5, 3, 4),
        positional=("embedding_dim", "num_heads"),
        changed=(partial(TransformerBlock, 4, 1),),
        wrong_shape=(5, 3, 3),
    )
)

MODEL_CASES += [
    ModuleCase(
        f"NATT-{num_outputs}",
        partial(
            NATT,
            categorical_schema(4, {2: 3, 3: 2}),
            Regression(num_outputs),
            embedding_dim=8,
            num_layers=2,
            num_heads=2,
            head_hidden_sizes=(8,),
            hidden_sizes=(8, 4),
        ),
        (5, 4),
        positional=("schema", "task"),
        wrong_shape=(5, 5),
        changed=(
            partial(
                NATT,
                categorical_schema(4, {2: 3, 3: 2}),
                Regression(num_outputs),
                embedding_dim=8,
                num_layers=2,
                num_heads=4,
                head_hidden_sizes=(8,),
                hidden_sizes=(8, 4),
            ),
        ),
    )
    for num_outputs in (1, 3)
]

MODEL_CASES.append(
    ModuleCase(
        "NATT-missing",
        partial(
            NATT,
            categorical_schema(4, {2: 3, 3: 2}),
            Regression(),
            embedding_dim=8,
            num_layers=2,
            num_heads=2,
            head_hidden_sizes=(8,),
            hidden_sizes=(8, 4),
            missing_values=True,
        ),
        (5, 4),
        positional=("schema", "task"),
        wrong_shape=(5, 5),
    )
)

MODEL_CASES += [
    ModuleCase(
        f"HONAM-{num_outputs}",
        partial(
            HONAM,
            Schema.numeric(3),
            Regression(num_outputs),
            embedding_dim=4,
            hidden_sizes=(8,),
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

MODEL_CASES += [
    ModuleCase(
        f"TimeNAM-{num_outputs}",
        partial(
            TimeNAM, Schema.numeric(3), Regression(num_outputs), hidden_sizes=(8, 4), dropout=0.1
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

SHAPE_CASES += [
    ModuleCase(
        f"TensorProductShapeModule-{in_features}",
        partial(TensorProductShapeModule, 3, in_features, 2, num_bases=4, num_reference=16),
        (5, 3, in_features),
        positional=_SHAPE_SIZES,
        wrong_shape=(5, 2, in_features),
    )
    for in_features in (1, 2)
]

MODEL_CASES += [
    ModuleCase(
        f"ANOVATPNN-{num_outputs}",
        partial(
            ANOVATPNN,
            Schema.numeric(3),
            Regression(num_outputs),
            num_bases=4,
            num_reference=16,
            term_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for num_outputs in (1, 3)
]

MODEL_CASES += [
    ModuleCase(
        f"NODEGAM-{attention_dim}-{num_outputs}",
        partial(
            NODEGAM,
            Schema.numeric(3),
            Regression(num_outputs),
            num_layers=2,
            num_trees=8,
            depth=2,
            attention_dim=attention_dim,
            last_dropout=0.1,
        ),
        (5, 3),
        positional=("schema", "task"),
        wrong_shape=(5, 4),
    )
    for attention_dim in (None, 4)
    for num_outputs in (1, 3)
]

CASES = LAYER_CASES + SHAPE_CASES + MODEL_CASES

# The public modules that have no case, with the reason.
EXEMPT_MODULES = {
    "BaseShapeModule": "abstract class",
    "Block": "abstract class",
}

# The cases whose outputs or gradients overflow in ``float16`` for large inputs, with the magnitude of the input.
# ExU computes ``exp(W) x`` with ``W`` up to 5, so ``exp(5) * 1000`` is larger than 65504. The ReLU-1
# that follows it in a model clips the value, so only the layer alone is concerned.
# HONAM multiplies the embeddings of two features, each of the order of the input, so the gradients
# through the product are of the order of the squared input.
FLOAT16_OVERFLOWS = {("GroupedExU", 1e3), ("HONAM-1", 1e3), ("HONAM-3", 1e3)}

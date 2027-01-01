from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from tests.conftest import matplotlib_available
from tests.helpers import as_table, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import Schema
from xainam.explain import (
    LaplaceApproximation,
    PurifiedModel,
    feature_importance,
    group_importance,
    local_contributions,
    pattern_gam,
    purify,
    shape_curves,
    shape_surfaces,
)
from xainam.models import AdditiveModel, Block, block_from_config, block_to_config
from xainam.penalties import (
    BasePenalty,
    GateEntropyPenalty,
    GateSelectionPenalty,
    GaussianPriorPenalty,
    GroupLassoPenalty,
    KLDivergencePenalty,
    MarginalClarityPenalty,
    MonotonicityPenalty,
    SmoothnessPenalty,
)
from xainam.plot import plot_shape_curves, plot_shape_surfaces
from xainam.report import model_table
from xainam.training import fit, prune_terms, train_gaminet

if TYPE_CHECKING:
    from collections.abc import Callable

######################################
#     Tests for the block matrix     #
######################################


def _build(case: ModuleCase) -> AdditiveModel:
    torch.manual_seed(0)
    model = case.build()
    assert isinstance(model, AdditiveModel)
    return model


def _quantities(model: AdditiveModel) -> str:
    r"""Name the quantities of the contract that a model has."""
    values = {
        "weights": bool(model.weights()),
        "roughness": bool(model.roughness().any()),
        "gates": model.gates() is not None,
        "kl": bool(model.kl() != 0),
    }
    return " ".join(name for name, present in values.items() if present)


def test_block_contract_matrix() -> None:
    matrix = {case.name.split("-")[0]: _quantities(_build(case)) for case in MODEL_CASES}
    assert matrix == {
        "NAM": "weights",
        "MultitaskNAM": "weights",
        "NBM": "weights",
        "GrandSlamin": "weights gates",
        "SPAM": "",
        "BayesNAM": "weights kl",
        "AdditiveModel": "weights roughness",
        "Ensemble": "weights",
        "SplineNAM": "weights roughness",
        "GPNAM": "weights",
        "DNAMite": "weights",
        "NATT": "",
        "HONAM": "",
        "TimeNAM": "weights",
        "ANOVATPNN": "weights",
        "NODEGAM": "",
    }


PENALTIES: list[type[BasePenalty]] = [
    GroupLassoPenalty,
    GaussianPriorPenalty,
    SmoothnessPenalty,
    KLDivergencePenalty,
]
GATE_PENALTIES: list[type[BasePenalty]] = [GateSelectionPenalty, GateEntropyPenalty]
GATED = [case for case in MODEL_CASES if _build(case).gates() is not None]
UNGATED = [case for case in MODEL_CASES if _build(case).gates() is None]


@pytest.mark.parametrize("penalty", PENALTIES, ids=lambda p: p.__qualname__)
@pytest.mark.parametrize("case", MODEL_CASES, ids=str)
def test_penalty_runs_on_every_model(case: ModuleCase, penalty: type[BasePenalty]) -> None:
    model = _build(case)
    assert torch.isfinite(penalty(1.0)(model, model(case.make_input()).contributions))


@pytest.mark.parametrize("penalty", GATE_PENALTIES, ids=lambda p: p.__qualname__)
@pytest.mark.parametrize("case", GATED, ids=str)
def test_gate_penalty_runs_on_a_gated_model(case: ModuleCase, penalty: type[BasePenalty]) -> None:
    model = _build(case)
    assert torch.isfinite(penalty(1.0)(model, model(case.make_input()).contributions))


@pytest.mark.parametrize("penalty", GATE_PENALTIES, ids=lambda p: p.__qualname__)
@pytest.mark.parametrize("case", UNGATED, ids=str)
def test_gate_penalty_raises_on_a_model_without_gates(
    case: ModuleCase, penalty: type[BasePenalty]
) -> None:
    model = _build(case)
    contributions = model(case.make_input()).contributions
    with pytest.raises(TypeError, match=r"has no gates"):
        penalty(1.0)(model, contributions)


# The blocks of an ensemble hold whole models, which have no configuration.
CONFIGURABLE = [case for case in MODEL_CASES if not case.name.startswith("Ensemble")]


##########################################
#     Tests for the models of tools      #
##########################################


def _data() -> torch.Tensor:
    return torch.rand(8, 3, generator=make_generator())


TOOLS: dict[str, Callable[[Any, torch.Tensor], object]] = {
    "feature_importance": lambda model, data: feature_importance(model, as_table(model, data)),
    "group_importance": lambda model, data: group_importance(model, as_table(model, data), [[0]]),
    "local_contributions": lambda model, data: local_contributions(
        model, as_table(model, data), as_table(model, data)
    ),
    "pattern_gam": lambda model, data: pattern_gam(model, as_table(model, data, data[:, :1])),
    "purify": lambda model, data: purify(model, as_table(model, data)),
    "PurifiedModel": lambda model, data: PurifiedModel(model),  # noqa: ARG005
    "LaplaceApproximation": lambda model, data: LaplaceApproximation(model),  # noqa: ARG005
    "shape_curves": lambda model, data: shape_curves(model, as_table(model, data)),
    "shape_surfaces": lambda model, data: shape_surfaces(model, as_table(model, data)),
    "model_table": lambda model, data: model_table(model),  # noqa: ARG005
    "MarginalClarityPenalty": lambda model, data: MarginalClarityPenalty()(
        model, data.unsqueeze(-1)
    ),
    "MonotonicityPenalty": lambda model, data: MonotonicityPenalty({0: 1})(
        model, data.unsqueeze(-1)
    ),
    "fit": lambda model, data: fit(model, as_table(model, data, data[:, :1]), max_epochs=1),
    "prune_terms": lambda model, data: prune_terms(
        model, as_table(model, data), as_table(model, data, data[:, :1])
    ),
    "train_gaminet": lambda model, data: train_gaminet(
        lambda pairs: model,  # noqa: ARG005
        as_table(Schema.numeric(data.shape[1]), data, data[:, :1]),
        as_table(Schema.numeric(data.shape[1]), data, data[:, :1]),
        fit=lambda model, penalties: None,  # noqa: ARG005
    ),
}


class _NamesItsTerms(nn.Module):
    r"""A module that has terms but is not an ``AdditiveModel``."""

    num_features = 3
    terms = ((0,), (1,), (2,))


NOT_ADDITIVE = [nn.Linear(3, 1), _NamesItsTerms()]


@pytest.mark.parametrize("model", NOT_ADDITIVE, ids=lambda m: type(m).__qualname__)
@pytest.mark.parametrize("name", TOOLS)
def test_tool_rejects_a_model_that_is_not_additive(name: str, model: nn.Module) -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        TOOLS[name](model, _data())


@matplotlib_available
@pytest.mark.parametrize("plot", [plot_shape_curves, plot_shape_surfaces])
def test_plot_rejects_a_model_that_is_not_additive(
    plot: Callable[[Any, torch.Tensor], object],
) -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*AdditiveModel"):
        plot(nn.Linear(3, 1), _data())


##############################################
#     Tests for the selection of terms     #
##############################################


@pytest.mark.parametrize("case", MODEL_CASES, ids=str)
def test_select_keeps_the_values_of_the_terms(case: ModuleCase) -> None:
    model = _build(case).eval()
    x = case.make_input()
    if not model.initialized:
        model.initialize(as_table(model, x))
    values = model.scaler.scale(x)
    blocks = [block for block in model.blocks if isinstance(block, Block)]
    selected = [block.select(block.terms[::-1][:2]).eval() for block in blocks]
    assert objects_are_allclose(
        [block(values) for block in selected],
        [block(values).flip(1)[:, :2] for block in blocks],
        atol=1e-5,
        equal_nan=True,
    )


#######################################
#     Tests for the configuration     #
#######################################


@pytest.mark.parametrize("case", CONFIGURABLE, ids=str)
def test_config_rebuilds_the_blocks(case: ModuleCase) -> None:
    model = _build(case).eval()
    x = case.make_input()
    if not model.initialized:
        model.initialize(as_table(model, x))
    values = model.scaler.scale(x)
    blocks = [block for block in model.blocks if isinstance(block, Block)]
    rebuilt = []
    for block in blocks:
        config = json.loads(json.dumps(block_to_config(block), allow_nan=False))
        other = block_from_config(config).eval()
        other.load_state_dict(block.state_dict())
        rebuilt.append(other)
    assert objects_are_allclose(
        [block(values) for block in rebuilt],
        [block(values) for block in blocks],
        equal_nan=True,
    )


@pytest.mark.parametrize("case", CONFIGURABLE, ids=str)
def test_config_rebuilds_the_selected_blocks(case: ModuleCase) -> None:
    model = _build(case).eval()
    x = case.make_input()
    if not model.initialized:
        model.initialize(as_table(model, x))
    values = model.scaler.scale(x)
    blocks = [block for block in model.blocks if isinstance(block, Block)]
    selected = [block.select(block.terms[::-1][:2]).eval() for block in blocks]
    rebuilt = []
    for block in selected:
        other = block_from_config(json.loads(json.dumps(block_to_config(block)))).eval()
        other.load_state_dict(block.state_dict())
        rebuilt.append(other)
    assert objects_are_allclose(
        [block(values) for block in rebuilt],
        [block(values) for block in selected],
        equal_nan=True,
    )

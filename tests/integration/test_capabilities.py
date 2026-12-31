from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch import nn

from tests.conftest import matplotlib_available
from tests.helpers import make_generator
from tests.registry import MODEL_CASES, ModuleCase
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
from xainam.losses import MSELoss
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
from xainam.utils.capabilities import (
    HasGates,
    HasRoughness,
    HasTermParameters,
    HasVariationalLayers,
    has_capability,
)

if TYPE_CHECKING:
    from collections.abc import Callable

###########################################
#     Tests for the capability matrix     #
###########################################

CAPABILITIES = [HasTermParameters, HasRoughness, HasGates, HasVariationalLayers]

PENALTIES: list[tuple[type[BasePenalty], type]] = [
    (GroupLassoPenalty, HasTermParameters),
    (GaussianPriorPenalty, HasTermParameters),
    (SmoothnessPenalty, HasRoughness),
    (GateSelectionPenalty, HasGates),
    (GateEntropyPenalty, HasGates),
    (KLDivergencePenalty, HasVariationalLayers),
]


def _capabilities(case: ModuleCase) -> str:
    model = _build(case)
    return " ".join(c.__qualname__ for c in CAPABILITIES if has_capability(model, c))


def test_capability_matrix() -> None:
    terms = "HasTermParameters"
    names = [case.name for case in MODEL_CASES]
    matrix = {
        name.split("-")[0]: _capabilities(case)
        for name, case in zip(names, MODEL_CASES, strict=True)
    }
    assert matrix == {
        "AdditiveModel": f"{terms} HasRoughness",
        "NAM": terms,
        "MultitaskNAM": terms,
        "NBM": terms,
        "GrandSlamin": f"{terms} HasGates",
        "SPAM": "",
        "BayesNAM": f"{terms} HasVariationalLayers",
        "EviNAM": terms,
        "Ensemble": terms,
        "SplineNAM": f"{terms} HasRoughness",
        "GPNAM": terms,
        "DNAMite": terms,
        "NATT": "",
        "HONAM": "",
        "TimeNAM": terms,
        "ANOVATPNN": terms,
        "NODEGAM": "",
    }


def _build(case: ModuleCase) -> nn.Module:
    torch.manual_seed(0)
    return case.build()


PARAMS = [
    (case, penalty, has_capability(_build(case), capability))
    for case in MODEL_CASES
    for penalty, capability in PENALTIES
]
SUPPORTED = [(case, penalty) for case, penalty, supported in PARAMS if supported]
UNSUPPORTED = [(case, penalty) for case, penalty, supported in PARAMS if not supported]


@pytest.mark.parametrize(("case", "penalty"), SUPPORTED, ids=str)
def test_penalty_runs_on_a_model_with_the_capability(
    case: ModuleCase, penalty: type[BasePenalty]
) -> None:
    model = _build(case)
    assert torch.isfinite(penalty(1.0)(model, model(case.make_input()).contributions))


@pytest.mark.parametrize(("case", "penalty"), UNSUPPORTED, ids=str)
def test_penalty_raises_on_a_model_without_the_capability(
    case: ModuleCase, penalty: type[BasePenalty]
) -> None:
    model = _build(case)
    contributions = model(case.make_input()).contributions
    with pytest.raises(TypeError, match=type(model).__qualname__):
        penalty(1.0)(model, contributions)


##########################################
#     Tests for the models of tools      #
##########################################


def _data() -> torch.Tensor:
    return torch.rand(8, 3, generator=make_generator())


TOOLS: dict[str, Callable[[Any, torch.Tensor], object]] = {
    "feature_importance": feature_importance,
    "group_importance": lambda model, data: group_importance(model, data, [[0]]),
    "local_contributions": lambda model, data: local_contributions(model, data, data),
    "pattern_gam": lambda model, data: pattern_gam(model, data, data[:, :1], loss=MSELoss()),
    "purify": purify,
    "PurifiedModel": lambda model, data: PurifiedModel(model),  # noqa: ARG005
    "LaplaceApproximation": lambda model, data: LaplaceApproximation(model, loss=MSELoss()),  # noqa: ARG005
    "shape_curves": shape_curves,
    "shape_surfaces": shape_surfaces,
    "model_table": lambda model, data: model_table(model),  # noqa: ARG005
    "MarginalClarityPenalty": lambda model, data: MarginalClarityPenalty()(
        model, data.unsqueeze(-1)
    ),
    "MonotonicityPenalty": lambda model, data: MonotonicityPenalty({0: 1})(
        model, data.unsqueeze(-1)
    ),
    "fit": lambda model, data: fit(model, data, data[:, :1], loss=MSELoss(), max_epochs=1),
    "prune_terms": lambda model, data: prune_terms(model, data, data, data[:, :1], loss=MSELoss()),
    "train_gaminet": lambda model, data: train_gaminet(
        lambda pairs: model,  # noqa: ARG005
        data,
        data[:, :1],
        data,
        data[:, :1],
        fit=lambda model, penalties: None,  # noqa: ARG005
        loss=MSELoss(),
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

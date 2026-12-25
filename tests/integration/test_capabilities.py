from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.registry import MODEL_CASES, ModuleCase
from xainam.penalties import (
    BasePenalty,
    GateEntropyPenalty,
    GateSelectionPenalty,
    GaussianPriorPenalty,
    GroupLassoPenalty,
    KLDivergencePenalty,
    SmoothnessPenalty,
)
from xainam.utils.capabilities import (
    HasGates,
    HasRoughness,
    HasTermParameters,
    HasTerms,
    HasVariationalLayers,
    has_capability,
)

###########################################
#     Tests for the capability matrix     #
###########################################

CAPABILITIES = [HasTerms, HasTermParameters, HasRoughness, HasGates, HasVariationalLayers]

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
    return " ".join(c.__name__ for c in CAPABILITIES if has_capability(model, c))


def test_capability_matrix() -> None:
    terms = "HasTerms HasTermParameters"
    names = [case.name for case in MODEL_CASES]
    matrix = {
        name.split("-")[0]: _capabilities(case)
        for name, case in zip(names, MODEL_CASES, strict=True)
    }
    assert matrix == {
        "AdditiveModel": terms,
        "NAM": terms,
        "MultitaskNAM": terms,
        "NBM": terms,
        "NA2M": terms,
        "NB2M": terms,
        "GrandSlamin": f"{terms} HasGates",
        "SPAM": "HasTerms",
        "BayesNAM": f"{terms} HasVariationalLayers",
        "EviNAM": terms,
        "Ensemble": "HasTerms",
        "SplineNAM": f"{terms} HasRoughness",
        "GPNAM": terms,
        "DNAMite": terms,
        "NATT": "HasTerms",
        "HONAM": "HasTerms",
        "TimeNAM": terms,
        "ANOVATPNN": terms,
        "NODEGAM": "HasTerms",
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
    assert torch.isfinite(penalty()(model, model(case.make_input()).contributions))


@pytest.mark.parametrize(("case", "penalty"), UNSUPPORTED, ids=str)
def test_penalty_raises_on_a_model_without_the_capability(
    case: ModuleCase, penalty: type[BasePenalty]
) -> None:
    model = _build(case)
    contributions = model(case.make_input()).contributions
    with pytest.raises(TypeError, match=type(model).__name__):
        penalty()(model, contributions)

r"""Test that every tool rejects data with another schema than the model,
so a column is never read as another one."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import make_generator
from xainam.data import Numeric, Schema, TableData
from xainam.explain import (
    LaplaceApproximation,
    feature_importance,
    group_importance,
    local_contributions,
    pattern_gam,
    purify,
    shape_curves,
    shape_surfaces,
)
from xainam.models import GPNAM, NAM
from xainam.tasks import Regression
from xainam.training import fit, fit_ridge, prune_terms

if TYPE_CHECKING:
    from collections.abc import Callable

    from xainam.models import AdditiveModel

SCHEMA = Schema([Numeric("age"), Numeric("income")])


def _data(schema: Schema) -> TableData:
    features = torch.rand(8, 2, generator=make_generator())
    return TableData(schema, features, features.sum(dim=1, keepdim=True))


TOOLS = {
    "initialize": lambda model, data: model.initialize(data),
    "predict": lambda model, data: model.predict(data),
    "compute_outputs": lambda model, data: model.compute_outputs(data),
    "compute_contributions": lambda model, data: model.compute_contributions(data),
    "compute_mean_contributions": lambda model, data: model.compute_mean_contributions(data),
    "switch_off": lambda model, data: model.switch_off([0], data),
    "fit": fit,
    "fit-val": lambda model, data: fit(model, _data(SCHEMA), val=data),
    "fit_ridge": lambda _, data: fit_ridge(GPNAM(SCHEMA, Regression()), data),
    "prune_terms-train": lambda model, data: prune_terms(model, data, _data(SCHEMA)),
    "prune_terms-val": lambda model, data: prune_terms(model, _data(SCHEMA), data),
    "feature_importance": feature_importance,
    "group_importance": lambda model, data: group_importance(model, data, [[0, 1]]),
    "local_contributions-rows": lambda model, data: local_contributions(model, data, _data(SCHEMA)),
    "local_contributions-reference": lambda model, data: local_contributions(
        model, _data(SCHEMA), data
    ),
    "pattern_gam": pattern_gam,
    "purify": purify,
    "shape_curves": shape_curves,
    "shape_surfaces": shape_surfaces,
    "laplace-fit": lambda model, data: LaplaceApproximation(model).fit(data),
}


@pytest.mark.parametrize("tool", TOOLS.values(), ids=TOOLS.keys())
def test_tool_rejects_swapped_columns(tool: Callable[[AdditiveModel, TableData], object]) -> None:
    torch.manual_seed(0)
    model = NAM(SCHEMA, Regression(), hidden_sizes=(4,))
    swapped = _data(Schema([Numeric("income"), Numeric("age")]))
    with pytest.raises(ValueError, match=r"with the schema"):
        tool(model, swapped)

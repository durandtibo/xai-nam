r"""Check that the tools that take a dataset never give the model more
rows at once than their ``batch_size``, and that the survival tools need
memory linear in the number of rows."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema, sample_risk_sets
from xainam.explain import (
    feature_importance,
    group_importance,
    local_contributions,
    pattern_gam,
    purify,
    shape_curves,
    shape_surfaces,
)
from xainam.models import NAM, Ensemble
from xainam.tasks import Cox, Regression
from xainam.training import prune_terms

if TYPE_CHECKING:
    from collections.abc import Callable

BATCH_SIZE = 8

TOOLS: dict[str, Callable] = {
    "predict": lambda model, x, *_: model.predict(as_table(model, x), batch_size=BATCH_SIZE),
    "compute_contributions": lambda model, x, *_: model.compute_contributions(
        as_table(model, x), batch_size=BATCH_SIZE
    ),
    "compute_mean_contributions": lambda model, x, *_: model.compute_mean_contributions(
        as_table(model, x), batch_size=BATCH_SIZE
    ),
    "feature_importance": lambda model, x, *_: feature_importance(
        model, as_table(model, x), batch_size=BATCH_SIZE
    ),
    "group_importance": lambda model, x, *_: group_importance(
        model, as_table(model, x), [[0, 1]], batch_size=BATCH_SIZE
    ),
    "local_contributions": lambda model, x, *_: local_contributions(
        model, as_table(model, x), as_table(model, x), batch_size=BATCH_SIZE
    ),
    "pattern_gam": lambda model, x, y: pattern_gam(
        model, as_table(model, x, y), batch_size=BATCH_SIZE
    ),
    "purify": lambda model, x, *_: purify(model, as_table(model, x), batch_size=BATCH_SIZE),
    "shape_curves": lambda model, x, *_: shape_curves(
        model, as_table(model, x), batch_size=BATCH_SIZE
    ),
    "shape_surfaces": lambda model, x, *_: shape_surfaces(
        model, as_table(model, x), num_points=5, batch_size=BATCH_SIZE
    ),
    "shape_curves_samples": lambda model, x, *_: shape_curves(
        model,
        as_table(model, x),
        batch_size=BATCH_SIZE,
        samples=partial(Ensemble([model]).member_contributions, batch_size=BATCH_SIZE),
    ),
    "prune_terms": lambda model, x, y: prune_terms(
        model, as_table(model, x), as_table(model, x, y), batch_size=BATCH_SIZE
    ),
    "switch_off": lambda model, x, *_: model.switch_off(
        [0], as_table(model, x), batch_size=BATCH_SIZE
    ),
}


@pytest.mark.parametrize("tool", TOOLS.values(), ids=TOOLS.keys())
def test_tool_evaluates_at_most_batch_size_rows(tool: Callable) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    features = torch.rand(30, 3, generator=make_generator())
    sizes: list[int] = []
    model.blocks[0].register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
    tool(model, features, features[:, :1])
    assert max(sizes) <= BATCH_SIZE


# A matrix of the risk sets of this many rows would not fit in memory (10**10 values).
NUM_SURVIVAL_ROWS = 100_000


def _outcomes() -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    times = torch.rand(NUM_SURVIVAL_ROWS, generator=generator)
    events = torch.randint(2, (NUM_SURVIVAL_ROWS,), generator=generator)
    return times, events


def test_cox_loss_on_many_rows() -> None:
    times, events = _outcomes()
    prediction = torch.zeros(NUM_SURVIVAL_ROWS, 1, requires_grad=True)
    loss = Cox().loss(prediction, torch.stack([times, events.float()], dim=1)).mean()
    loss.backward()
    assert torch.isfinite(loss)


def test_sample_risk_sets_on_many_rows() -> None:
    times, events = _outcomes()
    rows, _ = sample_risk_sets(torch.zeros(NUM_SURVIVAL_ROWS, 1), times, events)
    assert rows.shape == (2 * int(events.sum()), 2)

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NAM, AdditiveModel
from xainam.tasks import Regression
from xainam.training import fit, train_gaminet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.penalties import BasePenalty

##########################################
#     Tests for train_gaminet with fit     #
##########################################


def test_train_gaminet_finds_the_interaction_and_prunes_a_useless_feature() -> None:
    torch.manual_seed(1)
    generator = make_generator()
    features = torch.rand(3000, 3, generator=generator) * 2 - 1
    truth = features[:, :1] + 2 * features[:, :1] * features[:, 1:2]
    target = truth + 0.1 * torch.randn(3000, 1, generator=generator)
    x, x_val, y, y_val = features[:2000], features[2000:], target[:2000], target[2000:]
    shuffling = make_generator(1)

    def fit_stage(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        fit(
            model,
            as_table(model, x, y),
            penalties=penalties,
            learning_rate=0.02,
            lr_decay=0.9,
            max_epochs=15,
            generator=shuffling,
        )

    # A pair of the useless feature can still refine the main effect of the first feature, which is
    # frozen while the pairs are trained: it lowers the loss by a few percent, hence the tolerance.
    model = train_gaminet(
        lambda pairs: NAM(Schema.numeric(3), Regression(), pairs=pairs, hidden_sizes=(16, 16)),
        as_table(Schema.numeric(x.shape[1]), x, y),
        as_table(Schema.numeric(x.shape[1]), x_val, y_val),
        fit=fit_stage,
        max_pairs=2,
        tolerance=0.1,
    )
    active = [model.terms[i] for i in model.active_terms]
    error = (model.eval()(features).outputs - truth).abs().mean().item()
    assert active == [(0,), (0, 1)]
    assert error < 0.1

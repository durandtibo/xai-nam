from __future__ import annotations

import torch
from coola.equality import objects_are_allclose, objects_are_equal

from xainam.losses import BCEWithLogitsLoss

#######################################
#     Tests for BCEWithLogitsLoss     #
#######################################


def test_bce_with_logits_loss() -> None:
    logits = torch.tensor([[0.0], [2.0]])
    target = torch.tensor([[1.0], [0.0]])
    # (log(2) + log(1 + exp(2))) / 2
    assert objects_are_allclose(BCEWithLogitsLoss()(logits, target), torch.tensor(1.410037624))


def test_bce_with_logits_loss_large_logits_are_finite() -> None:
    loss = BCEWithLogitsLoss()(torch.tensor([[1e4]]), torch.tensor([[0.0]]))
    assert objects_are_allclose(loss, torch.tensor(1e4))


def test_bce_with_logits_loss_compute_residuals() -> None:
    residuals = BCEWithLogitsLoss().compute_residuals(
        torch.zeros(2, 1), torch.tensor([[0.0], [1.0]])
    )
    assert objects_are_equal(residuals, torch.tensor([[-0.5], [0.5]]))

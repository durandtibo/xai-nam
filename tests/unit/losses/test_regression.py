from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from xainam.losses import MSELoss

#############################
#     Tests for MSELoss     #
#############################


def test_mse_loss() -> None:
    prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert objects_are_equal(MSELoss()(prediction, torch.zeros(2, 2)), torch.tensor(7.5))


def test_mse_loss_gradient() -> None:
    prediction = torch.tensor([[2.0]], requires_grad=True)
    MSELoss()(prediction, torch.tensor([[1.0]])).backward()
    assert objects_are_equal(prediction.grad, torch.tensor([[2.0]]))

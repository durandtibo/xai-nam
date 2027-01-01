from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from xainam.utils.loss import weighted_mean_loss

########################################
#     Tests for weighted_mean_loss     #
########################################


def test_weighted_mean_loss_without_weight() -> None:
    assert objects_are_equal(weighted_mean_loss(torch.tensor([1.0, 3.0])), torch.tensor(2.0))


def test_weighted_mean_loss() -> None:
    output = weighted_mean_loss(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 0.5]))
    assert objects_are_equal(output, torch.tensor(2.0))


def test_weighted_mean_loss_uses_the_dtype_of_the_loss() -> None:
    loss = torch.tensor([1.0, 2.0])
    weight = torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert weighted_mean_loss(loss, weight).dtype == torch.float32


def test_weighted_mean_loss_keeps_the_gradient() -> None:
    loss = torch.tensor([1.0, 2.0], requires_grad=True)
    weighted_mean_loss(loss, torch.tensor([4.0, 2.0])).backward()
    assert objects_are_equal(loss.grad, torch.tensor([2.0, 1.0]))

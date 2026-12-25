from __future__ import annotations

import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.penalties import OutputPenalty

###################################
#     Tests for OutputPenalty     #
###################################


def test_output_penalty_value() -> None:
    contributions = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    assert objects_are_equal(OutputPenalty(2.0)(nn.Identity(), contributions), torch.tensor(15.0))


def test_output_penalty_of_zero_contributions() -> None:
    assert objects_are_equal(
        OutputPenalty()(nn.Identity(), torch.zeros(2, 3, 1)), torch.tensor(0.0)
    )


def test_output_penalty_gradient() -> None:
    contributions = torch.ones(1, 2, 1, requires_grad=True)
    OutputPenalty()(nn.Identity(), contributions).backward()
    assert objects_are_equal(contributions.grad, torch.ones(1, 2, 1))

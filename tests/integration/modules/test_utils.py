from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from tests.integration.modules.utils import flatten_output
from xainam.models import AdditiveOutput

####################################
#     Tests for flatten_output     #
####################################


def test_flatten_output_tensor() -> None:
    assert objects_are_equal(flatten_output(torch.ones(2)), (torch.ones(2),))


def test_flatten_output_additive_output() -> None:
    output = AdditiveOutput(torch.ones(2), torch.zeros(2))
    assert objects_are_equal(flatten_output(output), (torch.ones(2), torch.zeros(2)))

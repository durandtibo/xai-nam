from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices

from xainam.data import Schema
from xainam.models import NAM, NBM, AdditiveModel, MultitaskNAM
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Callable

BUILDERS = [
    lambda: NAM(Schema.numeric(3), Regression(2), hidden_sizes=(4,)),
    lambda: MultitaskNAM(Schema.numeric(3), Regression(2), num_subnets=4, hidden_sizes=(4,)),
    lambda: NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)),
    lambda: NAM(Schema.numeric(3), Regression(), pairs=[], hidden_sizes=(4,)),
    lambda: NBM(Schema.numeric(3), Regression(2), num_bases=4, hidden_sizes=(4,)),
    lambda: NBM(Schema.numeric(3), Regression(), pairs="all", num_bases=4, hidden_sizes=(4,)),
    lambda: NBM(Schema.numeric(3), Regression(), pairs=[], num_bases=4, hidden_sizes=(4,)),
]

#####################################
#     Tests for weights     #
#####################################


@pytest.mark.parametrize("build", BUILDERS)
def test_weights_zeroed_give_zero_contributions(
    build: Callable[[], AdditiveModel],
) -> None:
    torch.manual_seed(0)
    model = build().eval()
    with torch.no_grad():
        for parameter, terms in model.weights():
            parameter[terms == 1] = 0
    contributions = model(torch.rand(4, 3)).contributions
    assert (contributions[:, 1] == 0).all()


@pytest.mark.parametrize("build", BUILDERS)
def test_weights_cover_every_term(build: Callable[[], AdditiveModel]) -> None:
    model = build()
    terms = torch.cat([index for _, index in model.weights()])
    assert objects_are_equal(terms.unique(), torch.arange(model.num_terms))


@pytest.mark.parametrize("build", BUILDERS)
def test_weights_rows(build: Callable[[], AdditiveModel]) -> None:
    assert all(len(parameter) == len(index) for parameter, index in build().weights())


def test_weights_of_multitask_nam_group_the_subnetworks() -> None:
    model = MultitaskNAM(Schema.numeric(2), Regression(2), num_subnets=3, hidden_sizes=(4,))
    assert objects_are_equal(model.weights()[0][1], torch.tensor([0, 0, 0, 1, 1, 1]))


@pytest.mark.parametrize("device", get_available_devices())
def test_weights_device(device: str) -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).to(device)
    assert all(index.device == p.device for p, index in model.weights())

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices

from xainam.models import NAM, NBM, AdditiveModel, MultitaskNAM
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Callable

BUILDERS = [
    lambda: NAM(3, Regression(2), hidden_sizes=(4,)),
    lambda: MultitaskNAM(3, Regression(2), num_subnets=4, hidden_sizes=(4,)),
    lambda: NAM(3, Regression(), pairs="all", hidden_sizes=(4,)),
    lambda: NAM(3, Regression(), pairs=[], hidden_sizes=(4,)),
    lambda: NBM(3, Regression(2), num_bases=4, hidden_sizes=(4,)),
    lambda: NBM(3, Regression(), pairs="all", num_bases=4, hidden_sizes=(4,)),
    lambda: NBM(3, Regression(), pairs=[], num_bases=4, hidden_sizes=(4,)),
]

#####################################
#     Tests for term_parameters     #
#####################################


@pytest.mark.parametrize("build", BUILDERS)
def test_term_parameters_zeroed_give_zero_contributions(
    build: Callable[[], AdditiveModel],
) -> None:
    torch.manual_seed(0)
    model = build().eval()
    with torch.no_grad():
        for parameter, terms in model.term_parameters():
            parameter[terms == 1] = 0
    contributions = model(torch.rand(4, 3)).contributions
    assert (contributions[:, 1] == 0).all()


@pytest.mark.parametrize("build", BUILDERS)
def test_term_parameters_cover_every_term(build: Callable[[], AdditiveModel]) -> None:
    model = build()
    terms = torch.cat([index for _, index in model.term_parameters()])
    assert objects_are_equal(terms.unique(), torch.arange(model.num_terms))


@pytest.mark.parametrize("build", BUILDERS)
def test_term_parameters_rows(build: Callable[[], AdditiveModel]) -> None:
    assert all(len(parameter) == len(index) for parameter, index in build().term_parameters())


def test_term_parameters_of_multitask_nam_group_the_subnetworks() -> None:
    model = MultitaskNAM(2, Regression(2), num_subnets=3, hidden_sizes=(4,))
    assert objects_are_equal(model.term_parameters()[0][1], torch.tensor([0, 0, 0, 1, 1, 1]))


@pytest.mark.parametrize("device", get_available_devices())
def test_term_parameters_device(device: str) -> None:
    model = NAM(2, Regression(), hidden_sizes=(4,)).to(device)
    assert all(index.device == p.device for p, index in model.term_parameters())

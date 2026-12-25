from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.models import NBM, BaseAdditiveModel
from xainam.utils.terms import get_term_parameters


class _Terms(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vector = nn.Parameter(torch.tensor([0.0, 3.0]))

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.vector, torch.tensor([0, 1]))]


class _Shared(BaseAdditiveModel):
    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


#########################################
#     Tests for get_term_parameters     #
#########################################


def test_get_term_parameters() -> None:
    model = _Terms()
    groups = get_term_parameters(model)
    assert len(groups) == 1
    assert groups[0][0] is model.vector
    assert objects_are_equal(groups[0][1], torch.tensor([0, 1]))


def test_get_term_parameters_with_missing_values() -> None:
    model = _Terms()
    model.missing_values = nn.Parameter(torch.zeros(2, 1))
    parameter, index = get_term_parameters(model)[1]
    assert parameter is model.missing_values
    assert objects_are_equal(index, torch.tensor([0, 1]))


def test_get_term_parameters_does_not_list_shared_parameters() -> None:
    model = NBM(num_features=2, num_bases=3, hidden_sizes=(4,))
    assert len(get_term_parameters(model)) == 1


def test_get_term_parameters_model_without_term_parameters() -> None:
    with pytest.raises(NotImplementedError, match=r"no parameters specific to each term"):
        get_term_parameters(_Shared(1, [(0,)]))

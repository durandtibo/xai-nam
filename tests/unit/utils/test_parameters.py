from __future__ import annotations

import torch
from torch import nn

from xainam.utils.parameters import HasStructuralParameters, collect_structural_parameters


class _Scaled(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))
        self.scale = nn.Parameter(torch.ones(2))

    def structural_parameters(self) -> list[nn.Parameter]:
        return [self.scale]


#############################################
#     Tests for HasStructuralParameters     #
#############################################


def test_has_structural_parameters_true() -> None:
    assert isinstance(_Scaled(), HasStructuralParameters)


def test_has_structural_parameters_false() -> None:
    assert not isinstance(nn.Linear(2, 2), HasStructuralParameters)


###################################################
#     Tests for collect_structural_parameters     #
###################################################


def test_collect_structural_parameters_of_the_module() -> None:
    module = _Scaled()
    parameters = collect_structural_parameters(module)
    assert len(parameters) == 1
    assert parameters[0] is module.scale


def test_collect_structural_parameters_of_submodules() -> None:
    first, second = _Scaled(), _Scaled()
    parameters = collect_structural_parameters(nn.Sequential(first, second))
    assert len(parameters) == 2
    assert parameters[0] is first.scale
    assert parameters[1] is second.scale


def test_collect_structural_parameters_without_duplicates() -> None:
    first, second = _Scaled(), _Scaled()
    second.scale = first.scale
    assert len(collect_structural_parameters(nn.Sequential(first, second))) == 1


def test_collect_structural_parameters_without_declaration() -> None:
    assert collect_structural_parameters(nn.Linear(2, 2)) == []

from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.shapes import BaseShapeModule, MLPShapeModule


class _Identity(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input


#####################################
#     Tests for BaseShapeModule     #
#####################################


def test_base_shape_module_does_not_handle_missing_values() -> None:
    assert not _Identity(2, 1, 1).handles_missing


def test_base_shape_module_weights_are_all_the_weights() -> None:
    module = _Identity(2, 1, 1)
    module.weight = nn.Parameter(torch.zeros(2))
    [(parameter, _)] = module.weights()
    assert parameter is module.weight


class _Scaled(_Identity):
    def __init__(self) -> None:
        super().__init__(2, 1, 1)
        self.weight = nn.Parameter(torch.zeros(2))
        self.scale = nn.Parameter(torch.ones(2))

    def structural_parameters(self) -> list[nn.Parameter]:
        return [self.scale]


def test_base_shape_module_weights_exclude_structural_parameters() -> None:
    module = _Scaled()
    [(parameter, _)] = module.weights()
    assert parameter is module.weight


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features"])
def test_base_shape_module_stores_sizes(name: str) -> None:
    assert (
        getattr(_Identity(2, 3, 4), name)
        == {"num_terms": 2, "in_features": 3, "out_features": 4}[name]
    )


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features"])
def test_base_shape_module_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_terms": 2, "in_features": 3, "out_features": 4} | {name: 0}
    with pytest.raises(ValueError, match=name):
        _Identity(**kwargs)


def test_base_shape_module_forward_is_abstract() -> None:
    assert BaseShapeModule.__abstractmethods__ == frozenset({"forward"})


def test_base_shape_module_weights_rows() -> None:
    module = _Identity(2, 1, 1)
    module.weight = nn.Parameter(torch.zeros(2))
    [(_, terms)] = module.weights()
    assert objects_are_equal(terms, torch.tensor([0, 1]))


def test_base_shape_module_initialize_does_nothing() -> None:
    module = _Identity(2, 1, 1)
    module.initialize(torch.zeros(3, 2, 1))
    assert module.state_dict() == {}


def test_base_shape_module_roughness_is_zero() -> None:
    module = MLPShapeModule(2, 1, 3, hidden_sizes=(4,))
    assert objects_are_equal(module.roughness(), torch.zeros(2, 3))


class _Unsliceable(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input


def test_base_shape_module_select_is_not_supported() -> None:
    assert _Unsliceable(2, 1, 1).select(torch.tensor([0])) is None


def test_base_shape_module_copy_with_num_terms() -> None:
    module = _Unsliceable(2, 1, 1)
    copied = module._copy_with_num_terms(1)
    assert copied.num_terms == 1
    assert module.num_terms == 2


############################################
#     Tests for BaseShapeModule.config     #
############################################


def test_base_config() -> None:
    assert _Identity(2, 3, 4).config() == {"num_terms": 2, "in_features": 3, "out_features": 4}


def test_base_from_config() -> None:
    module = _Identity.from_config({"num_terms": 2, "in_features": 3, "out_features": 4})
    assert module.num_terms == 2
    assert module.in_features == 3
    assert module.out_features == 4


class _Identity(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input

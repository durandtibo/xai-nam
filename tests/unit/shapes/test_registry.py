from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from coola.registry import AlreadyRegisteredError, KeyNotRegisteredError

from xainam.shapes import (
    BaseShapeModule,
    FourierShapeModule,
    register_shape_module,
    shape_module_from_config,
    shape_module_to_config,
)

if TYPE_CHECKING:
    import torch


class _Unregistered(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input


###########################################
#     Tests for register_shape_module     #
###########################################


def test_register_shape_module_duplicate_name() -> None:
    duplicate = type("FourierShapeModule", (_Unregistered,), {})
    with pytest.raises(AlreadyRegisteredError, match=r"already registered"):
        register_shape_module(duplicate)


############################################
#     Tests for shape_module_to_config     #
############################################


def test_shape_module_to_config() -> None:
    config = shape_module_to_config(
        FourierShapeModule(2, 1, num_frequencies=3, kernel_width=[1.0, 2.0])
    )
    assert config == {
        "type": "FourierShapeModule",
        "num_terms": 2,
        "out_features": 1,
        "num_frequencies": 3,
        "kernel_width": [1.0, 2.0],
    }


def test_shape_module_to_config_unregistered() -> None:
    with pytest.raises(TypeError, match=r"The shape module _Unregistered is not registered"):
        shape_module_to_config(_Unregistered(1, 1, 1))


##############################################
#     Tests for shape_module_from_config     #
##############################################


def test_shape_module_from_config() -> None:
    module = shape_module_from_config(
        shape_module_to_config(FourierShapeModule(3, 2, num_frequencies=4))
    )
    assert isinstance(module, FourierShapeModule)
    assert module.num_terms == 3
    assert module.out_features == 2
    assert module.num_frequencies == 4


def test_shape_module_from_config_unregistered() -> None:
    with pytest.raises(KeyNotRegisteredError, match=r"Missing"):
        shape_module_from_config({"type": "Missing"})

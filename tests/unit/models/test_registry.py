from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from coola.registry import AlreadyRegisteredError, KeyNotRegisteredError

from xainam.models import Block, FeatureTerms, block_from_config, block_to_config, register_block
from xainam.shapes import FourierShapeModule

if TYPE_CHECKING:
    import torch


class _Unregistered(Block):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def _block() -> FeatureTerms:
    return FeatureTerms([(1,)], FourierShapeModule(1, 1, num_frequencies=2))


####################################
#     Tests for register_block     #
####################################


def test_register_block_duplicate_name() -> None:
    duplicate = type("FeatureTerms", (_Unregistered,), {})
    with pytest.raises(AlreadyRegisteredError, match=r"already registered"):
        register_block(duplicate)


#####################################
#     Tests for block_to_config     #
#####################################


def test_block_to_config() -> None:
    config: dict[str, Any] = block_to_config(_block())
    assert config["type"] == "FeatureTerms"
    assert config["terms"] == [[1]]
    assert config["shape_module"]["type"] == "FourierShapeModule"


def test_block_to_config_unregistered() -> None:
    with pytest.raises(TypeError, match=r"The block _Unregistered is not registered"):
        block_to_config(_Unregistered([(0,)]))


def test_block_to_config_same_name_as_a_registered_block() -> None:
    impostor = type("FeatureTerms", (_Unregistered,), {})
    with pytest.raises(TypeError, match=r"is not registered"):
        block_to_config(impostor([(0,)]))


#######################################
#     Tests for block_from_config     #
#######################################


def test_block_from_config() -> None:
    block = block_from_config(block_to_config(_block()))
    assert isinstance(block, FeatureTerms)
    assert block.terms == ((1,),)


def test_block_from_config_does_not_modify_the_config() -> None:
    config = block_to_config(_block())
    block_from_config(config)
    assert config["type"] == "FeatureTerms"


def test_block_from_config_unregistered() -> None:
    with pytest.raises(KeyNotRegisteredError, match=r"Missing"):
        block_from_config({"type": "Missing"})

from __future__ import annotations

from typing import Any, get_type_hints

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import make_generator
from xainam.nn import TransformerBlock


def _make(**kwargs: Any) -> TransformerBlock:
    torch.manual_seed(0)
    return TransformerBlock(4, 2, **kwargs)


def _tokens() -> torch.Tensor:
    return torch.rand(5, 3, 4, generator=make_generator())


######################################
#     Tests for TransformerBlock     #
######################################


def test_transformer_block_output_shapes() -> None:
    tokens, attention = _make()(_tokens(), return_attention=True)
    assert tokens.shape == (5, 3, 4)
    assert attention.shape == (5, 2, 3, 3)


def test_transformer_block_attention_rows_sum_to_one() -> None:
    _, attention = _make()(_tokens(), return_attention=True)
    assert objects_are_allclose(attention.sum(dim=-1), torch.ones(5, 2, 3))


def test_transformer_block_equals_torch_reference() -> None:
    block = _make().eval()
    reference = nn.TransformerEncoderLayer(
        4, 2, dim_feedforward=16, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    ).eval()
    with torch.no_grad():
        reference.norm1.load_state_dict(block.attention_norm.state_dict())
        reference.norm2.load_state_dict(block.feed_forward_norm.state_dict())
        reference.self_attn.in_proj_weight.copy_(block.query_key_value.weight)
        reference.self_attn.in_proj_bias.copy_(block.query_key_value.bias)
        reference.self_attn.out_proj.load_state_dict(block.output.state_dict())
        reference.linear1.load_state_dict(block.feed_forward[0].state_dict())
        reference.linear2.load_state_dict(block.feed_forward[3].state_dict())
    x = _tokens()
    assert objects_are_allclose(block(x), reference(x), atol=1e-6)


def test_transformer_block_tokens_do_not_depend_on_return_attention() -> None:
    block = _make()
    x = _tokens()
    assert objects_are_allclose(block(x), block(x, return_attention=True)[0])


def test_transformer_block_dropout_in_training_mode() -> None:
    block = _make(attention_dropout=0.5, ff_dropout=0.5)
    x = _tokens()
    torch.manual_seed(1)
    first = block(x)
    torch.manual_seed(2)
    assert not torch.allclose(block(x), first)


@pytest.mark.parametrize("device", get_available_devices())
def test_transformer_block_device(device: str) -> None:
    block = _make().to(device)
    assert block(_tokens().to(device)).device == torch.device(device)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((0, 1), {}, ValueError, r"embedding_dim"),
        ((4, 0), {}, ValueError, r"num_heads"),
        ((4, 3), {}, ValueError, r"must divide"),
        ((4.0, 2), {}, TypeError, r"embedding_dim"),
        ((4, 2), {"ff_dim": 0}, ValueError, r"ff_dim"),
        ((4, 2), {"attention_dropout": 1.0}, ValueError, r"attention_dropout"),
        ((4, 2), {"ff_dropout": -0.1}, ValueError, r"ff_dropout"),
    ],
)
def test_transformer_block_invalid_argument(
    args: tuple, kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        TransformerBlock(*args, **kwargs)


@pytest.mark.parametrize("shape", [(5, 4), (5, 3, 3), (2, 5, 3, 4)])
def test_transformer_block_wrong_shape(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make()(torch.zeros(shape))


def test_transformer_block_forward_return_type() -> None:
    hints = get_type_hints(TransformerBlock.forward)
    assert hints["return"] == torch.Tensor | tuple[torch.Tensor, torch.Tensor]

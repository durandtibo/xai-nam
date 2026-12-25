from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import SIZES, make_generator
from xainam.models import NA2M

##########################
#     Tests for NA2M     #
##########################


def test_na2m_terms() -> None:
    assert NA2M(3, hidden_sizes=(4,)).terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


def test_na2m_selected_pairs() -> None:
    model = NA2M(3, pairs=[(2, 0)], hidden_sizes=(4,))
    assert model.pairs == ((2, 0),)
    assert model.terms == ((0,), (1,), (2,), (2, 0))


@pytest.mark.parametrize("pairs", [[], None])
def test_na2m_without_pair(pairs: list | None) -> None:
    model = NA2M(1, pairs=pairs, hidden_sizes=(4,))
    assert model.pair_module is None
    assert model(torch.zeros(2, 1)).contributions.shape == (2, 1, 1)


def test_na2m_pair_index_is_not_saved() -> None:
    assert "pair_index" not in NA2M(3, hidden_sizes=(4,)).state_dict()


def _plain_mlp(model: NA2M, name: str, term: int, in_features: int) -> nn.Sequential:
    r"""Build a plain PyTorch MLP with the weights of one term."""
    params = dict(model.named_parameters())
    first, last = nn.Linear(in_features, 4), nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        first.weight.copy_(params[f"{name}.layers.0.weight"][term].T)
        first.bias.copy_(params[f"{name}.layers.0.bias"][term])
        last.weight.copy_(params[f"{name}.layers.3.weight"][term].T)
    return nn.Sequential(first, nn.ReLU(), last)


def test_na2m_equals_separate_networks() -> None:
    torch.manual_seed(0)
    model = NA2M(3, pairs=[(0, 2), (2, 1)], hidden_sizes=(4,))
    x = torch.rand(6, 3, generator=make_generator()) * 2 - 1
    mains = [_plain_mlp(model, "main_module", i, 1)(x[:, [i]]) for i in range(3)]
    pairs = [
        _plain_mlp(model, "pair_module", 0, 2)(x[:, [0, 2]]),
        _plain_mlp(model, "pair_module", 1, 2)(x[:, [2, 1]]),
    ]
    assert objects_are_allclose(
        model(x).contributions, torch.stack(mains + pairs, dim=1), atol=1e-6
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_na2m_device(device: str) -> None:
    model = NA2M(3, hidden_sizes=(4,)).to(device)
    assert model(torch.zeros(2, 3, device=device)).prediction.device == torch.device(device)


def test_na2m_center_gives_zero_mean_pairs() -> None:
    torch.manual_seed(0)
    model = NA2M(3, hidden_sizes=(4,))
    x = torch.rand(10, 3, generator=make_generator())
    model.center(x)
    assert objects_are_allclose(model(x).contributions.mean(dim=0), torch.zeros(6, 1), atol=1e-6)


def test_na2m_does_not_mutate_the_pairs_argument() -> None:
    pairs = [(0, 1)]
    NA2M(2, pairs=pairs, hidden_sizes=(4,))
    assert objects_are_equal(pairs, [(0, 1)])


def test_na2m_invalid_pair() -> None:
    with pytest.raises(ValueError, match=r"two different features"):
        NA2M(3, pairs=[(1, 1)])


############################################
#     Tests for the dimensions of NA2M     #
############################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_na2m_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = NA2M(num_features, num_outputs, hidden_sizes=(4,)).to(device).train(mode)
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.prediction.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (
        batch_size,
        num_features + num_features * (num_features - 1) // 2,
        num_outputs,
    )
    assert output.prediction.dtype == torch.float32
    assert output.prediction.device == torch.device(device)

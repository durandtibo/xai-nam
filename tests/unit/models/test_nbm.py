from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.models import NB2M, NBM

#########################
#     Tests for NBM     #
#########################


def test_nbm_terms() -> None:
    assert NBM(num_features=3, num_bases=4, hidden_sizes=(4,)).terms == ((0,), (1,), (2,))


def test_nbm_shape_module_options() -> None:
    module = NBM(2, 3, num_bases=5, hidden_sizes=(4,)).shape_module
    assert (module.num_terms, module.out_features, module.num_bases, module.hidden_sizes) == (
        2,
        3,
        5,
        (4,),
    )


def test_nbm_equals_bias_plus_combinations_of_the_shared_bases() -> None:
    torch.manual_seed(0)
    model = NBM(3, num_bases=4, hidden_sizes=(8,)).eval()
    x = torch.rand(6, 3, generator=make_generator())
    shape_module = model.shape_module
    expected = model.bias + sum(
        shape_module.basis(x[:, i : i + 1]) @ shape_module.coefficients[i : i + 1].T
        for i in range(3)
    )
    assert objects_are_allclose(model(x).prediction, expected)


def test_nbm_feature_dropout_in_training_mode() -> None:
    torch.manual_seed(0)
    model = NBM(10, num_bases=4, hidden_sizes=(4,), feature_dropout=0.5)
    contributions = model(torch.rand(20, 10, generator=make_generator())).contributions
    assert (contributions == 0).all(dim=2).any()


def test_nbm_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        NBM(num_features=0)


##########################
#     Tests for NB2M     #
##########################


def test_nb2m_terms() -> None:
    model = NB2M(3, num_bases=4, hidden_sizes=(4,))
    assert model.terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


@pytest.mark.parametrize("pairs", [[], None])
def test_nb2m_without_pair(pairs: list | None) -> None:
    model = NB2M(1, pairs=pairs, num_bases=4, hidden_sizes=(4,))
    assert (model.pair_module, model(torch.zeros(2, 1)).contributions.shape) == (None, (2, 1, 1))


def test_nb2m_pair_is_a_combination_of_the_shared_bivariate_basis() -> None:
    torch.manual_seed(0)
    model = NB2M(3, pairs=[(0, 2), (2, 1)], num_bases=4, hidden_sizes=(8,)).eval()
    x = torch.rand(6, 3, generator=make_generator())
    module = model.pair_module
    assert module is not None
    expected = torch.stack(
        [
            module.basis(x[:, [0, 2]]) @ module.coefficients[0],
            module.basis(x[:, [2, 1]]) @ module.coefficients[1],
        ],
        dim=1,
    ).unsqueeze(-1)
    assert objects_are_allclose(model(x).contributions[:, 3:], expected)


def test_nb2m_pair_index_is_not_saved() -> None:
    assert "pair_index" not in NB2M(3, num_bases=4, hidden_sizes=(4,)).state_dict()


def test_nb2m_invalid_pair() -> None:
    with pytest.raises(ValueError, match=r"two different features"):
        NB2M(3, pairs=[(1, 1)])


###########################################
#     Tests for the dimensions of NBM     #
###########################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_nbm_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        NBM(num_features, num_outputs, num_bases=4, hidden_sizes=(4,), batch_norm=False)
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert (
        output.prediction.shape,
        output.contributions.shape,
        output.prediction.dtype,
        output.prediction.device,
    ) == (
        (batch_size, num_outputs),
        (batch_size, num_features, num_outputs),
        torch.float32,
        torch.device(device),
    )


############################################
#     Tests for the dimensions of NB2M     #
############################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_nb2m_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        NB2M(num_features, num_outputs, num_bases=4, hidden_sizes=(4,), batch_norm=False)
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert (
        output.prediction.shape,
        output.contributions.shape,
        output.prediction.dtype,
        output.prediction.device,
    ) == (
        (batch_size, num_outputs),
        (batch_size, num_features + num_features * (num_features - 1) // 2, num_outputs),
        torch.float32,
        torch.device(device),
    )

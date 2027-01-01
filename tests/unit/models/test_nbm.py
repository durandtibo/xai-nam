from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import NBM
from xainam.shapes import BasisShapeModule
from xainam.tasks import Regression

#########################
#     Tests for NBM     #
#########################


def test_nbm_terms() -> None:
    assert NBM(
        schema=Schema.numeric(3), task=Regression(), num_bases=4, hidden_sizes=(4,)
    ).terms == (
        (0,),
        (1,),
        (2,),
    )


def test_nbm_shape_module_options() -> None:
    module = get_shape_module(
        NBM(Schema.numeric(2), Regression(3), num_bases=5, hidden_sizes=(4,)), BasisShapeModule
    )
    assert module.num_terms == 2
    assert module.out_features == 3
    assert module.num_bases == 5
    assert module.hidden_sizes == (4,)


def test_nbm_equals_bias_plus_combinations_of_the_shared_bases() -> None:
    torch.manual_seed(0)
    model = NBM(Schema.numeric(3), Regression(), num_bases=4, hidden_sizes=(8,)).eval()
    x = torch.rand(6, 3, generator=make_generator())
    shape_module = get_shape_module(model, BasisShapeModule)
    expected = model.bias + sum(
        shape_module.basis(x[:, i : i + 1]) @ shape_module.coefficients[i : i + 1].T
        for i in range(3)
    )
    assert objects_are_allclose(model(x).outputs, expected)


def test_nbm_feature_dropout_in_training_mode() -> None:
    torch.manual_seed(0)
    model = NBM(Schema.numeric(10), Regression(), num_bases=4, hidden_sizes=(4,), term_dropout=0.5)
    contributions = model(torch.rand(20, 10, generator=make_generator())).contributions
    assert (contributions == 0).all(dim=2).any()


def test_nbm_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        NBM(schema=Schema.numeric(0), task=Regression())


####################################
#     Tests for NBM with pairs     #
####################################


def test_nbm_pairs_property() -> None:
    model = NBM(Schema.numeric(3), Regression(), pairs=[(2, 0)], num_bases=4, hidden_sizes=(4,))
    assert model.pairs == ((2, 0),)


def test_nbm_pairs_terms() -> None:
    model = NBM(Schema.numeric(3), Regression(), pairs="all", num_bases=4, hidden_sizes=(4,))
    assert model.terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


@pytest.mark.parametrize("pairs", [(), []])
def test_nbm_pairs_without_pair(pairs: list) -> None:
    model = NBM(Schema.numeric(1), Regression(), pairs=pairs, num_bases=4, hidden_sizes=(4,))
    assert len(model.blocks) == 1
    assert model(torch.zeros(2, 1)).contributions.shape == (2, 1, 1)


def test_nbm_pairs_pair_is_a_combination_of_the_shared_bivariate_basis() -> None:
    torch.manual_seed(0)
    model = NBM(
        Schema.numeric(3), Regression(), pairs=[(0, 2), (2, 1)], num_bases=4, hidden_sizes=(8,)
    ).eval()
    x = torch.rand(6, 3, generator=make_generator())
    basis = model.get_submodule("blocks.1.shape_module.basis")
    coefficients = model.get_parameter("blocks.1.shape_module.coefficients")
    expected = torch.stack(
        [
            basis(x[:, [0, 2]]) @ coefficients[0],
            basis(x[:, [2, 1]]) @ coefficients[1],
        ],
        dim=1,
    ).unsqueeze(-1)
    assert objects_are_allclose(model(x).contributions[:, 3:], expected)


def test_nbm_pairs_pair_index_is_not_saved() -> None:
    assert (
        "pair_index"
        not in NBM(
            Schema.numeric(3), Regression(), pairs="all", num_bases=4, hidden_sizes=(4,)
        ).state_dict()
    )


def test_nbm_pairs_invalid_pair() -> None:
    with pytest.raises(ValueError, match=r"two different features"):
        NBM(Schema.numeric(3), Regression(), pairs=[(1, 1)])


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
        NBM(
            Schema.numeric(num_features),
            Regression(num_outputs),
            num_bases=4,
            hidden_sizes=(4,),
            batch_norm=False,
        )
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, num_features, num_outputs)
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


######################################################
#     Tests for the dimensions of NBM with pairs     #
######################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_nbm_pairs_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        NBM(
            Schema.numeric(num_features),
            Regression(num_outputs),
            pairs="all",
            num_bases=4,
            hidden_sizes=(4,),
            batch_norm=False,
        )
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (
        batch_size,
        num_features + num_features * (num_features - 1) // 2,
        num_outputs,
    )
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)

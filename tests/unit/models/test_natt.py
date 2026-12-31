from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import get_shape_module
from xainam.models import NATT
from xainam.models.natt import _CategoricalTerms
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


def _make(num_outputs: int = 1, **kwargs: Any) -> NATT:
    torch.manual_seed(0)
    kwargs.setdefault("categorical_features", {2: 3, 0: 2})
    return NATT(
        3,
        Regression(num_outputs),
        embedding_dim=4,
        num_layers=2,
        num_heads=2,
        head_hidden_sizes=(4,),
        hidden_sizes=(4,),
        **kwargs,
    ).eval()


##########################
#     Tests for NATT     #
##########################


def test_natt_terms() -> None:
    assert _make().terms == ((1,), (0, 2))


def test_natt_compute_codes() -> None:
    x = torch.tensor([[0.0, 9.0, 2.0], [1.7, 9.0, 3.0], [-0.5, 9.0, float("nan")]])
    assert objects_are_equal(_make().compute_codes(x), torch.tensor([[0, 2], [1, 3], [2, 3]]))


def test_natt_categorical_term_ignores_the_numerical_features() -> None:
    model = _make()
    x = torch.tensor([[1.0, 0.5, 2.0], [1.0, -0.5, 2.0]])
    categorical = model(x).contributions[:, 1]
    assert objects_are_equal(categorical[0], categorical[1])


def test_natt_categories_change_the_categorical_term() -> None:
    model = _make()
    x = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.5, 2.0]])
    categorical = model(x).contributions[:, 1]
    assert not torch.equal(categorical[0], categorical[1])


def test_natt_compute_contributions() -> None:
    model = _make(num_outputs=2)
    x = torch.tensor([[1.0, 0.5, 2.0]])
    cls_token, _ = model.compute_attention(x)
    expected = torch.cat(
        [
            get_shape_module(model, MLPShapeModule)(x[:, [1]].unsqueeze(-1)),
            model.get_submodule("blocks.1.head")(cls_token).unsqueeze(1),
        ],
        dim=1,
    )
    assert objects_are_allclose(model(x).contributions, expected)


def test_natt_without_numerical_features() -> None:
    model = _make(categorical_features={0: 2, 1: 2, 2: 3})
    assert model(torch.zeros(4, 3)).contributions.shape == (4, 1, 1)


def test_natt_categorical_importance_averages_the_cls_attention() -> None:
    model = _make()
    x = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.5, 2.0]])
    tokens = torch.cat(
        [
            model.get_parameter("blocks.1.cls_token").expand(2, 1, -1),
            model.get_submodule("blocks.1.embedding")(
                model.compute_codes(x) + model.get_buffer("blocks.1.table_offsets")
            ),
        ],
        dim=1,
    )
    tokens, first = model.get_submodule("blocks.1.layers.0")(tokens, return_attention=True)
    _, second = model.get_submodule("blocks.1.layers.1")(tokens, return_attention=True)
    expected = (first[:, :, 0, 1:] + second[:, :, 0, 1:]).mean(dim=(0, 1)) / 2
    assert objects_are_allclose(model.categorical_importance(x), expected)


def test_natt_categorical_importance_empty_data() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        _make().categorical_importance(torch.zeros(0, 3))


def test_natt_categorical_importance_restores_the_training_mode() -> None:
    model = _make().train()
    model.categorical_importance(torch.zeros(2, 3))
    assert model.training


def test_natt_weights_are_not_supported() -> None:
    assert _make().weights() == []


@pytest.mark.parametrize(
    ("categorical", "error", "match"),
    [
        ({}, ValueError, r"at least one categorical feature"),
        ({3: 2}, ValueError, r"feature index"),
        ({-1: 2}, ValueError, r"feature index"),
        ({0.0: 2}, TypeError, r"feature index"),
        ({0: 0}, ValueError, r"number of categories"),
    ],
)
def test_natt_invalid_categorical_features(
    categorical: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        NATT(3, Regression(), categorical_features=categorical)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_layers": 0}, r"num_layers"),
        ({"num_heads": 3}, r"must divide"),
        ({"head_hidden_sizes": (0,)}, r"head_hidden_sizes"),
        ({"head_dropout": 1.0}, r"head_dropout"),
    ],
)
def test_natt_invalid_argument(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        NATT(3, Regression(), categorical_features={0: 2}, **kwargs)


#######################################
#     Tests for _CategoricalTerms     #
#######################################


def test_categorical_terms_block() -> None:
    torch.manual_seed(0)
    block = _CategoricalTerms(
        {1: 3, 2: 2},
        2,
        embedding_dim=4,
        num_layers=1,
        num_heads=2,
        attention_dropout=0.0,
        ff_dropout=0.0,
        head_hidden_sizes=(5,),
        head_dropout=0.0,
    )
    x = torch.tensor([[0.0, 2.0, 1.0], [0.0, 5.0, -1.0]])
    assert block.terms == ((1, 2),)
    assert block(x).shape == (2, 1, 2)
    assert objects_are_equal(block.compute_codes(x), torch.tensor([[2, 1], [3, 2]]))
    assert block.compute_attention(x)[1].shape == (2, 2)
    assert block.weights() == []


#############################################
#     Tests for NATT._categorical_block     #
#############################################


def test_categorical_block_is_the_last_block() -> None:
    model = _make()
    assert model._categorical_block() is model.blocks[1]


def test_categorical_block_without_numerical_feature() -> None:
    model = NATT(
        1, Regression(), categorical_features={0: 3}, num_layers=1, embedding_dim=4, num_heads=2
    )
    assert isinstance(model._categorical_block(), _CategoricalTerms)


def test_natt_missing_values_only_for_the_numerical_terms() -> None:
    model = NATT(
        3, Regression(), categorical_features={1: 2, 2: 2}, embedding_dim=4, missing_values=True
    )
    assert model.missing_values is not None
    assert model.missing_values.shape == (1, 1)


def test_natt_missing_category_is_the_unknown_category() -> None:
    torch.manual_seed(0)
    model = NATT(
        2, Regression(), categorical_features={0: 2, 1: 2}, embedding_dim=4, missing_values=True
    ).eval()
    # 2 is out of range, so it is the unknown category.
    assert objects_are_equal(
        model(
            torch.tensor([[float("nan"), 1.0]]), missing=torch.tensor([[True, False]])
        ).contributions,
        model(torch.tensor([[2.0, 1.0]])).contributions,
    )


def test_categorical_terms_structural_parameters() -> None:
    block = _make()._categorical_block()
    parameters = block.structural_parameters()
    assert len(parameters) == 1
    assert parameters[0] is block.cls_token


def test_natt_load_state_dict_with_other_cardinalities() -> None:
    source = NATT(3, Regression(), categorical_features={1: 3, 2: 5}, embedding_dim=4)
    target = NATT(3, Regression(), categorical_features={1: 5, 2: 3}, embedding_dim=4)
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.load_state_dict(source.state_dict())
    assert objects_are_equal(target._categorical_block().cardinalities, torch.tensor([5, 3]))


def test_natt_copy_terms_with_other_cardinalities() -> None:
    source = NATT(3, Regression(), categorical_features={1: 3, 2: 5}, embedding_dim=4)
    target = NATT(3, Regression(), categorical_features={1: 5, 2: 3}, embedding_dim=4)
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.copy_terms(source)


#################################################
#     Tests for the masks of missing values     #
#################################################


def _categorical_data() -> tuple[NATT, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    model = NATT(2, Regression(), categorical_features={1: 3}, embedding_dim=4).eval()
    x = torch.tensor([[0.5, 0.0], [0.2, torch.nan], [0.1, 2.0]])
    return model, x, torch.isnan(x)


def test_natt_compute_attention_with_mask() -> None:
    model, x, missing = _categorical_data()
    # 3 is out of range, so it is the unknown category, as a missing value.
    assert objects_are_allclose(
        model.compute_attention(x, missing=missing),
        model.compute_attention(torch.nan_to_num(x, nan=3.0)),
    )


def test_natt_compute_attention_incorrect_mask() -> None:
    model, x, _ = _categorical_data()
    with pytest.raises(ValueError, match=r"missing.shape"):
        model.compute_attention(x, missing=torch.zeros(3, 1, dtype=torch.bool))


def test_natt_categorical_importance_with_mask() -> None:
    model, x, missing = _categorical_data()
    assert objects_are_allclose(
        model.categorical_importance(x, batch_size=2, missing=missing),
        model.categorical_importance(torch.nan_to_num(x, nan=3.0)),
    )


def test_natt_categorical_importance_mask_not_matching() -> None:
    model, x, _ = _categorical_data()
    with pytest.raises(ValueError, match=r"not marked as missing"):
        model.categorical_importance(x, missing=torch.zeros(3, 2, dtype=torch.bool))


def test_natt_does_not_scale_the_categorical_features() -> None:
    model = NATT(2, Regression(), categorical_features={1: 4}, embedding_dim=4)
    assert model.scaler.features == (0,)


def _attention_input() -> torch.Tensor:
    return torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.5, 2.0]])


@pytest.mark.parametrize("index", [0, 1])
def test_natt_compute_attention_ignores_the_training_mode(index: int) -> None:
    model = _make(attention_dropout=0.5, ff_dropout=0.5)
    expected = model.compute_attention(_attention_input())[index]
    assert objects_are_equal(model.train().compute_attention(_attention_input())[index], expected)


def test_natt_compute_attention_restores_the_training_mode() -> None:
    model = _make().train()
    model.compute_attention(_attention_input())
    assert all(module.training for module in model.modules())


@pytest.mark.parametrize("index", [0, 1])
def test_natt_compute_attention_records_no_gradient(index: int) -> None:
    assert not _make().compute_attention(_attention_input())[index].requires_grad


##############################################
#     Tests for _CategoricalTerms.config     #
##############################################


def test_categoricalterms_config() -> None:
    assert _CategoricalTerms(
        {1: 3},
        1,
        embedding_dim=4,
        num_layers=1,
        num_heads=2,
        attention_dropout=0.0,
        ff_dropout=0.0,
        head_hidden_sizes=(4,),
        head_dropout=0.0,
    ).config() == {
        "categorical": [[1, 3]],
        "num_outputs": 1,
        "embedding_dim": 4,
        "num_layers": 1,
        "num_heads": 2,
        "attention_dropout": 0.0,
        "ff_dropout": 0.0,
        "head_hidden_sizes": [4],
        "head_dropout": 0.0,
    }


def test_categoricalterms_from_config() -> None:
    config = _CategoricalTerms(
        {1: 3},
        1,
        embedding_dim=4,
        num_layers=1,
        num_heads=2,
        attention_dropout=0.0,
        ff_dropout=0.0,
        head_hidden_sizes=(4,),
        head_dropout=0.0,
    ).config()
    assert _CategoricalTerms.from_config(config).config() == config

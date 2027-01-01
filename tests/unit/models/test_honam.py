from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import HONAM
from xainam.models.honam import _HONAMTerms
from xainam.tasks import Regression


def _make(num_outputs: int = 1, **kwargs: Any) -> HONAM:
    torch.manual_seed(0)
    kwargs.setdefault("order", 3)
    return HONAM(
        Schema.numeric(4), Regression(num_outputs), embedding_dim=3, hidden_sizes=(5,), **kwargs
    ).double()


def _x() -> torch.Tensor:
    return torch.rand(6, 4, generator=make_generator(), dtype=torch.double) * 2 - 1


###########################
#     Tests for HONAM     #
###########################


def test_honam_terms() -> None:
    assert _make(order=2).terms == (
        (0,),
        (1,),
        (2,),
        (3,),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    )


@pytest.mark.parametrize(("order", "count"), [(1, 4), (2, 10), (3, 14), (4, 15)])
def test_honam_num_terms(order: int, count: int) -> None:
    assert _make(order=order).num_terms == count


def test_honam_compute_embeddings_shape() -> None:
    assert _make().compute_embeddings(_x()).shape == (6, 4, 3)


def test_honam_contribution_of_a_term_is_the_product_of_the_embeddings() -> None:
    model = _make(num_outputs=2)
    x = _x()
    z = model.compute_embeddings(x)
    term = model.terms.index((0, 2, 3))
    expected = (z[:, 0] * z[:, 2] * z[:, 3]) @ model.get_parameter("blocks.0.order_weight")[2]
    assert objects_are_allclose(model(x).contributions[:, term], expected)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_honam_prediction_equals_the_recursion_of_the_paper(order: int) -> None:
    model = _make(num_outputs=2, order=order)
    x = _x()
    z = model.compute_embeddings(x)
    # Newton's identities: the recursion of equations 9 to 11.
    powers = [z.pow(i).sum(dim=1) for i in range(1, order + 1)]
    interactions = [torch.ones_like(powers[0])]
    for t in range(1, order + 1):
        total = sum((-1) ** (i + 1) * powers[i - 1] * interactions[t - i] for i in range(1, t + 1))
        interactions.append(total / t)
    expected = model.bias + sum(
        g @ weight
        for g, weight in zip(
            interactions[1:], model.get_parameter("blocks.0.order_weight"), strict=True
        )
    )
    assert objects_are_allclose(model(x).outputs, expected)


def test_honam_weights_are_not_supported() -> None:
    assert _make().weights() == []


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"order": 0}, ValueError, r"order"),
        ({"order": 5}, ValueError, r"num_features"),
        ({"order": 2.0}, TypeError, r"order"),
        ({"embedding_dim": 0}, ValueError, r"embedding_dim"),
        ({"activation": "tanh"}, ValueError, r"activation"),
    ],
)
def test_honam_invalid_argument(kwargs: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        HONAM(Schema.numeric(4), Regression(), **kwargs)


def test_honam_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make().compute_embeddings(torch.zeros(2, 3))


#################################
#     Tests for _HONAMTerms     #
#################################


def test_honam_terms_block() -> None:
    torch.manual_seed(0)
    block = _HONAMTerms(
        3, 2, order=2, embedding_dim=4, hidden_sizes=(5,), activation="relu", dropout=0.0
    )
    assert block.terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
    assert block(torch.zeros(5, 3)).shape == (5, 6, 2)
    assert block.compute_embeddings(torch.zeros(5, 3)).shape == (5, 3, 4)
    assert block.weights() == []


def test_honam_compute_embeddings_scales_the_input() -> None:
    torch.manual_seed(0)
    model = HONAM(Schema.numeric(2), Regression())
    expected = model.compute_embeddings(torch.ones(1, 2))
    model.initialize(as_table(model, torch.tensor([[0.0, 0.0], [10.0, 10.0]])))
    assert objects_are_allclose(model.compute_embeddings(torch.full((1, 2), 10.0)), expected)


########################################
#     Tests for _HONAMTerms.config     #
########################################


def test_honamterms_config() -> None:
    assert _HONAMTerms(
        3, 1, order=2, embedding_dim=2, hidden_sizes=(4,), activation="relu", dropout=0.0
    ).config() == {
        "num_features": 3,
        "num_outputs": 1,
        "order": 2,
        "embedding_dim": 2,
        "hidden_sizes": [4],
        "activation": "relu",
        "dropout": 0.0,
    }


def test_honamterms_from_config() -> None:
    config = _HONAMTerms(
        3, 1, order=2, embedding_dim=2, hidden_sizes=(4,), activation="relu", dropout=0.0
    ).config()
    assert _HONAMTerms.from_config(config).config() == config

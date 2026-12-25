from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import make_generator
from xainam.models import NBM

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

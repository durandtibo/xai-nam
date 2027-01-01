from __future__ import annotations

import torch
from coola.equality import objects_are_allclose, objects_are_equal
from hypothesis import given, settings, strategies as st

from tests.helpers import as_table
from xainam.data import Schema
from xainam.models import NAM
from xainam.tasks import Regression

sizes = st.integers(min_value=1, max_value=5)
seeds = st.integers(min_value=0, max_value=2**31 - 1)


def _build(num_features: int, num_outputs: int, batch_size: int, seed: int) -> tuple:
    torch.manual_seed(seed)
    model = NAM(Schema.numeric(num_features), Regression(num_outputs), hidden_sizes=(4,)).eval()
    return model, torch.randn(batch_size, num_features)


#########################################
#     Properties of additive models     #
#########################################


@settings(max_examples=25)
@given(num_features=sizes, num_outputs=sizes, batch_size=sizes, seed=seeds)
def test_prediction_is_bias_plus_contributions(
    num_features: int, num_outputs: int, batch_size: int, seed: int
) -> None:
    model, x = _build(num_features, num_outputs, batch_size, seed)
    output = model(x)
    assert objects_are_allclose(
        output.outputs, model.bias + output.contributions.sum(dim=1), atol=1e-5
    )


@settings(max_examples=25)
@given(num_features=sizes, batch_size=sizes, seed=seeds)
def test_a_feature_only_changes_its_term(num_features: int, batch_size: int, seed: int) -> None:
    model, x = _build(num_features, 1, batch_size, seed)
    changed = x.clone()
    changed[:, 0] += 1.0
    assert objects_are_equal(model(changed).contributions[:, 1:], model(x).contributions[:, 1:])


@settings(max_examples=25)
@given(num_features=sizes, num_outputs=sizes, batch_size=sizes, seed=seeds)
def test_switching_off_every_term_keeps_the_mean_prediction(
    num_features: int, num_outputs: int, batch_size: int, seed: int
) -> None:
    model, x = _build(num_features, num_outputs, batch_size, seed)
    before = model(x).outputs.detach().mean(dim=0)
    model.switch_off(range(model.num_terms), as_table(model, x))
    assert objects_are_allclose(model(x).outputs.detach().mean(dim=0), before, atol=1e-4)

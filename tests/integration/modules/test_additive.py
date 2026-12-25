from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.explain import purify
from xainam.models import BaseAdditiveModel
from xainam.training import Ensemble

#################################################
#     Tests for the contracts of the models     #
#################################################


def _build(case: ModuleCase) -> BaseAdditiveModel | Ensemble:
    torch.manual_seed(0)
    model = case.build()
    assert isinstance(model, BaseAdditiveModel | Ensemble)
    return model.eval()


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_prediction_is_bias_plus_sum_of_contributions(case: ModuleCase) -> None:
    model = _build(case)
    output = model(case.make_input())
    assert objects_are_allclose(
        output.prediction, model.intercept + output.contributions.sum(dim=1)
    )


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_changing_a_feature_only_changes_its_terms(case: ModuleCase) -> None:
    model = _build(case)
    x = case.make_input()
    changed = x.clone()
    changed[:, 0] = -changed[:, 0]
    unchanged = [i for i, term in enumerate(model.terms) if 0 not in term]
    assert objects_are_equal(
        model(changed).contributions[:, unchanged], model(x).contributions[:, unchanged]
    )


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_output_of_a_row_does_not_depend_on_the_batch(case: ModuleCase) -> None:
    model = _build(case)
    x = case.make_input()
    assert objects_are_allclose(model(x[1:2]).prediction, model(x).prediction[1:2], atol=1e-6)


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_centering_keeps_the_predictions(case: ModuleCase) -> None:
    model = _build(case)
    x = case.make_input()
    before = model(x).prediction.detach()
    model.center(x)
    assert objects_are_allclose(model(x).prediction.detach(), before, atol=1e-5)


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_centering_gives_zero_mean_terms(case: ModuleCase) -> None:
    model = _build(case)
    x = case.make_input()
    model.center(x)
    mean = model(x).contributions.mean(dim=0)
    assert objects_are_allclose(mean, torch.zeros_like(mean), atol=1e-5)


def _make_levels(num_features: int) -> torch.Tensor:
    r"""Create features with four distinct values, so each value has its
    own bin."""
    return torch.randint(0, 4, (64, num_features), generator=make_generator()) / 2 - 0.75


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_purification_keeps_the_predictions(case: ModuleCase) -> None:
    model = _build(case)
    x = _make_levels(case.shape[1])
    assert objects_are_allclose(
        purify(model, x)(x).prediction, model(x).prediction.detach(), atol=1e-5
    )


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_purification_gives_zero_marginal_means(case: ModuleCase) -> None:
    model = _build(case)
    x = _make_levels(case.shape[1])
    purified = purify(model, x)
    contributions = purified(x).contributions
    means = [
        contributions[x[:, feature] == value, i].mean(dim=0)
        for i, term in enumerate(purified.terms)
        if len(term) == 2
        for feature in term
        for value in x[:, feature].unique()
    ]
    stacked = torch.stack(means) if means else torch.zeros(1)
    assert objects_are_allclose(stacked, torch.zeros_like(stacked), atol=1e-5)

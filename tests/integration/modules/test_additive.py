from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import as_table, build_nullable, get_shape_module, make_codes, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import Schema
from xainam.explain import local_contributions, purify, shape_curves, shape_surfaces
from xainam.models import AdditiveModel, DNAMite
from xainam.penalties import (
    BasePenalty,
    GaussianPriorPenalty,
    GroupLassoPenalty,
    WeightDecayPenalty,
)
from xainam.shapes import BinnedShapeModule
from xainam.tasks import Regression
from xainam.utils.parameters import collect_structural_parameters

#################################################
#     Tests for the contracts of the models     #
#################################################


DEVICES = get_available_devices()


def _build(case: ModuleCase, device: str = "cpu", **kwargs: bool) -> AdditiveModel:
    torch.manual_seed(0)
    model = case.build(**kwargs)
    assert isinstance(model, AdditiveModel)
    return model.to(device).eval()


def _build_with_nan_support(case: ModuleCase, device: str = "cpu") -> AdditiveModel:
    r"""Build a model whose features are all nullable."""
    torch.manual_seed(0)
    return build_nullable(case).to(device).eval()


@torch.no_grad()
def _fill_missing_values(model: AdditiveModel, value: float) -> None:
    r"""Set the learned contributions of the missing values, if the
    model has some."""
    if model.missing_effects is not None:
        model.missing_effects.fill_(value)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_prediction_is_bias_plus_sum_of_contributions(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    output = model(case.make_input().to(device))
    assert objects_are_allclose(output.outputs, model.intercept + output.contributions.sum(dim=1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_changing_a_feature_only_changes_its_terms(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    changed = x.clone()
    changed[:, 0] = -changed[:, 0]
    unchanged = [i for i, term in enumerate(model.terms) if 0 not in term]
    assert objects_are_equal(
        model(changed).contributions[:, unchanged], model(x).contributions[:, unchanged]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_output_of_a_row_does_not_depend_on_the_batch(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    assert objects_are_allclose(model(x[1:2]).outputs, model(x).outputs[1:2], atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_local_contributions_keep_the_predictions(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    output = local_contributions(model, as_table(model, x), as_table(model, x))
    assert objects_are_allclose(output.prediction, model(x).outputs.detach())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_local_contributions_add_up_from_the_baseline(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    output = local_contributions(model, as_table(model, x), as_table(model, x))
    total = output.baseline + output.contributions.sum(dim=1)
    assert objects_are_allclose(total, output.prediction, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_local_contributions_have_a_zero_mean(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    mean = local_contributions(model, as_table(model, x), as_table(model, x)).contributions.mean(
        dim=0
    )
    assert objects_are_allclose(mean, torch.zeros_like(mean), atol=1e-5)


# These models share parameters between their terms.
_TERM_PARAMETER_CASES = [
    case for case in MODEL_CASES if not case.name.startswith(("HONAM", "NATT", "NODEGAM", "SPAM"))
]

# An ensemble handles the missing values in its members, not with its own parameters.
_MISSING_VALUE_CASES = [case for case in MODEL_CASES if not case.name.startswith("Ensemble")]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _TERM_PARAMETER_CASES, ids=repr)
def test_weights_only_change_their_term(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    assert isinstance(model, AdditiveModel)
    x = case.make_input().to(device)
    with torch.no_grad():
        before = model(x).contributions.clone()
        for parameter, terms in model.weights():
            parameter[terms == 0] += 0.25
        after = model(x).contributions
    assert not torch.equal(after[:, 0], before[:, 0])
    assert objects_are_equal(after[:, 1:], before[:, 1:])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_weight_decay_ignores_structural_parameters(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    WeightDecayPenalty()(model, model(x).contributions.detach()).backward()
    assert all(p.grad is None for p in collect_structural_parameters(model))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _TERM_PARAMETER_CASES, ids=repr)
def test_weights_are_not_structural(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    assert isinstance(model, AdditiveModel)
    structural = {id(p) for p in collect_structural_parameters(model)}
    assert not structural & {id(p) for p, _ in model.weights()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _TERM_PARAMETER_CASES, ids=repr)
def test_zero_weights_switch_the_terms_off(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    assert isinstance(model, AdditiveModel)
    with torch.no_grad():
        for parameter, _ in model.weights():
            parameter.zero_()
        contributions = model(case.make_input().to(device)).contributions
    # A term without effect is constant: an evidential task applies ``softplus`` to each term.
    assert objects_are_equal(contributions, contributions[:1].expand_as(contributions))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "penalty",
    [
        GroupLassoPenalty(10.0),
        GroupLassoPenalty(10.0, method="proximal"),
        GaussianPriorPenalty(1.0),
    ],
    ids=["group_lasso", "proximal", "gaussian_prior"],
)
@pytest.mark.parametrize("case", _TERM_PARAMETER_CASES, ids=repr)
def test_term_penalties_ignore_structural_parameters(
    case: ModuleCase, penalty: BasePenalty, device: str
) -> None:
    model = _build(case, device)
    x = case.make_input().to(device)
    before = [p.detach().clone() for p in collect_structural_parameters(model)]
    value = penalty(model, model(x).contributions.detach())
    if value.requires_grad:
        value.backward()
    if isinstance(penalty, GroupLassoPenalty):
        penalty.proximal_step(model, step_size=1.0)
    structural = collect_structural_parameters(model)
    assert all(p.grad is None for p in structural)
    assert objects_are_equal([p.detach() for p in structural], before)


def _make_input_with_missing_values(case: ModuleCase) -> torch.Tensor:
    x = case.make_input()
    x[::2, 0] = torch.nan
    x[1::3, -1] = torch.nan
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _MISSING_VALUE_CASES, ids=repr)
def test_missing_values_give_finite_gradients(case: ModuleCase, device: str) -> None:
    model = _build_with_nan_support(case, device)
    assert isinstance(model, AdditiveModel)
    x = _make_input_with_missing_values(case).to(device)
    prediction = model.train()(x).outputs
    prediction.sum().backward()
    assert torch.isfinite(prediction).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _MISSING_VALUE_CASES, ids=repr)
def test_switch_off_with_missing_values_gives_a_constant(case: ModuleCase, device: str) -> None:
    model = _build_with_nan_support(case, device)
    assert isinstance(model, AdditiveModel)
    _fill_missing_values(model, 0.5)
    x = _make_input_with_missing_values(case).to(device)
    model.switch_off([0], as_table(model, x))
    contributions = model(x).contributions[:, 0]
    assert objects_are_equal(contributions, contributions[:1].expand_as(contributions))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_every_way_gives_the_contributions_of_forward(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    assert isinstance(model, AdditiveModel)
    x = case.make_input().to(device)
    model.switch_off([0], as_table(model, x))
    expected = model(x).contributions.detach()
    local = local_contributions(model, as_table(model, x), as_table(model, x))
    means = model.compute_mean_contributions(as_table(model, x))
    assert objects_are_allclose(means, expected.mean(dim=0), atol=1e-5)
    assert objects_are_allclose(local.contributions, expected - expected.mean(dim=0), atol=1e-5)


def _make_levels(num_features: int) -> torch.Tensor:
    r"""Create features with four distinct values, so each value has its
    own bin."""
    return torch.randint(0, 4, (64, num_features), generator=make_generator()) / 2 - 0.75


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_purification_keeps_the_predictions(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = make_codes(model, _make_levels(case.shape[1])).to(device)
    assert objects_are_allclose(
        purify(model, as_table(model, x))(x).outputs, model(x).outputs.detach(), atol=1e-5
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_purification_gives_zero_marginal_means(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    x = make_codes(model, _make_levels(case.shape[1])).to(device)
    purified = purify(model, as_table(model, x))
    contributions = purified(x).contributions
    means = [
        contributions[x[:, feature] == value, i].mean(dim=0)
        for i, term in enumerate(purified.terms)
        if len(term) == 2
        for feature in term
        for value in x[:, feature].unique()
    ]
    stacked = torch.stack(means) if means else torch.zeros(1, device=device)
    assert objects_are_allclose(stacked, torch.zeros_like(stacked), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", _MISSING_VALUE_CASES, ids=repr)
def test_purified_terms_only_depend_on_their_features_with_missing_values(
    case: ModuleCase, device: str
) -> None:
    model = _build_with_nan_support(case, device)
    assert isinstance(model, AdditiveModel)
    x = make_codes(model, _make_levels(case.shape[1])).to(device)
    purified = purify(model, as_table(model, x))
    changed = x.clone()
    changed[:, 0] = torch.nan
    before = purified(x).contributions
    after = purified(changed).contributions
    others = [i for i, term in enumerate(purified.terms) if 0 not in term]
    assert objects_are_allclose(after[:, others], before[:, others], atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialize_then_forward(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    features = case.make_input().to(device)
    model.initialize(as_table(model, features))
    assert torch.isfinite(model(features).outputs).all()


# Regression test: the missing values had to be enabled after the construction, so a
# state_dict could not be loaded into a new model.
@pytest.mark.parametrize("case", _MISSING_VALUE_CASES, ids=repr)
def test_missing_values_state_dict_loads_into_a_new_model(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    loaded = _build_with_nan_support(case)
    loaded.load_state_dict(model.state_dict())
    x = _make_input_with_missing_values(case)
    assert objects_are_equal(loaded(x).outputs, model(x).outputs)


# Regression test: without its data-dependent initialization, DNAMite put all the values above
# 1 in the same bin, and a generic training loop could not call it.
def test_initialize_gives_distinct_values_distinct_bins() -> None:
    model = DNAMite(schema=Schema.numeric(1), task=Regression())
    features = torch.tensor([[2.0], [3.0], [4.0]])
    model.initialize(as_table(model, features))
    assert (
        get_shape_module(model, BinnedShapeModule)
        .compute_bins(model.scaler.scale(features).unsqueeze(-1))
        .unique()
        .numel()
        == 3
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_every_main_effect_and_pair_can_be_evaluated(case: ModuleCase, device: str) -> None:
    model = _build(case, device)
    data = case.make_input().to(device)
    curves = shape_curves(model, as_table(model, data), num_points=3)
    surfaces = shape_surfaces(model, as_table(model, data), num_points=3)
    assert len(curves) + len(surfaces) == sum(len(term) <= 2 for term in model.terms)
    assert all(torch.isfinite(curve.y).all() for curve in curves)
    assert all(torch.isfinite(surface.z).all() for surface in surfaces)


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_weight_decay_leaves_normalizations_and_tokens_alone(case: ModuleCase) -> None:
    model = _build(case)
    WeightDecayPenalty()(model, model(case.make_input()).contributions.detach()).backward()
    normalizations = [
        p
        for module in model.modules()
        if isinstance(module, nn.BatchNorm1d | nn.LayerNorm)
        for p in module.parameters(recurse=False)
    ]
    tokens = [p for name, p in model.named_parameters() if name.endswith("cls_token")]
    assert all(p.grad is None for p in normalizations + tokens)


@pytest.mark.parametrize("case", _MISSING_VALUE_CASES, ids=repr)
def test_missing_effects_of_the_curves(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    data = case.make_input()
    row = torch.full_like(data[:1], float("nan"))
    expected = model(row).contributions[0] - model.compute_mean_contributions(as_table(model, data))
    curves = shape_curves(model, as_table(model, data), num_points=3)
    assert objects_are_allclose(
        [curve.missing_effect for curve in curves],
        [expected[i] for i, term in enumerate(model.terms) if len(term) == 1],
        atol=1e-5,
    )

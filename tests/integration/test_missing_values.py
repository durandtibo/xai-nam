from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import categorical_schema, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import MinMaxScaler, Schema, TabularData
from xainam.models import NAM, NATT, AdditiveModel
from xainam.tasks import Regression
from xainam.training import fit

##########################################
#     Tests for the missing values       #
##########################################


def test_nam_learns_the_effect_of_informative_missingness() -> None:
    torch.manual_seed(0)
    x = torch.rand(256, 1, generator=make_generator()) * 2 - 1
    missing = torch.rand(256, 1, generator=make_generator(1)) < 0.3
    target = torch.where(missing, 2.0, x)
    features = torch.where(missing, torch.nan, x)
    model = NAM(
        schema=Schema.numeric(1), task=Regression(), hidden_sizes=(16,), missing_values=True
    )
    loss = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        optimizer.zero_grad()
        loss(model(features, missing=missing).outputs, target).backward()
        optimizer.step()
    with torch.no_grad():
        assert loss(model(features, missing=missing).outputs, target) < 0.01


def _make_model_and_input() -> tuple[NAM, torch.Tensor]:
    r"""Create a model that handles missing values, and an input with a
    missing value."""
    torch.manual_seed(0)
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,), missing_values=True)
    x = torch.rand(5, 3, generator=make_generator())
    x[1, 0] = torch.nan
    return model.eval(), x


def test_export_with_missing_values() -> None:
    model, x = _make_model_and_input()
    exported = torch.export.export(model, (x,), {"missing": x.isnan()}).module()
    assert objects_are_allclose(
        exported(x, missing=x.isnan()).outputs, model(x, missing=x.isnan()).outputs
    )


def test_compile_with_missing_values() -> None:
    model, x = _make_model_and_input()
    compiled = torch.compile(model, backend="aot_eager")
    assert objects_are_allclose(
        compiled(x, missing=x.isnan()).outputs, model(x, missing=x.isnan()).outputs
    )


def _build_with_nan_support(case: ModuleCase) -> AdditiveModel:
    torch.manual_seed(0)
    model = case.build() if case.name.startswith("DNAMite") else case.build(missing_values=True)
    assert isinstance(model, AdditiveModel)
    return model.eval()


def _features(case: ModuleCase) -> torch.Tensor:
    r"""Create features where the second to last feature is missing."""
    x = torch.rand(8, case.shape[1], generator=make_generator())
    # The categorical features of NATT are the last ones, so one of them is missing.
    x[:, -2] = torch.nan
    return x


_NAN_CASES = [case for case in MODEL_CASES if case.name != "Ensemble"]


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_observed_feature_only_acts_on_a_term_that_handles_nan(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    column = case.shape[1] - 2
    x = _features(case)
    changed = x + 0.37
    if case.name.startswith("NATT"):
        changed[:, -1] = (x[:, -1] + 1).remainder(2)
    with torch.no_grad():
        difference = (
            model(changed, missing=changed.isnan()).contributions
            != model(x, missing=x.isnan()).contributions
        )
    affected = difference.any(dim=2).any(dim=0)
    for index, term in enumerate(model.terms):
        if column in term and not model.handled_terms[index]:
            assert not affected[index]


def test_natt_observed_category_acts_with_a_missing_one() -> None:
    torch.manual_seed(0)
    model = NATT(categorical_schema(2, {0: 3, 1: 3}), Regression(), missing_values=True).eval()
    x = torch.tensor([[torch.nan, 0.0], [torch.nan, 1.0]])
    with torch.no_grad():
        prediction = model(x).outputs
    assert not torch.equal(prediction[0], prediction[1])


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_weights_get_a_gradient(case: ModuleCase) -> None:
    model = _build_with_nan_support(case).train()
    x = torch.rand(64, case.shape[1], generator=make_generator())
    x[torch.rand(x.shape, generator=make_generator(1)) < 0.3] = torch.nan
    model(x, missing=x.isnan()).outputs.square().sum().backward()
    for parameter, _ in model.weights():
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_unmasked_nan_gives_nan_in_the_terms_of_its_feature(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    x = _features(case)
    with torch.no_grad():
        contributions = model(x).contributions
    column = case.shape[1] - 2
    uses_column = torch.tensor([column in term for term in model.terms])
    assert objects_are_equal(contributions.isnan().all(dim=2).all(dim=0), uses_column)


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_mask_gives_finite_predictions(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    x = _features(case)
    with torch.no_grad():
        assert torch.isfinite(model(x, missing=x.isnan()).outputs).all()


def _masked_input() -> tuple[NAM, torch.Tensor, torch.Tensor]:
    r"""Create a model that handles missing values, an input and its
    mask."""
    model, x = _make_model_and_input()
    missing = torch.isnan(x)
    return model, torch.nan_to_num(x), missing


def test_export_with_mask() -> None:
    model, x, missing = _masked_input()
    exported = torch.export.export(model, (x,), {"missing": missing}).module()
    assert objects_are_allclose(
        exported(x, missing=missing).outputs, model(x, missing=missing).outputs
    )


def test_compile_with_mask() -> None:
    model, x, missing = _masked_input()
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    assert objects_are_allclose(
        compiled(x, missing=missing).outputs, model(x, missing=missing).outputs
    )


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_initialize_with_a_mask_ignores_the_masked_values(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    x = torch.rand(64, case.shape[1], generator=make_generator())
    missing = torch.rand(x.shape, generator=make_generator(1)) < 0.3
    x = torch.where(missing, torch.nan, x)
    model.initialize(x, missing=missing, generator=make_generator())
    with torch.no_grad():
        assert torch.isfinite(model(x, missing=missing).outputs).all()


def test_fit_from_a_tabular_data_with_missing_values() -> None:
    torch.manual_seed(0)
    features = torch.rand(64, 2, generator=make_generator())
    missing = torch.rand(features.shape, generator=make_generator(1)) < 0.3
    data = TabularData(
        features=torch.where(missing, torch.nan, features),
        target=features.sum(dim=1, keepdim=True),
        feature_names=("a", "b"),
        target_names=("y",),
        missing=missing,
    )
    scaler = MinMaxScaler(2).fit(data.features, missing=data.missing)
    scaled = scaler(data.features)
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(8,), missing_values=True)
    model.initialize(scaled, missing=data.missing)
    history = fit(
        model,
        scaled,
        data.target,
        missing=data.missing,
        max_epochs=20,
        learning_rate=0.02,
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]

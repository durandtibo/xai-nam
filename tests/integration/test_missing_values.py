from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import as_table, build_nullable, categorical_schema, make_codes, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import MinMaxScaler, Schema, TableData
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
    model = NAM(schema=Schema.numeric(1, nullable=True), task=Regression(), hidden_sizes=(16,))
    loss = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        optimizer.zero_grad()
        loss(model(features).outputs, target).backward()
        optimizer.step()
    with torch.no_grad():
        assert loss(model(features).outputs, target) < 0.01


def _make_model_and_input() -> tuple[NAM, torch.Tensor]:
    r"""Create a model that handles missing values, and an input with a
    missing value."""
    torch.manual_seed(0)
    model = NAM(schema=Schema.numeric(3, nullable=True), task=Regression(), hidden_sizes=(8,))
    x = torch.rand(5, 3, generator=make_generator())
    x[1, 0] = torch.nan
    return model.eval(), x


def test_export_with_missing_values() -> None:
    model, x = _make_model_and_input()
    exported = torch.export.export(model, (x,)).module()
    assert objects_are_allclose(exported(x).outputs, model(x).outputs)


def test_compile_with_missing_values() -> None:
    model, x = _make_model_and_input()
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    assert objects_are_allclose(compiled(x).outputs, model(x).outputs)


def _build_with_nan_support(case: ModuleCase) -> AdditiveModel:
    torch.manual_seed(0)
    return build_nullable(case).eval()


def _features(case: ModuleCase) -> torch.Tensor:
    r"""Create features where the second to last feature is missing."""
    x = torch.rand(8, case.shape[1], generator=make_generator())
    # The categorical features of NATT are the last ones, so one of them is missing.
    x[:, -2] = torch.nan
    return x


_NAN_CASES = [case for case in MODEL_CASES if case.name != "Ensemble"]


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_observed_feature_does_not_act_on_a_term_with_a_missing_one(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    column = case.shape[1] - 2
    x = _features(case)
    changed = x + 0.37
    if case.name.startswith("NATT"):
        changed[:, -1] = (x[:, -1] + 1).remainder(2)
    with torch.no_grad():
        difference = model(changed).contributions != model(x).contributions
    affected = difference.any(dim=2).any(dim=0)
    for index, term in enumerate(model.terms):
        if column in term:
            assert not affected[index]


def test_natt_missing_category_gives_the_constant_of_the_term() -> None:
    torch.manual_seed(0)
    model = NATT(categorical_schema(2, {0: 3, 1: 3}, nullable=True), Regression()).eval()
    x = torch.tensor([[torch.nan, 0.0], [torch.nan, 1.0]])
    with torch.no_grad():
        contributions = model(x).contributions
    assert objects_are_equal(contributions[0], contributions[1])


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_weights_get_a_gradient(case: ModuleCase) -> None:
    model = _build_with_nan_support(case).train()
    x = torch.rand(64, case.shape[1], generator=make_generator())
    x[torch.rand(x.shape, generator=make_generator(1)) < 0.3] = torch.nan
    model(x).outputs.square().sum().backward()
    for parameter, _ in model.weights():
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_nan_in_a_feature_that_is_not_nullable_gives_nan(case: ModuleCase) -> None:
    torch.manual_seed(0)
    model = case.build().eval()
    assert isinstance(model, AdditiveModel)
    x = _features(case)
    with torch.no_grad():
        contributions = model(x).contributions
    column = case.shape[1] - 2
    uses_column = torch.tensor([column in term for term in model.terms])
    assert objects_are_equal(contributions.isnan().all(dim=2).all(dim=0), uses_column)


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_missing_values_give_finite_predictions(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    x = _features(case)
    with torch.no_grad():
        assert torch.isfinite(model(x).outputs).all()


@pytest.mark.parametrize("case", _NAN_CASES, ids=repr)
def test_initialize_ignores_the_missing_values(case: ModuleCase) -> None:
    model = _build_with_nan_support(case)
    x = torch.rand(64, case.shape[1], generator=make_generator())
    x[torch.rand(x.shape, generator=make_generator(1)) < 0.3] = torch.nan
    x = make_codes(model, x)
    model.initialize(as_table(model, x), generator=make_generator())
    with torch.no_grad():
        assert torch.isfinite(model(x).outputs).all()


def test_fit_from_a_table_data_with_missing_values() -> None:
    torch.manual_seed(0)
    features = torch.rand(64, 2, generator=make_generator())
    features[torch.rand(features.shape, generator=make_generator(1)) < 0.3] = torch.nan
    data = TableData(
        Schema.numeric(2, nullable=True),
        features,
        features.nan_to_num().sum(dim=1, keepdim=True),
    )
    scaler = MinMaxScaler(2).fit(data.features)
    scaled = scaler(data.features)
    model = NAM(schema=Schema.numeric(2, nullable=True), task=Regression(), hidden_sizes=(8,))
    model.initialize(as_table(model, scaled))
    history = fit(
        model,
        as_table(model, scaled, data.target),
        max_epochs=20,
        learning_rate=0.02,
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]

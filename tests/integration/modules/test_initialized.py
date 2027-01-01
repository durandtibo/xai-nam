r"""Test every model of the registry once it is initialized, with a
scaling that is not the identity. The other tests run on raw cases."""

from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import as_table, make_codes, make_generator
from tests.integration.modules.utils import flatten_output
from tests.registry import MODEL_CASES, ModuleCase
from xainam.models import AdditiveModel


def _features(case: ModuleCase) -> torch.Tensor:
    r"""Create features in raw units, far from ``[-1, 1]``."""
    features = 40.0 * torch.rand(32, case.shape[1], generator=make_generator()) + 10.0
    return make_codes(case.build(), features) if case.name.startswith("NATT") else features


def _build(case: ModuleCase) -> AdditiveModel:
    torch.manual_seed(0)
    model = case.build()
    assert isinstance(model, AdditiveModel)
    model.initialize(as_table(model, _features(case)))
    return model.eval()


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialized_model_gives_finite_outputs(case: ModuleCase) -> None:
    output = _build(case)(_features(case))
    assert output.outputs.isfinite().all()


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialize_again_raises(case: ModuleCase) -> None:
    model = _build(case)
    x = _features(case)
    expected = flatten_output(model(x))
    with pytest.raises(RuntimeError, match=r"already initialized"):
        model.initialize(as_table(model, x))
    assert objects_are_equal(flatten_output(model(x)), expected)


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialized_state_dict_loads_into_a_raw_model(case: ModuleCase) -> None:
    source, target = _build(case), case.build().eval()
    target.load_state_dict(source.state_dict())
    x = _features(case)
    assert objects_are_allclose(flatten_output(target(x)), flatten_output(source(x)))


@pytest.mark.filterwarnings(r"ignore:torch.searchsorted\(\). input value tensor:UserWarning")
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialized_model_compiles_without_graph_break(case: ModuleCase) -> None:
    torch._dynamo.reset()
    model = _build(case)
    x = _features(case)
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    assert objects_are_allclose(flatten_output(compiled(x)), flatten_output(model(x)))


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_initialized_model_exports(case: ModuleCase) -> None:
    model = _build(case)
    x = _features(case)
    exported = torch.export.export(model, (x,)).module()
    assert objects_are_allclose(flatten_output(exported(x)), flatten_output(model(x)))


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_float64_features_on_a_float32_model(case: ModuleCase) -> None:
    model = _build(case)
    x = _features(case)
    output = model(x.double())
    assert output.outputs.dtype == torch.float32
    assert objects_are_allclose(flatten_output(output), flatten_output(model(x)), atol=1e-5)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_compute_outputs_is_the_evaluation_forward(case: ModuleCase, training: bool) -> None:
    model = _build(case)
    x = _features(case)
    expected = model(x).outputs
    model.train(training)
    assert objects_are_allclose(
        model.compute_outputs(as_table(model, x), batch_size=5), expected, atol=1e-5
    )
    assert model.training is training


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_predict_is_the_prediction_of_the_task(case: ModuleCase, training: bool) -> None:
    model = _build(case)
    x = _features(case)
    expected = model.task.predict(model(x).outputs)
    model.train(training)
    assert objects_are_allclose(
        model.predict(as_table(model, x), batch_size=5), expected, atol=1e-5
    )
    assert model.training is training

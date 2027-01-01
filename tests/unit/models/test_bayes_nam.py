from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import NAM, BayesNAM
from xainam.nn import VariationalGroupedLinear
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


def _model(*, num_outputs: int = 1, **kwargs: Any) -> BayesNAM:
    torch.manual_seed(0)
    return BayesNAM(Schema.numeric(3), Regression(num_outputs), hidden_sizes=(4,), **kwargs)


def _input() -> torch.Tensor:
    return torch.rand(5, 3, generator=make_generator())


##############################
#     Tests for BayesNAM     #
##############################


def test_bayes_nam_attributes() -> None:
    model = _model()
    assert model.terms == ((0,), (1,), (2,))
    assert model.num_outputs == 1
    assert [
        type(layer)
        for layer in get_shape_module(model, MLPShapeModule).layers
        if isinstance(layer, VariationalGroupedLinear)
    ] == [VariationalGroupedLinear, VariationalGroupedLinear]


def test_bayes_nam_std_arguments() -> None:
    layer = get_shape_module(_model(initial_std=0.5, prior_std=2.0), MLPShapeModule).layers[0]
    assert layer.initial_std == 0.5
    assert layer.prior_std == 2.0


def test_bayes_nam_eval_is_the_nam_of_the_means() -> None:
    model = _model().eval()
    reference = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)).eval()
    reference.load_state_dict(
        {key: value for key, value in model.state_dict().items() if not key.endswith("_rho")}
    )
    assert objects_are_equal(model(_input()).contributions, reference(_input()).contributions)


def test_bayes_nam_training_samples_the_weights() -> None:
    model = _model(initial_std=1.0)
    assert not objects_are_equal(model(_input()).outputs, model(_input()).outputs)


def test_bayes_nam_sample_contributions_shape() -> None:
    assert _model().sample_contributions(_input(), num_samples=4).shape == (4, 5, 3, 1)


def test_bayes_nam_sample_contributions_varies() -> None:
    samples = _model(initial_std=1.0).sample_contributions(_input(), num_samples=2)
    assert not objects_are_equal(samples[0], samples[1])


def test_bayes_nam_sample_contributions_around_the_means() -> None:
    model = _model().eval()
    samples = model.sample_contributions(_input(), num_samples=3)
    assert objects_are_allclose(samples.mean(dim=0), model(_input()).contributions, atol=1e-2)


def test_bayes_nam_sample_contributions_is_reproducible() -> None:
    model = _model(initial_std=1.0)
    torch.manual_seed(1)
    first = model.sample_contributions(_input(), num_samples=3)
    torch.manual_seed(1)
    assert objects_are_equal(model.sample_contributions(_input(), num_samples=3), first)


def test_bayes_nam_sample_contributions_with_a_generator_is_reproducible() -> None:
    model = _model(initial_std=1.0)
    first = model.sample_contributions(_input(), num_samples=3, generator=make_generator(1))
    second = model.sample_contributions(_input(), num_samples=3, generator=make_generator(1))
    assert objects_are_equal(second, first)


def test_bayes_nam_sample_contributions_uses_the_generator() -> None:
    model = _model(initial_std=1.0)
    first = model.sample_contributions(_input(), num_samples=2, generator=make_generator(1))
    second = model.sample_contributions(_input(), num_samples=2, generator=make_generator(2))
    assert not torch.equal(second, first)


def test_bayes_nam_sample_contributions_restores_the_generator() -> None:
    model = _model()
    model.sample_contributions(_input(), num_samples=2, generator=make_generator())
    assert get_shape_module(model, MLPShapeModule).layers[0].generator is None


def test_bayes_nam_sample_contributions_ignores_dropout() -> None:
    model = _model(dropout=0.9, term_dropout=0.9, initial_std=1e-8)
    samples = model.sample_contributions(_input(), num_samples=2)
    assert objects_are_allclose(samples[0], model.eval()(_input()).contributions, atol=1e-5)


def test_bayes_nam_sample_contributions_restores_the_state() -> None:
    model = _model().train()
    model.sample_contributions(_input(), num_samples=2)
    assert model.training
    assert get_shape_module(model, MLPShapeModule).layers[0].sampling is False


def test_bayes_nam_sample_contributions_restores_the_state_on_error() -> None:
    model = _model().train()
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        model.sample_contributions(torch.zeros(5, 2), num_samples=2)
    assert model.training
    assert get_shape_module(model, MLPShapeModule).layers[0].sampling is False


@pytest.mark.parametrize("sampling", [True, False])
def test_bayes_nam_sample_contributions_restores_the_sampling(sampling: bool) -> None:
    model = _model().eval()
    layer = get_shape_module(model, MLPShapeModule).layers[0]
    assert isinstance(layer, VariationalGroupedLinear)
    layer.sampling = sampling
    model.sample_contributions(_input(), num_samples=2)
    assert layer.sampling is sampling


def test_bayes_nam_sample_contributions_restores_the_sampling_on_error() -> None:
    model = _model().eval()
    layer = get_shape_module(model, MLPShapeModule).layers[0]
    assert isinstance(layer, VariationalGroupedLinear)
    layer.sampling = True
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        model.sample_contributions(torch.zeros(5, 2), num_samples=2)
    assert layer.sampling is True


def test_bayes_nam_sample_contributions_incorrect_num_samples() -> None:
    with pytest.raises(ValueError, match=r"num_samples"):
        _model().sample_contributions(_input(), num_samples=0)


def test_bayes_nam_weights_are_the_means() -> None:
    model = _model()
    groups = model.weights()
    names = {id(p): name for name, p in model.named_parameters()}
    assert [names[id(parameter)] for parameter, _ in groups] == [
        "blocks.0.shape_module.layers.0.weight",
        "blocks.0.shape_module.layers.0.bias",
        "blocks.0.shape_module.layers.3.weight",
    ]
    assert objects_are_equal(groups[0][1], torch.tensor([0, 1, 2]))


@pytest.mark.parametrize("name", ["initial_std", "prior_std"])
def test_bayes_nam_incorrect_std(name: str) -> None:
    kwargs: dict[str, Any] = {name: 0.0}
    with pytest.raises(ValueError, match=name):
        _model(**kwargs)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
def test_bayes_nam_dimensions(*, num_features: int, batch_size: int, device: str) -> None:
    model = BayesNAM(Schema.numeric(num_features), Regression(), hidden_sizes=(4,)).to(device)
    samples = model.sample_contributions(
        torch.zeros(batch_size, num_features, device=device), num_samples=2
    )
    assert samples.shape == (2, batch_size, num_features, 1)
    assert samples.dtype == torch.float32
    assert samples.device == torch.device(device)


def test_bayes_nam_sample_contributions_mask() -> None:
    model = _model(missing_values=True)
    x = _input()
    missing = torch.zeros_like(x, dtype=torch.bool)
    missing[0, 0] = True
    samples = model.sample_contributions(
        torch.where(missing, torch.nan, x), 2, generator=make_generator(), missing=missing
    )
    assert torch.isfinite(samples).all()


def test_bayes_nam_sample_contributions_masked_value_not_nan() -> None:
    x = _input()
    missing = torch.ones_like(x, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"must be NaN where the mask"):
        _model(missing_values=True).sample_contributions(x, 2, missing=missing)


def test_bayes_nam_sample_contributions_mask_without_missing_values() -> None:
    x = _input()
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        _model().sample_contributions(x, 2, missing=torch.zeros_like(x, dtype=torch.bool))


@pytest.mark.parametrize("batch_size", [1, 7, 20, 100])
def test_bayes_nam_sample_contributions_do_not_depend_on_the_batch_size(batch_size: int) -> None:
    model = _model(initial_std=0.5)
    x = torch.rand(20, 3, generator=make_generator())
    samples = model.sample_contributions(x, 3, generator=make_generator(1), batch_size=batch_size)
    expected = model.sample_contributions(x, 3, generator=make_generator(1))
    assert objects_are_allclose(samples, expected, atol=1e-6)


def test_bayes_nam_sample_contributions_of_a_sample_use_the_same_weights_on_all_batches() -> None:
    model = _model(initial_std=0.5)
    samples = model.sample_contributions(torch.ones(4, 3), 2, batch_size=2)
    assert objects_are_allclose(samples[:, :2], samples[:, 2:], atol=1e-6)


def test_bayes_nam_sample_contributions_samples_differ() -> None:
    samples = _model(initial_std=0.5).sample_contributions(torch.ones(4, 3), 2, batch_size=2)
    assert not objects_are_allclose(samples[0], samples[1], atol=1e-3)


def test_bayes_nam_sample_contributions_mask_with_batches() -> None:
    model = _model(missing_values=True)
    missing = torch.rand(5, 3, generator=make_generator()) < 0.5
    x = torch.zeros(5, 3).masked_fill(missing, torch.nan)
    samples = model.sample_contributions(
        x, 2, generator=make_generator(), missing=missing, batch_size=2
    )
    expected = model.sample_contributions(x, 2, generator=make_generator(), missing=missing)
    assert objects_are_allclose(samples, expected, atol=1e-6)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_bayes_nam_sample_contributions_incorrect_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        _model().sample_contributions(_input(), 2, batch_size=batch_size)


def test_bayes_nam_pairs() -> None:
    assert _model(pairs=[(0, 2)]).terms == ((0,), (1,), (2,), (0, 2))


def test_bayes_nam_pairs_are_sampled() -> None:
    model = _model(pairs=[(0, 2)], initial_std=0.5)
    samples = model.sample_contributions(torch.ones(4, 3), 2)
    assert not objects_are_allclose(samples[0, :, 3], samples[1, :, 3], atol=1e-3)


def test_bayes_nam_incorrect_pairs() -> None:
    with pytest.raises(ValueError, match=r"pair"):
        _model(pairs=[(0, 2), (0, 2)])


def test_bayes_nam_sample_contributions_records_no_gradient() -> None:
    assert not _model().sample_contributions(_input(), num_samples=2).requires_grad

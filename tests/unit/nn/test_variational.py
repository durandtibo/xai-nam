from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.nn import GroupedLinear, VariationalGroupedLinear


def _layer(**kwargs: Any) -> VariationalGroupedLinear:
    torch.manual_seed(0)
    return VariationalGroupedLinear(2, 3, 4, **kwargs)


def _input() -> torch.Tensor:
    return torch.rand(5, 2, 3, generator=make_generator())


##############################################
#     Tests for VariationalGroupedLinear     #
##############################################


def test_variational_grouped_linear_parameters() -> None:
    layer = _layer()
    assert layer.weight.shape == (2, 3, 4)
    assert layer.weight_rho.shape == (2, 3, 4)
    assert layer.bias.shape == (2, 4)
    assert layer.bias_rho.shape == (2, 4)
    assert layer.sampling is False


@pytest.mark.parametrize("initial_std", [1e-4, 0.5, 1000.0])
def test_variational_grouped_linear_initial_std(initial_std: float) -> None:
    layer = _layer(initial_std=initial_std)
    assert objects_are_allclose(
        torch.nn.functional.softplus(layer.weight_rho).detach(),
        torch.full((2, 3, 4), initial_std),
    )


def test_variational_grouped_linear_reset_parameters() -> None:
    layer = _layer()
    with torch.no_grad():
        layer.weight_rho.fill_(1.0)
        layer.bias_rho.fill_(1.0)
    layer.reset_parameters()
    expected = _layer()
    assert objects_are_equal(layer.weight_rho, expected.weight_rho)
    assert objects_are_equal(layer.bias_rho, expected.bias_rho)


def test_variational_grouped_linear_repr() -> None:
    assert repr(_layer(initial_std=0.5, prior_std=2.0)) == (
        "VariationalGroupedLinear(num_groups=2, in_features=3, out_features=4, bias=True, "
        "initial_std=0.5, prior_std=2.0)"
    )


def test_variational_grouped_linear_eval_uses_the_means() -> None:
    layer = _layer(initial_std=1.0).eval()
    reference = GroupedLinear(2, 3, 4)
    reference.load_state_dict({"weight": layer.weight, "bias": layer.bias})
    assert objects_are_equal(layer(_input()), reference(_input()))


@pytest.mark.parametrize(("training", "sampling"), [(True, False), (False, True)])
def test_variational_grouped_linear_samples(training: bool, sampling: bool) -> None:
    layer = _layer(initial_std=1.0).train(training)
    layer.sampling = sampling
    assert not objects_are_equal(layer(_input()), layer(_input()))


def test_variational_grouped_linear_sample_value() -> None:
    layer = _layer(initial_std=0.5, bias=False)
    torch.manual_seed(1)
    output = layer(_input())
    torch.manual_seed(1)
    weight = layer.weight + 0.5 * torch.randn_like(layer.weight)
    assert objects_are_allclose(output, torch.einsum("bgi,gio->bgo", _input(), weight))


def test_variational_grouped_linear_samples_with_its_generator() -> None:
    layer = _layer(initial_std=1.0)
    layer.sampling = True
    x = torch.ones(2, *layer.weight.shape[:2])
    layer.generator = make_generator(1)
    first = layer(x)
    layer.generator = make_generator(1)
    assert objects_are_equal(layer(x), first)


def test_variational_grouped_linear_same_weights_for_the_batch() -> None:
    layer = _layer(initial_std=1.0)
    output = layer(_input()[:1].expand(3, 2, 3))
    assert objects_are_equal(output[0], output[2])


def test_variational_grouped_linear_wrong_shape_in_training() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _layer()(torch.zeros(5, 3, 3))


def test_variational_grouped_linear_without_bias() -> None:
    layer = _layer(bias=False)
    assert layer.bias is None
    assert layer.bias_rho is None
    assert objects_are_equal(layer.eval()(torch.zeros(1, 2, 3)), torch.zeros(1, 2, 4))


@pytest.mark.parametrize("bias", [True, False])
def test_variational_grouped_linear_kl_divergence(bias: bool) -> None:
    layer = _layer(initial_std=0.5, prior_std=2.0, bias=bias)
    prior = torch.distributions.Normal(0.0, 2.0)
    parameters = [layer.weight, layer.bias] if bias else [layer.weight]
    expected = sum(
        torch.distributions.kl_divergence(torch.distributions.Normal(p, 0.5), prior).sum()
        for p in parameters
    )
    assert objects_are_allclose(layer.kl_divergence(), expected)


@pytest.mark.parametrize("name", ["initial_std", "prior_std"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("inf")])
def test_variational_grouped_linear_incorrect_std(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        _layer(**{name: value})


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
def test_variational_grouped_linear_dimensions(batch_size: int, device: str) -> None:
    layer = VariationalGroupedLinear(2, 3, 4, device=device, dtype=torch.float32)
    output = layer(torch.zeros(batch_size, 2, 3, device=device))
    assert output.shape == (batch_size, 2, 4)
    assert output.dtype == torch.float32
    assert output.device == torch.device(device)


def test_variational_grouped_linear_structural_parameters() -> None:
    layer = VariationalGroupedLinear(2, 1, 3)
    parameters = layer.structural_parameters()
    assert len(parameters) == 2
    assert parameters[0] is layer.weight_rho
    assert parameters[1] is layer.bias_rho


def test_variational_grouped_linear_structural_parameters_without_bias() -> None:
    layer = VariationalGroupedLinear(2, 1, 3, bias=False)
    parameters = layer.structural_parameters()
    assert len(parameters) == 1
    assert parameters[0] is layer.weight_rho


######################################################
#     Tests for VariationalGroupedLinear._sample     #
######################################################


def test_sample_uses_the_generator() -> None:
    layer = VariationalGroupedLinear(1, 2, 2)
    layer.generator = make_generator()
    mean = torch.ones(2, 3)
    # softplus(0) = log(2)
    expected = mean + 0.6931471805599453 * torch.randn(2, 3, generator=make_generator())
    assert objects_are_allclose(layer._sample(mean, torch.zeros(2, 3)), expected)


def test_sample_without_standard_deviation_is_the_mean() -> None:
    torch.manual_seed(0)
    layer = VariationalGroupedLinear(1, 2, 2)
    mean = torch.tensor([1.0, -2.0])
    assert objects_are_equal(layer._sample(mean, torch.full((2,), -200.0)), mean)


##################################################
#     Tests for VariationalGroupedLinear._kl     #
##################################################


@pytest.mark.parametrize(("mean", "expected"), [(0.0, 0.0), (1.0, 1.5)])
def test_kl(mean: float, expected: float) -> None:
    layer = VariationalGroupedLinear(1, 2, 2, prior_std=1.0)
    # softplus(log(e - 1)) = 1, the standard deviation of the prior.
    rho = torch.full((3,), 0.5413248546129181)
    result = layer._kl(torch.full((3,), mean), rho)
    assert objects_are_allclose(result, torch.tensor(expected), atol=1e-6)


def test_variational_select_groups_keeps_the_outputs() -> None:
    torch.manual_seed(0)
    layer = VariationalGroupedLinear(3, 2, 4)
    x = torch.rand(5, 3, 2)
    expected = layer.eval()(x)[:, [2, 0]]
    layer.select_groups(torch.tensor([2, 0]))
    assert objects_are_allclose(layer(x[:, [2, 0]]), expected)


def test_variational_select_groups_sets_the_number_of_groups() -> None:
    layer = VariationalGroupedLinear(3, 2, 4)
    layer.select_groups(torch.tensor([1]))
    assert layer.num_groups == 1


def test_variational_select_groups_slices_the_standard_deviations() -> None:
    layer = VariationalGroupedLinear(3, 2, 4)
    layer.select_groups(torch.tensor([1]))
    assert layer.weight_rho.shape == (1, 2, 4)
    assert layer.bias_rho.shape == (1, 4)

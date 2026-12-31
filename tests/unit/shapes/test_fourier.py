from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.shapes import FourierShapeModule


def _make(out_features: int = 1, **kwargs: Any) -> FourierShapeModule:
    torch.manual_seed(0)
    return FourierShapeModule(2, out_features, num_frequencies=4, **kwargs)


########################################
#     Tests for FourierShapeModule     #
########################################


def test_fourier_shape_module_weight_shape() -> None:
    assert _make(out_features=3).weight.shape == (2, 4, 3)


def test_fourier_shape_module_frequencies_are_normal_quantiles() -> None:
    assert objects_are_allclose(
        _make().frequencies, torch.tensor([-1.1503494, -0.3186394, 0.3186394, 1.1503494])
    )


def test_fourier_shape_module_phases_are_a_permuted_grid() -> None:
    expected = torch.tensor([1.0, 3.0, 5.0, 7.0]) * math.pi / 4
    assert objects_are_allclose(_make().phases.sort().values, expected)


@pytest.mark.parametrize(
    ("width", "expected"), [(2.0, [2.0, 2.0]), ([0.5, 1.5], [0.5, 1.5]), (1, [1.0, 1.0])]
)
def test_fourier_shape_module_kernel_width(width: Any, expected: list[float]) -> None:
    assert objects_are_equal(_make(kernel_width=width).kernel_width, torch.tensor(expected))


def test_fourier_shape_module_compute_features() -> None:
    module = _make(kernel_width=[0.5, 2.0])
    features = module.compute_features(torch.tensor([[[0.3], [-0.4]]]))
    scale = math.sqrt(2.0 / 4)
    expected = [
        scale * math.cos(z * -0.4 / 2.0 + c)
        for z, c in zip(module.frequencies.tolist(), module.phases.tolist(), strict=True)
    ]
    assert objects_are_allclose(features[0, 1], torch.tensor(expected))


def test_fourier_shape_module_features_approximate_the_rbf_kernel() -> None:
    torch.manual_seed(0)
    module = FourierShapeModule(1, 1, num_frequencies=5000, kernel_width=0.5)
    features = module.compute_features(torch.tensor([[[0.1]], [[0.8]]]))
    # exp(-(0.7 ** 2) / (2 * 0.5 ** 2))
    assert (features[0, 0] @ features[1, 0]).item() == pytest.approx(0.3753111, abs=0.02)


def test_fourier_shape_module_forward_is_linear_in_the_features() -> None:
    module = _make(out_features=2)
    x = torch.rand(5, 2, 1, generator=make_generator())
    features = module.compute_features(x)
    expected = torch.stack([features[:, t] @ module.weight[t] for t in range(2)], dim=1)
    assert objects_are_allclose(module(x), expected)


def test_fourier_shape_module_reset_parameters_draws_new_weights() -> None:
    module = _make()
    weight = module.weight.detach().clone()
    module.reset_parameters()
    assert not torch.equal(module.weight, weight)


def test_fourier_shape_module_only_weight_is_trained() -> None:
    assert [name for name, _ in _make().named_parameters()] == ["weight"]


def test_fourier_shape_module_extra_repr() -> None:
    assert "num_frequencies=4" in repr(_make())


@pytest.mark.parametrize("device", get_available_devices())
def test_fourier_shape_module_device(device: str) -> None:
    module = _make().to(device)
    assert module(torch.zeros(2, 2, 1, device=device)).device == torch.device(device)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_frequencies": 0}, ValueError, r"num_frequencies"),
        ({"num_frequencies": 2.0}, TypeError, r"num_frequencies"),
        ({"kernel_width": 0.0}, ValueError, r"kernel_width"),
        ({"kernel_width": [1.0, float("inf")]}, ValueError, r"kernel_width"),
        ({"kernel_width": [1.0]}, ValueError, r"Expected 2 kernel widths"),
    ],
)
def test_fourier_shape_module_invalid_argument(
    kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        FourierShapeModule(2, 1, **kwargs)


def test_fourier_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make()(torch.zeros(2, 3, 1))


def test_fourier_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = FourierShapeModule(3, 2, num_frequencies=4)
    x = torch.rand(8, 3, 1, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_fourier_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = FourierShapeModule(3, 2, num_frequencies=4)
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


###############################################
#     Tests for FourierShapeModule.config     #
###############################################


def test_fourier_config() -> None:
    assert FourierShapeModule(2, 1, num_frequencies=3).config() == {
        "num_terms": 2,
        "out_features": 1,
        "num_frequencies": 3,
        "kernel_width": [1.0, 1.0],
    }

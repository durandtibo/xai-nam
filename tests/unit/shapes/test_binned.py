from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.shapes import BinnedShapeModule


def _make(out_features: int = 1, **kwargs: Any) -> BinnedShapeModule:
    torch.manual_seed(0)
    return BinnedShapeModule(
        2, out_features, num_bins=4, embedding_dim=3, hidden_sizes=(5,), **kwargs
    )


def _embed(module: BinnedShapeModule, x: torch.Tensor) -> torch.Tensor:
    r"""Return the representation given to the network."""
    captured = []
    handle = module.network.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    module(x)
    handle.remove()
    return captured[0]


#######################################
#     Tests for BinnedShapeModule     #
#######################################


def test_binned_shape_module_parameter_shapes() -> None:
    assert _make().embeddings.shape == (2, 5, 3)


def test_binned_shape_module_initial_bins_are_evenly_spaced() -> None:
    module = _make()
    assert objects_are_equal(module.edges[0], torch.tensor([-0.5, 0.0, 0.5]))
    assert objects_are_equal(module.bin_counts, torch.tensor([4, 4]))


def test_binned_shape_module_compute_bins() -> None:
    x = torch.tensor([[-2.0, -0.5], [-0.4, 0.3], [0.9, float("nan")]]).unsqueeze(-1)
    assert objects_are_equal(_make().compute_bins(x), torch.tensor([[1, 1], [2, 3], [4, 0]]))


def test_binned_shape_module_smooths_over_neighbouring_bins() -> None:
    module = _make(kernel_size=1, gamma=0.5)
    # The value is in bin 2 of the first term and in bin 4, the last one, of the second term.
    embedded = _embed(module, torch.tensor([[[-0.25], [0.75]]]))
    weight = math.exp(-1.0)
    e = module.embeddings
    expected = torch.stack(
        [e[0, 2] + weight * (e[0, 1] + e[0, 3]), e[1, 4] + weight * e[1, 3]]
    ).unsqueeze(0)
    assert objects_are_allclose(embedded, expected)


def test_binned_shape_module_missing_bin_is_not_smoothed() -> None:
    module = _make()
    embedded = _embed(module, torch.full((1, 2, 1), float("nan")))
    assert objects_are_allclose(embedded[0], module.embeddings[:, 0])


def test_binned_shape_module_first_bin_does_not_use_the_missing_bin() -> None:
    module = _make(kernel_size=1, gamma=0.5)
    embedded = _embed(module, torch.full((1, 2, 1), -0.9))
    expected = module.embeddings[:, 1] + math.exp(-1.0) * module.embeddings[:, 2]
    assert objects_are_allclose(embedded[0], expected)


@pytest.mark.parametrize("kwargs", [{"gamma": 0.0}, {"kernel_size": 0}])
def test_binned_shape_module_without_smoothing(kwargs: dict) -> None:
    module = _make(**kwargs)
    embedded = _embed(module, torch.full((1, 2, 1), -0.25))
    assert objects_are_allclose(embedded[0], module.embeddings[:, 2])


def test_binned_shape_module_initialize_uses_quantiles() -> None:
    module = _make()
    values = torch.arange(9.0)
    module.initialize(torch.stack([values, values.flip(0) * 2], dim=1).unsqueeze(-1))
    assert objects_are_equal(module.edges, torch.tensor([[2.0, 4.0, 6.0], [4.0, 8.0, 12.0]]))


def test_binned_shape_module_initialize_with_few_values() -> None:
    module = _make()
    module.initialize(torch.tensor([[0.0, 1.0], [1.0, 1.0], [float("nan"), 1.0]]).unsqueeze(-1))
    assert objects_are_equal(module.bin_counts, torch.tensor([2, 1]))
    assert objects_are_equal(module.edges[0], torch.tensor([0.5, torch.inf, torch.inf]))


def test_binned_shape_module_does_not_use_the_unused_bins() -> None:
    module = _make()
    module.initialize(torch.tensor([[0.0, 0.0], [1.0, 1.0]]).unsqueeze(-1))
    x = torch.ones(1, 2, 1)
    expected = module(x)
    with torch.no_grad():
        module.embeddings[:, 3:] = 100.0
    assert objects_are_equal(module(x), expected)


def test_binned_shape_module_reset_parameters_resets_the_bins() -> None:
    module = _make()
    module.initialize(torch.tensor([[0.0, 0.0], [1.0, 1.0]]).unsqueeze(-1))
    module.reset_parameters()
    assert objects_are_equal(module.bin_counts, torch.tensor([4, 4]))


@pytest.mark.parametrize(
    "data",
    [
        torch.zeros(3, 2),
        torch.zeros(3, 3, 1),
        torch.zeros(0, 2, 1),
        torch.full((3, 2, 1), float("nan")),
    ],
)
def test_binned_shape_module_initialize_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _make().initialize(data)


def test_binned_shape_module_weights() -> None:
    assert all(p.shape[0] == 2 for p, _ in _make().weights())


def test_binned_shape_module_extra_repr() -> None:
    assert "kernel_size=3" in repr(_make())


@pytest.mark.parametrize("device", get_available_devices())
def test_binned_shape_module_device(device: str) -> None:
    module = _make().to(device)
    x = torch.rand(3, 2, 1, generator=make_generator()).to(device)
    assert module(x).device == torch.device(device)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_bins": 0}, ValueError, r"num_bins"),
        ({"embedding_dim": 0}, ValueError, r"embedding_dim"),
        ({"kernel_size": -1}, ValueError, r"kernel_size"),
        ({"kernel_size": 1.0}, TypeError, r"kernel_size"),
        ({"gamma": -1.0}, ValueError, r"gamma"),
        ({"gamma": float("nan")}, ValueError, r"gamma"),
    ],
)
def test_binned_shape_module_invalid_argument(
    kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        BinnedShapeModule(2, 1, **kwargs)


def test_binned_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make()(torch.zeros(2, 3, 1))


def test_binned_shape_module_handles_missing_values() -> None:
    assert BinnedShapeModule(2, 1).handles_missing


def test_binned_shape_module_initialize() -> None:
    module = BinnedShapeModule(2, 1, num_bins=4)
    module.initialize(torch.tensor([[[0.0], [1.0]], [[2.0], [3.0]]]))
    assert objects_are_equal(module.bin_counts, torch.tensor([2, 2]))


######################################################
#     Tests for BinnedShapeModule._reset_buffers     #
######################################################


def test_reset_buffers_restores_the_bins_of_the_default_domain() -> None:
    module = BinnedShapeModule(1, 1, num_bins=4)
    module.initialize(torch.tensor([[10.0], [20.0]]).unsqueeze(-1))
    module._reset_buffers()
    assert objects_are_equal(module.edges, torch.tensor([[-0.5, 0.0, 0.5]]))
    assert objects_are_equal(module.bin_counts, torch.tensor([4]))


def test_binned_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = BinnedShapeModule(3, 2, num_bins=4, embedding_dim=2, hidden_sizes=(4,))
    x = torch.rand(8, 3, 1, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_binned_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = BinnedShapeModule(3, 2, num_bins=4, embedding_dim=2, hidden_sizes=(4,))
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


##############################################
#     Tests for BinnedShapeModule.config     #
##############################################


def test_binned_config() -> None:
    assert BinnedShapeModule(2, 1, num_bins=4, embedding_dim=3, hidden_sizes=(5,)).config() == {
        "num_terms": 2,
        "out_features": 1,
        "num_bins": 4,
        "embedding_dim": 3,
        "hidden_sizes": [5],
        "kernel_size": 3,
        "gamma": 1.0,
    }

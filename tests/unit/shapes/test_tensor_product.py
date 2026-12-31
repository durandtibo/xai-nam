from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.shapes import TensorProductShapeModule


def _make(in_features: int = 1, num_reference: int = 20) -> TensorProductShapeModule:
    torch.manual_seed(0)
    return TensorProductShapeModule(
        2, in_features, 1, num_bases=3, num_reference=num_reference
    ).double()


##############################################
#     Tests for TensorProductShapeModule     #
##############################################


def test_tensor_product_shape_module_parameter_shapes() -> None:
    module = _make(in_features=2)
    assert module.location.shape == (2, 3, 2)
    assert module.coefficients.shape == (2, 3, 1)
    assert module.reference.shape == (20, 2, 2)


def test_tensor_product_shape_module_basis_of_one_variable() -> None:
    module = _make()
    x = torch.full((1, 2, 1), 0.3, dtype=torch.double)
    location, scale = module.location[1, 2, 0], module.log_scale[1, 2, 0].exp()
    mean = torch.sigmoid((module.reference[:, 1, 0] - location) / scale).mean()
    expected = 1 - torch.sigmoid((0.3 - location) / scale) / mean
    assert objects_are_allclose(module.compute_bases(x)[0, 1, 2], expected)


def test_tensor_product_shape_module_main_effects_have_zero_mean_on_the_data() -> None:
    module = _make(num_reference=50)
    data = torch.randn(50, 2, 1, generator=make_generator(), dtype=torch.double)
    module.initialize(data)
    assert objects_are_allclose(
        module(data).mean(dim=0), torch.zeros(2, 1, dtype=torch.double), atol=1e-10
    )


def test_tensor_product_shape_module_pairs_have_zero_marginal_means() -> None:
    module = _make(in_features=2)
    # The mean over the reference values of the first variable, for any value of the second.
    x = module.reference.clone()
    x[:, :, 1] = 0.37
    assert objects_are_allclose(
        module(x).mean(dim=0), torch.zeros(2, 1, dtype=torch.double), atol=1e-10
    )


def test_tensor_product_shape_module_initial_reference_is_evenly_spaced() -> None:
    module = _make(num_reference=3)
    assert objects_are_equal(
        module.reference[:, 0, 0], torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double)
    )


def test_tensor_product_shape_module_initialize_ignores_missing_values() -> None:
    module = _make(num_reference=3)
    data = torch.tensor([[0.0, 1.0], [float("nan"), 2.0], [4.0, 9.0]]).unsqueeze(-1)
    module.initialize(data)
    expected = torch.tensor([[0.0, 1.0], [2.0, 2.0], [4.0, 9.0]], dtype=torch.double)
    assert objects_are_equal(module.reference[..., 0], expected)


@pytest.mark.parametrize(
    "data",
    [torch.zeros(3, 2), torch.zeros(3, 3, 1), torch.full((3, 2, 1), float("nan"))],
)
def test_tensor_product_shape_module_initialize_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _make().initialize(data)


def test_tensor_product_shape_module_far_location_gives_finite_outputs() -> None:
    module = _make()
    with torch.no_grad():
        module.location.fill_(100.0)
    assert torch.isfinite(module(torch.zeros(1, 2, 1, dtype=torch.double))).all()


def test_tensor_product_shape_module_forward_is_linear_in_the_bases() -> None:
    module = _make(in_features=2)
    x = torch.rand(4, 2, 2, generator=make_generator(), dtype=torch.double)
    bases = module.compute_bases(x)
    expected = torch.stack([bases[:, t] @ module.coefficients[t] for t in range(2)], dim=1)
    assert objects_are_allclose(module(x), expected)


def test_tensor_product_shape_module_extra_repr() -> None:
    assert "num_reference=20" in repr(_make())


@pytest.mark.parametrize("device", get_available_devices())
def test_tensor_product_shape_module_device(device: str) -> None:
    torch.manual_seed(0)
    module = TensorProductShapeModule(2, 1, 1, num_bases=3, num_reference=8).to(device)
    assert module(torch.zeros(2, 2, 1, device=device)).device == torch.device(device)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_bases": 0}, ValueError, r"num_bases"),
        ({"num_reference": 0}, ValueError, r"num_reference"),
        ({"num_bases": 2.0}, TypeError, r"num_bases"),
    ],
)
def test_tensor_product_shape_module_invalid_argument(
    kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        TensorProductShapeModule(2, 1, 1, **kwargs)


def test_tensor_product_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make().compute_bases(torch.zeros(2, 3, 1))


def test_tensor_product_shape_module_initialize() -> None:
    module = TensorProductShapeModule(1, 1, 1, num_reference=3)
    module.initialize(torch.tensor([[[0.0]], [[1.0]], [[2.0]]]))
    assert objects_are_equal(module.reference.flatten(), torch.tensor([0.0, 1.0, 2.0]))


def test_tensor_product_shape_module_initialize_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        TensorProductShapeModule(2, 1, 1).initialize(torch.zeros(3, 2))


def test_tensor_product_shape_module_structural_parameters() -> None:
    module = TensorProductShapeModule(2, 1, 1, num_bases=3)
    parameters = module.structural_parameters()
    assert len(parameters) == 2
    assert parameters[0] is module.location
    assert parameters[1] is module.log_scale


def test_tensor_product_shape_module_weights_are_the_coefficients() -> None:
    module = TensorProductShapeModule(2, 1, 1, num_bases=3)
    [(parameter, _)] = module.weights()
    assert parameter is module.coefficients


def test_tensor_product_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = TensorProductShapeModule(3, 2, 2, num_bases=4)
    x = torch.rand(8, 3, 2, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_tensor_product_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = TensorProductShapeModule(3, 2, 2, num_bases=4)
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


#####################################################
#     Tests for TensorProductShapeModule.config     #
#####################################################


def test_tensor_product_config() -> None:
    assert TensorProductShapeModule(2, 2, 1, num_bases=4, num_reference=8).config() == {
        "num_terms": 2,
        "in_features": 2,
        "out_features": 1,
        "num_bases": 4,
        "num_reference": 8,
    }

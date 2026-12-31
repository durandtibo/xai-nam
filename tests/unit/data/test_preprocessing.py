from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.data import MinMaxScaler

##################################
#     Tests for MinMaxScaler     #
##################################


def _data() -> torch.Tensor:
    return torch.tensor([[0.0, 10.0, 5.0], [2.0, 30.0, 5.0], [4.0, 20.0, 5.0]])


def test_min_max_scaler_repr() -> None:
    assert repr(MinMaxScaler(2)) == "MinMaxScaler(num_features=2, feature_range=(-1.0, 1.0))"


def test_min_max_scaler_fit_returns_itself() -> None:
    scaler = MinMaxScaler(3)
    assert scaler.fit(_data()) is scaler


def test_min_max_scaler_fit_statistics() -> None:
    scaler = MinMaxScaler(3).fit(_data())
    assert objects_are_equal(scaler.data_min, torch.tensor([0.0, 10.0, 5.0]))
    assert objects_are_equal(scaler.data_range, torch.tensor([4.0, 20.0, 0.0]))
    assert objects_are_equal(scaler.fitted, torch.tensor(True))


def test_min_max_scaler_fit_on_data_that_requires_grad() -> None:
    scaler = MinMaxScaler(3).fit(_data().requires_grad_())
    assert not scaler.data_min.requires_grad
    assert not scaler.data_range.requires_grad


def test_min_max_scaler_forward_has_gradient() -> None:
    x = _data().requires_grad_()
    (gradient,) = torch.autograd.grad(MinMaxScaler(3).fit(_data())(x).sum(), x)
    # The scale of each feature is 2 / (max - min), and 2 for the constant one.
    assert objects_are_allclose(gradient, torch.tensor([0.5, 0.1, 2.0]).expand(3, 3))


def test_min_max_scaler_forward() -> None:
    scaler = MinMaxScaler(3).fit(_data())
    assert objects_are_equal(
        scaler(_data()),
        torch.tensor([[-1.0, -1.0, -1.0], [0.0, 1.0, -1.0], [1.0, 0.0, -1.0]]),
    )


def test_min_max_scaler_feature_range() -> None:
    scaler = MinMaxScaler(1, feature_range=(0.0, 10.0)).fit(torch.tensor([[1.0], [3.0]]))
    assert objects_are_equal(scaler(torch.tensor([[2.0], [5.0]])), torch.tensor([[5.0], [20.0]]))


def test_min_max_scaler_inverse_transform() -> None:
    scaler = MinMaxScaler(3).fit(_data())
    assert objects_are_allclose(scaler.inverse_transform(scaler(_data())), _data())


def test_min_max_scaler_does_not_mutate_input() -> None:
    data = _data()
    MinMaxScaler(3).fit(data)(data)
    assert objects_are_equal(data, _data())


def test_min_max_scaler_state_dict_round_trip() -> None:
    source = MinMaxScaler(3).fit(_data())
    target = MinMaxScaler(3)
    target.load_state_dict(source.state_dict())
    x = torch.rand(4, 3, generator=make_generator())
    assert objects_are_equal(target(x), source(x))


@pytest.mark.parametrize("method", ["forward", "inverse_transform"])
def test_min_max_scaler_not_fitted(method: str) -> None:
    with pytest.raises(RuntimeError, match=r"not fitted"):
        getattr(MinMaxScaler(3), method)(torch.zeros(2, 3))


def test_min_max_scaler_forward_wrong_shape() -> None:
    scaler = MinMaxScaler(3).fit(_data())
    with pytest.raises(ValueError, match=r"Expected an input of shape \(\*, 3\)"):
        scaler(torch.zeros(2, 2))


@pytest.mark.parametrize("shape", [(3,), (0, 3), (2, 2, 3)])
def test_min_max_scaler_fit_wrong_number_of_samples(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        MinMaxScaler(3).fit(torch.zeros(shape))


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_min_max_scaler_fit_non_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"infinite values"):
        MinMaxScaler(1).fit(torch.tensor([[value]]))


def test_min_max_scaler_get_scale_and_offset() -> None:
    scaler = MinMaxScaler(3).fit(_data())
    assert objects_are_allclose(
        scaler._get_scale_and_offset(torch.device("cpu")),
        (
            torch.tensor([0.5, 0.1, 2.0]),
            torch.tensor([0.0, 10.0, 5.0]),
            torch.zeros(3),
            torch.tensor([-1.0, -1.0, -1.0]),
        ),
    )


def test_min_max_scaler_get_scale_and_offset_before_fit() -> None:
    assert objects_are_equal(
        MinMaxScaler(2)._get_scale_and_offset(torch.device("cpu")),
        (torch.ones(2), torch.zeros(2), torch.zeros(2), torch.zeros(2)),
    )


def test_min_max_scaler_get_scale_and_offset_of_a_feature_that_is_not_scaled() -> None:
    scaler = MinMaxScaler(2, features=[0]).fit(torch.tensor([[0.0, 3.0], [4.0, 5.0]]))
    assert objects_are_equal(
        scaler._get_scale_and_offset(torch.device("cpu")),
        (
            torch.tensor([0.5, 1.0]),
            torch.tensor([0.0, 0.0]),
            torch.tensor([0.0, 0.0]),
            torch.tensor([-1.0, 0.0]),
        ),
    )


def test_min_max_scaler_scale() -> None:
    scaler = MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))
    assert objects_are_equal(scaler.scale(torch.tensor([[1.0]])), torch.tensor([[-0.5]]))


def test_min_max_scaler_scale_before_fit_is_the_identity() -> None:
    x = torch.tensor([[1e-12, 3.0], [-7.5, 1e12]])
    assert objects_are_equal(MinMaxScaler(2).scale(x), x)


def test_min_max_scaler_scale_keeps_nan() -> None:
    scaler = MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))
    assert scaler.scale(torch.tensor([[float("nan")]])).isnan().all()


def test_min_max_scaler_unscale() -> None:
    scaler = MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))
    assert objects_are_equal(scaler.unscale(torch.tensor([[-0.5]])), torch.tensor([[1.0]]))


def test_min_max_scaler_unscale_before_fit_is_the_identity() -> None:
    x = torch.tensor([[1e-12, 3.0]])
    assert objects_are_equal(MinMaxScaler(2).unscale(x), x)


def test_min_max_scaler_validate_use() -> None:
    MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))._validate_use(torch.zeros(3, 1))


def test_min_max_scaler_validate_use_not_fitted() -> None:
    with pytest.raises(RuntimeError, match=r"not fitted"):
        MinMaxScaler(1)._validate_use(torch.zeros(3, 1))


def test_min_max_scaler_validate_use_wrong_shape() -> None:
    scaler = MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))
    with pytest.raises(ValueError, match=r"shape"):
        scaler._validate_use(torch.zeros(3, 2))


@pytest.mark.parametrize("feature_range", [(1.0, 1.0), (1.0, -1.0), (0.0, float("inf"))])
def test_min_max_scaler_invalid_feature_range(feature_range: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match=r"feature_range"):
        MinMaxScaler(2, feature_range=feature_range)


def test_min_max_scaler_invalid_num_features() -> None:
    num_features: Any = 0
    with pytest.raises(ValueError, match=r"num_features"):
        MinMaxScaler(num_features)


def test_min_max_scaler_fit_with_missing_values() -> None:
    data = torch.tensor([[0.0], [torch.nan], [4.0]])
    scaled = MinMaxScaler(1).fit(data, missing=torch.isnan(data))(data)
    assert objects_are_equal(scaled, torch.tensor([[-1.0], [torch.nan], [1.0]]), equal_nan=True)


def test_min_max_scaler_fit_with_missing_and_infinite_values() -> None:
    with pytest.raises(ValueError, match=r"infinite values"):
        MinMaxScaler(1).fit(torch.tensor([[torch.inf]]), missing=torch.tensor([[False]]))


def test_min_max_scaler_fit_feature_without_observed_value() -> None:
    with pytest.raises(ValueError, match=r"no observed value"):
        MinMaxScaler(1).fit(torch.tensor([[torch.nan]]), missing=torch.tensor([[True]]))


def test_min_max_scaler_fit_nan_not_masked() -> None:
    with pytest.raises(ValueError, match=r"not marked as missing"):
        MinMaxScaler(1).fit(torch.tensor([[1.0], [torch.nan]]), missing=torch.zeros(2, 1) > 0)


def test_min_max_scaler_fit_masked_value_not_nan() -> None:
    with pytest.raises(ValueError, match=r"must be NaN"):
        MinMaxScaler(1).fit(torch.ones(2, 1), missing=torch.ones(2, 1) > 0)


def test_min_max_scaler_fit_nan_without_mask() -> None:
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        MinMaxScaler(1).fit(torch.tensor([[1.0], [torch.nan]]))


def _partial() -> MinMaxScaler:
    return MinMaxScaler(3, features=[1]).fit(_data())


def test_min_max_scaler_features_repr() -> None:
    assert repr(MinMaxScaler(3, features=[2, 0, 2])) == (
        "MinMaxScaler(num_features=3, feature_range=(-1.0, 1.0), features=(0, 2))"
    )


def test_min_max_scaler_features_forward() -> None:
    assert objects_are_equal(
        _partial()(_data()),
        torch.tensor([[0.0, -1.0, 5.0], [2.0, 1.0, 5.0], [4.0, 0.0, 5.0]]),
    )


def test_min_max_scaler_features_inverse_transform() -> None:
    scaler = _partial()
    assert objects_are_allclose(scaler.inverse_transform(scaler(_data())), _data())


def test_min_max_scaler_features_empty() -> None:
    assert objects_are_equal(MinMaxScaler(3, features=[]).fit(_data())(_data()), _data())


def test_min_max_scaler_features_unscaled_without_observed_value() -> None:
    data = torch.tensor([[float("nan"), 1.0], [float("nan"), 3.0]])
    scaler = MinMaxScaler(2, features=[1]).fit(data, missing=data.isnan())
    assert objects_are_equal(
        scaler(data),
        torch.tensor([[float("nan"), -1.0], [float("nan"), 1.0]]),
        equal_nan=True,
    )


def test_min_max_scaler_features_nan_in_scaled_feature() -> None:
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        MinMaxScaler(2, features=[1]).fit(torch.tensor([[1.0, float("nan")]]))


def test_min_max_scaler_features_does_not_mutate_the_data() -> None:
    data = _data()
    MinMaxScaler(3, features=[1]).fit(data)
    assert objects_are_equal(data, _data())


def test_min_max_scaler_scaled_mask_not_in_state_dict() -> None:
    assert list(_partial().state_dict()) == [
        "data_min",
        "data_min_residual",
        "data_range",
        "fitted",
        "saved_config",
    ]


@pytest.mark.parametrize("index", [-1, 3])
def test_min_max_scaler_features_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        MinMaxScaler(3, features=[index])


@pytest.mark.parametrize("index", [1.5, "1"])
def test_min_max_scaler_features_not_int(index: Any) -> None:
    with pytest.raises(TypeError, match=r"feature index"):
        MinMaxScaler(3, features=[index])


@pytest.mark.parametrize(
    "options", [{"feature_range": (0.0, 1.0)}, {"features": [0]}], ids=["range", "features"]
)
def test_min_max_scaler_load_state_dict_with_other_scaling(options: dict) -> None:
    source = MinMaxScaler(2).fit(torch.tensor([[0.0, 1.0], [2.0, 3.0]]))
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        MinMaxScaler(2, **options).load_state_dict(source.state_dict())


def test_min_max_scaler_load_state_dict_with_all_features_listed() -> None:
    source = MinMaxScaler(2).fit(torch.tensor([[0.0, 1.0], [2.0, 3.0]]))
    target = MinMaxScaler(2, features=[1, 0])
    target.load_state_dict(source.state_dict())
    assert objects_are_equal(target(torch.ones(1, 2)), source(torch.ones(1, 2)))


def _offset_data() -> torch.Tensor:
    return torch.tensor([[1.7e9], [1.7e9 + 25.0], [1.7e9 + 100.0]], dtype=torch.float64)


def test_min_max_scaler_keeps_a_large_offset_of_float64_features() -> None:
    scaler = MinMaxScaler(1).fit(_offset_data())
    assert objects_are_allclose(
        scaler.scale(_offset_data()), torch.tensor([[-1.0], [-0.5], [1.0]], dtype=torch.float64)
    )


def test_min_max_scaler_keeps_the_minimum_in_two_parts() -> None:
    scaler = MinMaxScaler(1).fit(_offset_data())
    assert scaler.data_min.dtype == torch.float32
    assert scaler.data_min.double().item() + scaler.data_min_residual.item() == 1.7e9
    assert scaler.data_range.item() == 100.0


def test_min_max_scaler_unscale_keeps_a_large_offset() -> None:
    scaler = MinMaxScaler(1).fit(_offset_data())
    assert objects_are_equal(scaler.unscale(scaler.scale(_offset_data())), _offset_data())

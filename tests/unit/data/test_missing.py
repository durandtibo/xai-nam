from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices

from xainam.data import MissingIndicatorImputer

NAN = torch.nan
DATA = torch.tensor([[1.0, 4.0], [NAN, 8.0], [3.0, 6.0]])

#############################################
#     Tests for MissingIndicatorImputer     #
#############################################


def test_imputer_indicates_the_features_with_missing_values() -> None:
    output = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())(DATA, missing=DATA.isnan())
    assert objects_are_equal(
        output, torch.tensor([[1.0, 4.0, 0.0], [2.0, 8.0, 1.0], [3.0, 6.0, 0.0]])
    )


def test_imputer_given_features() -> None:
    imputer = MissingIndicatorImputer(2, features=[1, 0, 1]).fit(DATA, missing=DATA.isnan())
    output = imputer(torch.tensor([[NAN, NAN]]), missing=torch.tensor([[True, True]]))
    assert objects_are_equal(output, torch.tensor([[2.0, 6.0, 1.0, 1.0]]))


def test_imputer_no_indicator() -> None:
    imputer = MissingIndicatorImputer(2, features=[]).fit(DATA, missing=DATA.isnan())
    assert objects_are_equal(
        imputer(torch.tensor([[NAN, 1.0]]), missing=torch.tensor([[True, False]])),
        torch.tensor([[2.0, 1.0]]),
    )


def test_imputer_feature_without_observed_value() -> None:
    imputer = MissingIndicatorImputer(1).fit(
        torch.tensor([[NAN], [NAN]]), missing=torch.tensor([[True], [True]])
    )
    assert objects_are_equal(
        imputer(torch.tensor([[NAN]]), missing=torch.tensor([[True]])), torch.tensor([[0.0, 1.0]])
    )


def test_imputer_num_output_features() -> None:
    assert MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan()).num_output_features == 3


def test_imputer_batch_dimensions_and_dtype() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    output = imputer(torch.zeros(4, 5, 2, dtype=torch.float64))
    assert output.shape == (4, 5, 3)
    assert output.dtype == torch.float64


@pytest.mark.parametrize("device", get_available_devices())
def test_imputer_device(device: str) -> None:
    data = DATA.to(device)
    imputer = MissingIndicatorImputer(2).to(device).fit(data, missing=data.isnan())
    assert imputer(data, missing=data.isnan()).device == data.device


def test_imputer_does_not_mutate_the_input() -> None:
    data = DATA.clone()
    MissingIndicatorImputer(2).fit(data, missing=data.isnan())(data, missing=data.isnan())
    assert objects_are_equal(data, DATA, equal_nan=True)


def test_imputer_state_dict_round_trip() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    loaded = MissingIndicatorImputer(2)
    loaded.load_state_dict(imputer.state_dict())
    assert objects_are_equal(
        loaded(DATA, missing=DATA.isnan()), imputer(DATA, missing=DATA.isnan())
    )


def test_imputer_repr() -> None:
    assert repr(MissingIndicatorImputer(2, features=[1])) == (
        "MissingIndicatorImputer(num_features=2, features=(1,))"
    )


def test_imputer_not_fitted() -> None:
    with pytest.raises(RuntimeError, match=r"not fitted"):
        MissingIndicatorImputer(2)(DATA)


def test_imputer_wrong_input_shape() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        imputer(torch.zeros(2, 3))


@pytest.mark.parametrize("shape", [(0, 2), (2,)])
def test_imputer_fit_wrong_data_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        MissingIndicatorImputer(2).fit(torch.zeros(shape))


def test_imputer_fit_infinite_data() -> None:
    with pytest.raises(ValueError, match=r"infinite values"):
        MissingIndicatorImputer(1).fit(torch.tensor([[torch.inf]]))


@pytest.mark.parametrize("index", [-1, 2])
def test_imputer_feature_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        MissingIndicatorImputer(2, features=[index])


def test_imputer_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        MissingIndicatorImputer(0)


def test_imputer_fit_mask() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=torch.isnan(DATA))
    assert objects_are_equal(imputer.means, torch.tensor([2.0, 6.0]))


def test_imputer_fit_mask_not_matching() -> None:
    with pytest.raises(ValueError, match=r"not marked as missing"):
        MissingIndicatorImputer(2).fit(DATA, missing=torch.zeros_like(DATA, dtype=torch.bool))


def test_imputer_forward_mask_ignores_the_masked_values() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    output = imputer(torch.tensor([[100.0, 5.0]]), missing=torch.tensor([[True, False]]))
    assert objects_are_equal(output, torch.tensor([[2.0, 5.0, 1.0]]))


def test_imputer_forward_mask_incorrect_shape() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    with pytest.raises(ValueError, match=r"missing.shape"):
        imputer(DATA, missing=torch.zeros(3, 1, dtype=torch.bool))


def test_imputer_fit_nan_without_mask() -> None:
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        MissingIndicatorImputer(2).fit(DATA)


def test_imputer_forward_keeps_unmasked_nan() -> None:
    imputer = MissingIndicatorImputer(2).fit(DATA, missing=DATA.isnan())
    output = imputer(torch.tensor([[NAN, 5.0]]))
    assert objects_are_equal(output, torch.tensor([[NAN, 5.0, 0.0]]), equal_nan=True)

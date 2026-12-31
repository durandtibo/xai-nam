from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.data import kaplan_meier, sample_risk_sets
from xainam.data.survival import _draw_controls, _validate_outcomes

##################################
#     Tests for kaplan_meier     #
##################################


def test_kaplan_meier() -> None:
    times, survival = kaplan_meier(
        torch.tensor([3.0, 1.0, 2.0, 2.0, 5.0]), torch.tensor([1, 1, 1, 0, 0])
    )
    assert objects_are_equal(times, torch.tensor([1.0, 2.0, 3.0, 5.0]))
    # 4/5, then 4/5 * 3/4, then 3/5 * 1/2
    assert objects_are_allclose(survival, torch.tensor([0.8, 0.6, 0.3, 0.3]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kaplan_meier_dtype(dtype: torch.dtype) -> None:
    times, survival = kaplan_meier(torch.tensor([1.0, 2.0], dtype=dtype), torch.tensor([1, 0]))
    assert times.dtype == dtype
    assert survival.dtype == dtype


def test_kaplan_meier_single_sample() -> None:
    assert kaplan_meier(torch.tensor([1.0]), torch.tensor([1]))[1].tolist() == [0.0]


def test_kaplan_meier_without_events() -> None:
    assert kaplan_meier(torch.tensor([1.0, 2.0]), torch.tensor([0, 0]))[1].tolist() == [1.0, 1.0]


def test_kaplan_meier_infinite_time() -> None:
    _, survival = kaplan_meier(torch.tensor([1.0, float("inf")]), torch.tensor([1, 0]))
    assert survival.tolist() == [0.5, 0.5]


def test_kaplan_meier_nan_time() -> None:
    with pytest.raises(ValueError, match=r"times without NaN"):
        kaplan_meier(torch.tensor([1.0, float("nan")]), torch.tensor([1, 0]))


######################################
#     Tests for sample_risk_sets     #
######################################


def _data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.tensor([[10.0], [20.0], [30.0], [40.0]])
    return features, torch.tensor([4.0, 1.0, 3.0, 2.0]), torch.tensor([0, 1, 1, 0])


def test_sample_risk_sets_rows_of_the_cases() -> None:
    rows, _, _ = sample_risk_sets(*_data(), num_controls=2, generator=make_generator())
    assert objects_are_equal(rows[::3], torch.tensor([[20.0, 1.0], [30.0, 3.0]]))


def test_sample_risk_sets_controls_are_at_risk() -> None:
    rows, _, _ = sample_risk_sets(*_data(), num_controls=50, generator=make_generator())
    # At time 3, only the first sample is at risk besides the case.
    assert rows[52:, 0].unique().tolist() == [10.0]


def test_sample_risk_sets_controls_exclude_the_case() -> None:
    rows, _, _ = sample_risk_sets(*_data(), num_controls=50, generator=make_generator())
    assert rows[1:51, 0].unique().tolist() == [10.0, 30.0, 40.0]


def test_sample_risk_sets_case_alone_is_its_own_control() -> None:
    rows, _, _ = sample_risk_sets(torch.tensor([[1.0]]), torch.tensor([2.0]), torch.tensor([1]))
    assert objects_are_equal(rows, torch.tensor([[1.0, 2.0], [1.0, 2.0]]))


def test_sample_risk_sets_integer_features() -> None:
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        sample_risk_sets(torch.tensor([[7]]), torch.tensor([0.5]), torch.tensor([1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sample_risk_sets_keeps_the_dtype_of_the_features(dtype: torch.dtype) -> None:
    rows, _, _ = sample_risk_sets(torch.ones(2, 1, dtype=dtype), torch.ones(2), torch.ones(2))
    assert rows.dtype == dtype


def test_sample_risk_sets_without_events() -> None:
    rows, _, _ = sample_risk_sets(torch.zeros(2, 3), torch.ones(2), torch.zeros(2))
    assert rows.shape == (0, 4)


def test_sample_risk_sets_target() -> None:
    _, target, _ = sample_risk_sets(*_data(), num_controls=2, generator=make_generator())
    assert objects_are_equal(target, torch.tensor([[0, 1], [0, 0], [0, 0], [1, 1], [1, 0], [1, 0]]))


def test_sample_risk_sets_target_without_events() -> None:
    _, target, _ = sample_risk_sets(torch.zeros(2, 3), torch.ones(2), torch.zeros(2))
    assert target.shape == (0, 2)
    assert target.dtype == torch.int64


def test_sample_risk_sets_is_deterministic_with_a_generator() -> None:
    first = sample_risk_sets(*_data(), num_controls=5, generator=make_generator())
    assert objects_are_equal(
        sample_risk_sets(*_data(), num_controls=5, generator=make_generator()), first
    )


@pytest.mark.parametrize(("num_controls", "error"), [(0, ValueError), (1.0, TypeError)])
def test_sample_risk_sets_invalid_num_controls(num_controls: int, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"num_controls"):
        sample_risk_sets(*_data(), num_controls=num_controls)


def test_sample_risk_sets_nan_time() -> None:
    with pytest.raises(ValueError, match=r"times without NaN"):
        sample_risk_sets(torch.zeros(2, 1), torch.tensor([1.0, float("nan")]), torch.tensor([0, 1]))


@pytest.mark.parametrize("features", [torch.zeros(4), torch.zeros(3, 1)])
def test_sample_risk_sets_invalid_features(features: torch.Tensor) -> None:
    _, times, events = _data()
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        sample_risk_sets(features, times, events)


def test_sample_risk_sets_mask_is_none_without_mask() -> None:
    assert sample_risk_sets(*_data())[2] is None


def test_sample_risk_sets_mask_marks_the_missing_values_of_the_rows() -> None:
    features = torch.tensor([[float("nan"), 1.0], [2.0, float("nan")]])
    rows, _, missing = sample_risk_sets(
        features,
        torch.tensor([1.0, 2.0]),
        torch.tensor([1, 0]),
        missing=torch.isnan(features),
    )
    assert objects_are_equal(missing, torch.tensor([[True, False, False], [False, True, False]]))
    assert objects_are_equal(torch.isnan(rows), missing)


def test_sample_risk_sets_nan_feature_without_mask() -> None:
    with pytest.raises(ValueError, match=r"no mask of missing values"):
        sample_risk_sets(torch.full((2, 1), float("nan")), torch.ones(2), torch.ones(2))


def test_sample_risk_sets_mask_not_matching() -> None:
    with pytest.raises(ValueError, match=r"mask"):
        sample_risk_sets(
            torch.zeros(2, 1), torch.ones(2), torch.ones(2), missing=torch.ones(2, 1).bool()
        )


########################################
#     Tests for _validate_outcomes     #
########################################


def test_validate_outcomes_valid() -> None:
    _validate_outcomes(torch.tensor([1.0]), torch.tensor([0]))


@pytest.mark.parametrize(
    ("times", "events"),
    [
        (torch.zeros(2, 1), torch.zeros(2, 1)),
        (torch.zeros(2), torch.zeros(3)),
        (torch.zeros(0), torch.zeros(0)),
    ],
)
def test_validate_outcomes_invalid_shapes(times: torch.Tensor, events: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"same shape"):
        _validate_outcomes(times, events)


def test_validate_outcomes_nan_time() -> None:
    with pytest.raises(ValueError, match=r"times without NaN"):
        _validate_outcomes(torch.tensor([float("nan")]), torch.tensor([1]))


def test_validate_outcomes_invalid_events() -> None:
    with pytest.raises(ValueError, match=r"events equal to 0 or 1"):
        _validate_outcomes(torch.tensor([1.0]), torch.tensor([2]))


####################################
#     Tests for _draw_controls     #
####################################


def test_draw_controls_shape() -> None:
    controls = _draw_controls(torch.arange(5.0), torch.tensor([0, 1]), 3)
    assert controls.shape == (2, 3)
    assert controls.dtype == torch.int64


def test_draw_controls_draws_all_the_other_samples_at_risk() -> None:
    times = torch.tensor([3.0, 1.0, 2.0, 2.0, 0.5])
    controls = _draw_controls(times, torch.tensor([2]), 1000, generator=make_generator())
    # Tied times are at risk, the case and the earlier samples are not.
    assert controls.unique().tolist() == [0, 3]


def test_draw_controls_is_uniform() -> None:
    controls = _draw_controls(
        torch.arange(5.0), torch.tensor([0]), 40000, generator=make_generator()
    )
    frequencies = controls.flatten().bincount(minlength=5) / 40000
    assert objects_are_allclose(frequencies, torch.tensor([0.0, 0.25, 0.25, 0.25, 0.25]), atol=0.01)


def test_draw_controls_of_a_case_alone_at_risk() -> None:
    controls = _draw_controls(torch.tensor([2.0, 1.0]), torch.tensor([0]), 2)
    assert objects_are_equal(controls, torch.tensor([[0, 0]]))


def test_draw_controls_without_case() -> None:
    controls = _draw_controls(torch.arange(3.0), torch.tensor([], dtype=torch.int64), 2)
    assert controls.shape == (0, 2)


def test_draw_controls_with_the_same_generator() -> None:
    times, cases = torch.arange(10.0), torch.tensor([0, 1, 2])
    assert objects_are_equal(
        _draw_controls(times, cases, 4, generator=make_generator(1)),
        _draw_controls(times, cases, 4, generator=make_generator(1)),
    )

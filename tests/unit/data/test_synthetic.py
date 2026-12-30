from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.data import (
    SHAPE_FUNCTIONS,
    TabularData,
    add_missing_values,
    add_noise_features,
    make_additive_data,
    make_multitask_data,
    make_seasonal_data,
    make_sensitivity_data,
    split_data,
)
from xainam.data.synthetic import (
    _jagged,
    _linear,
    _noise_names,
    _quadratic,
    _sine,
    _zero,
)

DEVICES = get_available_devices()


def missing_of(data: TabularData) -> torch.Tensor:
    r"""Return the mask of data that have one."""
    assert data.missing is not None
    return data.missing


def contributions_of(data: TabularData) -> torch.Tensor:
    r"""Return the contributions of synthetic data, which are always
    given."""
    assert data.contributions is not None
    return data.contributions


#############################
#     Tests for _linear     #
#############################


def test_linear() -> None:
    assert objects_are_equal(_linear(torch.tensor([-1.0, 0.5])), torch.tensor([-1.0, 0.5]))


def test_linear_returns_a_copy() -> None:
    x = torch.ones(2)
    assert _linear(x) is not x


################################
#     Tests for _quadratic     #
################################


def test_quadratic() -> None:
    assert objects_are_equal(_quadratic(torch.tensor([-2.0, 0.5])), torch.tensor([4.0, 0.25]))


###########################
#     Tests for _sine     #
###########################


def test_sine() -> None:
    assert objects_are_allclose(
        _sine(torch.tensor([-0.5, 0.0, 0.5])), torch.tensor([-1.0, 0.0, 1.0])
    )


#############################
#     Tests for _jagged     #
#############################


def test_jagged() -> None:
    assert objects_are_equal(
        _jagged(torch.tensor([-0.9, -0.7, -0.1, 0.1, 0.3])),
        torch.tensor([-1.0, 1.0, 1.0, -1.0, 1.0]),
    )


###########################
#     Tests for _zero     #
###########################


def test_zero() -> None:
    assert objects_are_equal(_zero(torch.tensor([-1.0, 0.5])), torch.zeros(2))


########################################
#     Tests for make_additive_data     #
########################################


def test_make_additive_data_shapes() -> None:
    data = make_additive_data(20, generator=make_generator())
    assert data.features.shape == (20, 5)
    assert data.targets.shape == (20, 1)
    assert contributions_of(data).shape == (20, 5, 1)


def test_make_additive_data_target_names() -> None:
    assert make_additive_data(2).target_names == ("target",)


def test_make_additive_data_names() -> None:
    assert make_additive_data(2, names=["sine", "zero"]).feature_names == ("sine", "zero")


def test_make_additive_data_features_range() -> None:
    features = make_additive_data(1000, generator=make_generator()).features
    assert -1.0 <= features.min() < -0.9
    assert 0.9 < features.max() < 1.0


def test_make_additive_data_contributions_are_the_functions() -> None:
    data = make_additive_data(10, generator=make_generator())
    expected = torch.stack(
        [SHAPE_FUNCTIONS[name](data.features[:, i]) for i, name in enumerate(data.feature_names)],
        dim=1,
    )
    assert objects_are_equal(contributions_of(data).squeeze(-1), expected)


def test_make_additive_data_without_noise() -> None:
    data = make_additive_data(10, noise_std=0.0, generator=make_generator())
    assert objects_are_equal(data.targets, contributions_of(data).sum(dim=1))


def test_make_additive_data_noise_std() -> None:
    data = make_additive_data(10000, noise_std=0.5, generator=make_generator())
    assert abs((data.targets - contributions_of(data).sum(dim=1)).std().item() - 0.5) < 0.02


def test_make_additive_data_same_seed_same_data() -> None:
    assert objects_are_equal(
        make_additive_data(5, generator=make_generator(1)).targets,
        make_additive_data(5, generator=make_generator(1)).targets,
    )


@pytest.mark.parametrize("num_samples", [0, -1])
def test_make_additive_data_invalid_num_samples(num_samples: int) -> None:
    with pytest.raises(ValueError, match=r"num_samples"):
        make_additive_data(num_samples)


@pytest.mark.parametrize("names", [(), ("unknown",)])
def test_make_additive_data_invalid_names(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"names"):
        make_additive_data(2, names=names)


@pytest.mark.parametrize("noise_std", [-1.0, float("nan")])
def test_make_additive_data_invalid_noise_std(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        make_additive_data(2, noise_std=noise_std)


########################################
#     Tests for make_seasonal_data     #
########################################


def test_make_seasonal_data_shapes() -> None:
    data = make_seasonal_data(20)
    assert data.features.shape == (20, 2)
    assert data.targets.shape == (20, 1)
    assert contributions_of(data).shape == (20, 2, 1)


def test_make_seasonal_data_dtypes() -> None:
    data = make_seasonal_data(20)
    assert data.features.dtype == torch.float32
    assert data.targets.dtype == torch.float32
    assert contributions_of(data).dtype == torch.float32


def test_make_seasonal_data_target_names() -> None:
    assert make_seasonal_data(2).target_names == ("target",)


def test_make_seasonal_data_names() -> None:
    assert make_seasonal_data(2).feature_names == ("daily", "weekly")


def test_make_seasonal_data_one_sample() -> None:
    assert make_seasonal_data(1).features.shape == (1, 2)


def test_make_seasonal_data_features() -> None:
    # Monday 00:00, Monday 12:00, Tuesday 00:00, Thursday 12:00 and next Monday 00:00
    features = make_seasonal_data(169).features[[0, 12, 24, 84, 168]]
    assert objects_are_allclose(
        features,
        torch.tensor(
            [
                [-1.0, -1.0],
                [0.0, -0.8571428571428571],
                [-1.0, -0.7142857142857143],
                [0.0, 0.0],
                [-1.0, -1.0],
            ]
        ),
    )


@pytest.mark.parametrize(
    ("hour", "target"),
    [
        (0, -0.9233129),  # weekday night
        (9, 0.0522628),  # first hour of the daytime
        (17, 0.0522628),  # last hour of the daytime
        (18, -0.9233129),
        (119, -0.9233129),  # Friday 23:00
        (120, 1.0278390),  # Saturday 00:00
        (129, 2.0034147),  # Saturday 09:00
    ],
)
def test_make_seasonal_data_targets(hour: int, target: float) -> None:
    assert objects_are_allclose(make_seasonal_data(168).targets[hour], torch.tensor([target]))


def test_make_seasonal_data_contributions() -> None:
    # Saturday 09:00
    assert objects_are_allclose(
        contributions_of(make_seasonal_data(168))[129], torch.tensor([[0.6097348], [1.3936799]])
    )


def test_make_seasonal_data_standardized() -> None:
    targets = make_seasonal_data(168).targets
    assert objects_are_allclose(targets.mean(), torch.tensor(0.0), atol=1e-6)
    assert objects_are_allclose(targets.std(correction=0), torch.tensor(1.0))


def test_make_seasonal_data_centered_contributions() -> None:
    contributions = contributions_of(make_seasonal_data(168))
    assert objects_are_allclose(contributions.mean(dim=0), torch.zeros(2, 1), atol=1e-6)


def test_make_seasonal_data_no_noise_by_default() -> None:
    data = make_seasonal_data(50)
    assert objects_are_equal(data.targets, contributions_of(data).sum(dim=1))


def test_make_seasonal_data_noise() -> None:
    data = make_seasonal_data(10000, noise_std=0.5, generator=make_generator())
    noise = data.targets - contributions_of(data).sum(dim=1)
    assert objects_are_allclose(noise.std(), torch.tensor(0.5), atol=0.02)


def test_make_seasonal_data_same_seed() -> None:
    assert objects_are_equal(
        make_seasonal_data(20, noise_std=0.1, generator=make_generator()).targets,
        make_seasonal_data(20, noise_std=0.1, generator=make_generator()).targets,
    )


def test_make_seasonal_data_incorrect_num_samples_type() -> None:
    kwargs: dict[str, Any] = {"num_samples": 2.5}
    with pytest.raises(TypeError, match=r"num_samples"):
        make_seasonal_data(**kwargs)


def test_make_seasonal_data_incorrect_num_samples_value() -> None:
    with pytest.raises(ValueError, match=r"num_samples"):
        make_seasonal_data(0)


@pytest.mark.parametrize("noise_std", [-1.0, float("nan"), float("inf")])
def test_make_seasonal_data_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        make_seasonal_data(10, noise_std=noise_std)


###########################################
#     Tests for make_sensitivity_data     #
###########################################


def test_make_sensitivity_data_shapes() -> None:
    data = make_sensitivity_data(20, generator=make_generator())
    assert data.features.shape == (20, 5)
    assert data.targets.shape == (20, 1)
    assert contributions_of(data).shape == (20, 5, 1)


def test_make_sensitivity_data_dtype() -> None:
    data = make_sensitivity_data(20, generator=make_generator())
    assert data.features.dtype == torch.float32
    assert data.targets.dtype == torch.float32
    assert contributions_of(data).dtype == torch.float32


def test_make_sensitivity_data_target_names() -> None:
    assert make_sensitivity_data(1).target_names == ("target",)


def test_make_sensitivity_data_names() -> None:
    assert make_sensitivity_data(1).feature_names == ("cos", "sin", "2x", "x", "x/100")


def test_make_sensitivity_data_features() -> None:
    data = make_sensitivity_data(20, generator=make_generator())
    assert objects_are_equal(data.features, torch.randn(20, 5, generator=make_generator()))


def test_make_sensitivity_data_contributions() -> None:
    data = make_sensitivity_data(20, generator=make_generator())
    x = data.features
    expected = torch.stack(
        [x[:, 0].cos(), x[:, 1].sin(), 2.0 * x[:, 2], x[:, 3], 0.01 * x[:, 4]], dim=1
    ).unsqueeze(-1)
    assert objects_are_allclose(contributions_of(data), expected)


def test_make_sensitivity_data_no_noise() -> None:
    data = make_sensitivity_data(20, noise_std=0.0, generator=make_generator())
    assert objects_are_allclose(data.targets, contributions_of(data).sum(dim=1))


@pytest.mark.parametrize(("kwargs", "noise_std"), [({}, 0.1), ({"noise_std": 0.5}, 0.5)])
def test_make_sensitivity_data_noise(kwargs: dict[str, float], noise_std: float) -> None:
    data = make_sensitivity_data(10000, generator=make_generator(), **kwargs)
    noise = data.targets - contributions_of(data).sum(dim=1)
    assert noise.std().item() == pytest.approx(noise_std, rel=0.05)


def test_make_sensitivity_data_same_generator_seed() -> None:
    assert objects_are_equal(
        make_sensitivity_data(20, generator=make_generator()),
        make_sensitivity_data(20, generator=make_generator()),
    )


def test_make_sensitivity_data_incorrect_num_samples_type() -> None:
    kwargs: dict[str, Any] = {"num_samples": 2.5}
    with pytest.raises(TypeError, match=r"num_samples"):
        make_sensitivity_data(**kwargs)


def test_make_sensitivity_data_incorrect_num_samples_value() -> None:
    with pytest.raises(ValueError, match=r"num_samples"):
        make_sensitivity_data(0)


@pytest.mark.parametrize("noise_std", [-1.0, float("nan"), float("inf")])
def test_make_sensitivity_data_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        make_sensitivity_data(10, noise_std=noise_std)


########################################
#     Tests for add_noise_features     #
########################################


def make_data(num_outputs: int = 1, dtype: torch.dtype = torch.float32) -> TabularData:
    return TabularData(
        features=torch.ones(4, 2, dtype=dtype),
        targets=torch.ones(4, num_outputs, dtype=dtype),
        contributions=torch.ones(4, 2, num_outputs, dtype=dtype),
        feature_names=("linear", "sine"),
        target_names=tuple(f"y{i}" for i in range(num_outputs)),
    )


def make_real_data() -> TabularData:
    return TabularData(
        features=torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]]),
        targets=torch.zeros(3, 1),
        feature_names=("age", "sex"),
        target_names=("label",),
        class_names=("no", "yes"),
        categories={1: ("a", "b", "c", "d")},
    )


def test_add_noise_features_shapes() -> None:
    data = add_noise_features(make_data(num_outputs=3), 5, generator=make_generator())
    assert data.features.shape == (4, 7)
    assert data.targets.shape == (4, 3)
    assert contributions_of(data).shape == (4, 7, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_add_noise_features_dtype(dtype: torch.dtype) -> None:
    data = add_noise_features(make_data(dtype=dtype), 1)
    assert data.features.dtype == dtype
    assert contributions_of(data).dtype == dtype


def test_add_noise_features_names() -> None:
    data = add_noise_features(make_data(), 2)
    assert data.feature_names == ("linear", "sine", "noise_0", "noise_1")


def test_add_noise_features_keeps_existing_values() -> None:
    data = add_noise_features(make_data(), 2)
    assert objects_are_equal(data.features[:, :2], torch.ones(4, 2))
    assert objects_are_equal(data.targets, torch.ones(4, 1))
    assert objects_are_equal(contributions_of(data)[:, :2], torch.ones(4, 2, 1))


def test_add_noise_features_zero_contributions() -> None:
    data = add_noise_features(make_data(), 2)
    assert objects_are_equal(contributions_of(data)[:, 2:], torch.zeros(4, 2, 1))


def test_add_noise_features_values() -> None:
    data = add_noise_features(make_data(), 3, generator=make_generator())
    expected = torch.rand(4, 3, generator=make_generator()) * 2.0 - 1.0
    assert objects_are_equal(data.features[:, 2:], expected)


def test_add_noise_features_does_not_modify_input() -> None:
    data = make_data()
    add_noise_features(data, 2).targets.zero_()
    assert objects_are_equal(data.features, torch.ones(4, 2))
    assert objects_are_equal(data.targets, torch.ones(4, 1))
    assert objects_are_equal(contributions_of(data), torch.ones(4, 2, 1))
    assert data.feature_names == ("linear", "sine")


def test_add_noise_features_twice_names_are_unique() -> None:
    data = add_noise_features(add_noise_features(make_data(), 1), 1)
    assert data.feature_names == ("linear", "sine", "noise_0", "noise_1")


def test_add_noise_features_without_contributions() -> None:
    assert add_noise_features(make_real_data(), 2).contributions is None


def make_data_with_missing() -> TabularData:
    features = torch.tensor([[float("nan"), 1.0], [2.0, float("nan")], [4.0, 0.0]])
    return TabularData(
        features=features,
        targets=torch.zeros(3, 1),
        feature_names=("age", "sex"),
        target_names=("label",),
        missing=torch.isnan(features),
    )


def test_add_noise_features_missing() -> None:
    data = add_noise_features(make_data_with_missing(), 1)
    assert objects_are_equal(
        data.missing,
        torch.tensor([[True, False, False], [False, True, False], [False, False, False]]),
    )


def test_add_noise_features_without_mask() -> None:
    assert add_noise_features(make_data(), 1).missing is None


def test_add_noise_features_keeps_other_fields() -> None:
    data = add_noise_features(make_real_data(), 1)
    assert data.target_names == ("label",)
    assert data.class_names == ("no", "yes")
    assert data.categories == {1: ("a", "b", "c", "d")}


def test_add_noise_features_incorrect_num_features_type() -> None:
    kwargs: dict[str, Any] = {"num_features": 1.5}
    with pytest.raises(TypeError, match=r"num_features"):
        add_noise_features(make_data(), **kwargs)


def test_add_noise_features_incorrect_num_features_value() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        add_noise_features(make_data(), 0)


##################################
#     Tests for _noise_names     #
##################################


def test_noise_names() -> None:
    assert _noise_names(("a",), 2) == ("noise_0", "noise_1")


def test_noise_names_skips_used_names() -> None:
    assert _noise_names(("noise_1",), 2) == ("noise_0", "noise_2")


def test_noise_names_zero() -> None:
    assert _noise_names(("a",), 0) == ()


################################
#     Tests for split_data     #
################################


def test_split_data() -> None:
    data = make_data()
    num_samples = len(data.features)
    assert objects_are_equal(
        split_data(data, [num_samples - 1, 1]),
        [
            TabularData(
                features=data.features[:-1],
                targets=data.targets[:-1],
                contributions=contributions_of(data)[:-1],
                feature_names=data.feature_names,
                target_names=data.target_names,
            ),
            TabularData(
                features=data.features[-1:],
                targets=data.targets[-1:],
                contributions=contributions_of(data)[-1:],
                feature_names=data.feature_names,
                target_names=data.target_names,
            ),
        ],
    )


def test_split_data_one_part() -> None:
    data = make_data()
    assert objects_are_equal(split_data(data, (len(data.features),)), [data])


def test_split_data_empty_part() -> None:
    data = make_data()
    empty, full = split_data(data, [0, len(data.features)])
    assert empty.features.shape == (0, data.features.shape[1])
    assert objects_are_equal(full, data)


def test_split_data_without_contributions() -> None:
    first, second = split_data(make_real_data(), [2, 1])
    assert first.contributions is None
    assert second.contributions is None


def test_split_data_missing() -> None:
    first, second = split_data(make_data_with_missing(), [2, 1])
    assert objects_are_equal(first.missing, torch.tensor([[True, False], [False, True]]))
    assert objects_are_equal(second.missing, torch.tensor([[False, False]]))


def test_split_data_without_mask() -> None:
    first, second = split_data(make_data(), [3, 1])
    assert first.missing is None
    assert second.missing is None


def test_split_data_keeps_other_fields() -> None:
    part = split_data(make_real_data(), [2, 1])[1]
    assert part.feature_names == ("age", "sex")
    assert part.target_names == ("label",)
    assert part.class_names == ("no", "yes")
    assert part.categories == {1: ("a", "b", "c", "d")}


def test_split_data_incorrect_sum() -> None:
    with pytest.raises(RuntimeError, match=r"split_with_sizes expects"):
        split_data(make_data(), [1])


def test_split_data_negative_size() -> None:
    data = make_data()
    with pytest.raises(RuntimeError, match=r"split_with_sizes"):
        split_data(data, [len(data.features) + 1, -1])


#########################################
#     Tests for make_multitask_data     #
#########################################


def test_make_multitask_data_shapes() -> None:
    data = make_multitask_data(10, generator=torch.Generator().manual_seed(0))
    assert data.features.shape == (10, 3)
    assert data.targets.shape == (10, 6)
    assert contributions_of(data).shape == (10, 3, 6)


def test_make_multitask_data_dtype() -> None:
    data = make_multitask_data(10, generator=torch.Generator().manual_seed(0))
    assert data.features.dtype == torch.float32
    assert data.targets.dtype == torch.float32
    assert contributions_of(data).dtype == torch.float32


def test_make_multitask_data_names() -> None:
    assert make_multitask_data(1).feature_names == ("log", "exp", "periodic")


def test_make_multitask_data_target_names() -> None:
    assert make_multitask_data(1).target_names == (
        "task_0",
        "task_1",
        "task_2",
        "task_3",
        "task_4",
        "task_5",
    )


def test_make_multitask_data_features_range() -> None:
    data = make_multitask_data(1000, generator=torch.Generator().manual_seed(0))
    assert data.features.min() >= -1.0
    assert data.features.max() < 1.0


def test_make_multitask_data_contributions_values() -> None:
    features = torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.5, 0.2]])
    with patch("torch.rand", return_value=(features + 1.0) / 2.0):
        data = make_multitask_data(2, noise_std=0.0)
    # f(0) = log(101) / 3, g(0) = -4/3, h(0) = 0, i(0) = 1
    # f(-1) = 0, g(0.5) = -4/3 exp(-2), h(0.2) = sin(2), i(0.2) = cos(3)
    assert objects_are_allclose(
        contributions_of(data),
        torch.tensor(
            [
                [
                    [1.5383735] * 6,
                    [-1.3333334] * 6,
                    [0.0, 1.0, 0.0, -1.0, 1.0, -1.0],
                ],
                [
                    [0.0] * 6,
                    [-0.1804470] * 6,
                    [0.9092974, -0.9899925, -0.9092974, 0.9899925, -0.0806951, 0.0806951],
                ],
            ]
        ),
        atol=1e-6,
    )


def test_make_multitask_data_no_noise() -> None:
    data = make_multitask_data(10, noise_std=0.0, generator=torch.Generator().manual_seed(0))
    assert objects_are_allclose(data.targets, contributions_of(data).sum(dim=1))


def test_make_multitask_data_default_noise_std() -> None:
    data = make_multitask_data(100_000, generator=torch.Generator().manual_seed(0))
    noise = data.targets - contributions_of(data).sum(dim=1)
    assert objects_are_allclose(noise.std(), torch.tensor(0.8333), atol=0.01)


def test_make_multitask_data_noise_is_independent_between_tasks() -> None:
    data = make_multitask_data(100_000, generator=torch.Generator().manual_seed(0))
    noise = data.targets - contributions_of(data).sum(dim=1)
    assert objects_are_allclose(torch.corrcoef(noise.T), torch.eye(6), atol=0.02)


def test_make_multitask_data_same_seed() -> None:
    data1 = make_multitask_data(10, generator=torch.Generator().manual_seed(0))
    data2 = make_multitask_data(10, generator=torch.Generator().manual_seed(0))
    assert objects_are_equal(data1.features, data2.features)
    assert objects_are_equal(data1.targets, data2.targets)


@pytest.mark.parametrize("num_samples", [0, -1])
def test_make_multitask_data_incorrect_num_samples(num_samples: int) -> None:
    with pytest.raises(ValueError, match=r"num_samples"):
        make_multitask_data(num_samples)


def test_make_multitask_data_num_samples_not_int() -> None:
    num_samples: Any = 1.5
    with pytest.raises(TypeError, match=r"num_samples"):
        make_multitask_data(num_samples)


@pytest.mark.parametrize("noise_std", [-0.1, float("nan"), float("inf")])
def test_make_multitask_data_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        make_multitask_data(10, noise_std=noise_std)


########################################
#     Tests for add_missing_values     #
########################################


def test_add_missing_values_writes_nan_at_the_marked_positions() -> None:
    data = make_additive_data(20, generator=make_generator())
    output = add_missing_values(data, rate=0.5, generator=make_generator(1))
    assert objects_are_equal(output.features.isnan(), missing_of(output))


def test_add_missing_values_keeps_the_observed_values() -> None:
    data = make_additive_data(20, generator=make_generator())
    output = add_missing_values(data, rate=0.5, generator=make_generator(1))
    assert objects_are_equal(
        output.features[~missing_of(output)], data.features[~missing_of(output)]
    )


def test_add_missing_values_removes_values_at_the_rate() -> None:
    data = make_additive_data(2000, generator=make_generator())
    output = add_missing_values(data, rate=0.2, generator=make_generator(1))
    assert missing_of(output).float().mean().item() == pytest.approx(0.2, abs=0.02)


def test_add_missing_values_zero_rate() -> None:
    data = make_additive_data(4, generator=make_generator())
    output = add_missing_values(data, rate=0.0)
    assert objects_are_equal(output.missing, torch.zeros(4, 5, dtype=torch.bool))


def test_add_missing_values_keeps_the_ground_truth() -> None:
    data = make_additive_data(20, generator=make_generator())
    output = add_missing_values(data, rate=0.5, generator=make_generator(1))
    assert objects_are_equal(output.targets, data.targets)
    assert objects_are_equal(output.contributions, data.contributions)


def test_add_missing_values_keeps_the_missing_values() -> None:
    data = TabularData(
        features=torch.tensor([[torch.nan, 1.0]]),
        targets=torch.zeros(1, 1),
        feature_names=("a", "b"),
        target_names=("y",),
        missing=torch.tensor([[True, False]]),
    )
    output = add_missing_values(data, rate=0.0)
    assert objects_are_equal(output.missing, torch.tensor([[True, False]]))


def test_add_missing_values_without_contributions() -> None:
    data = TabularData(torch.zeros(2, 1), torch.zeros(2, 1), ("a",), ("y",))
    assert add_missing_values(data, rate=0.5).contributions is None


def test_add_missing_values_does_not_mutate_the_data() -> None:
    data = make_additive_data(20, generator=make_generator())
    features = data.features.clone()
    add_missing_values(data, rate=0.5, generator=make_generator(1))
    assert objects_are_equal(data.features, features)
    assert data.missing is None


@pytest.mark.parametrize("device", DEVICES)
def test_add_missing_values_device(device: str) -> None:
    data = TabularData(
        torch.zeros(2, 1, device=device), torch.zeros(2, 1, device=device), ("a",), ("y",)
    )
    output = add_missing_values(data, rate=0.5)
    assert output.features.device == data.features.device
    assert missing_of(output).device == data.features.device


@pytest.mark.parametrize("rate", [-0.1, 1.0, 1.5])
def test_add_missing_values_invalid_rate(rate: float) -> None:
    data = make_additive_data(2, generator=make_generator())
    with pytest.raises(ValueError, match=r"rate"):
        add_missing_values(data, rate=rate)

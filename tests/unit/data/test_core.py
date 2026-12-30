from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.data import TabularData, split_data

NAN = float("nan")


def make_data(**kwargs: Any) -> TabularData:
    arguments: dict[str, Any] = {
        "features": torch.zeros(3, 2),
        "targets": torch.zeros(3, 1),
        "feature_names": ("a", "b"),
        "target_names": ("y",),
    }
    return TabularData(**(arguments | kwargs))


def contributions_of(data: TabularData) -> torch.Tensor:
    r"""Return the contributions of synthetic data, which are always
    given."""
    assert data.contributions is not None
    return data.contributions


def make_real_data() -> TabularData:
    return TabularData(
        features=torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]]),
        targets=torch.zeros(3, 1),
        feature_names=("age", "sex"),
        target_names=("label",),
        class_names=("no", "yes"),
        categories={1: ("a", "b", "c", "d")},
    )


def make_split_data() -> TabularData:
    return TabularData(
        features=torch.ones(4, 2),
        targets=torch.ones(4, 1),
        contributions=torch.ones(4, 2, 1),
        feature_names=("linear", "sine"),
        target_names=("y0",),
    )


def make_data_with_missing() -> TabularData:
    features = torch.tensor([[float("nan"), 1.0], [2.0, float("nan")], [4.0, 0.0]])
    return TabularData(
        features=features,
        targets=torch.zeros(3, 1),
        feature_names=("age", "sex"),
        target_names=("label",),
        missing=torch.isnan(features),
    )


#################################
#     Tests for TabularData     #
#################################


def test_tabular_data_class_names_default() -> None:
    assert make_data().class_names == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"features": torch.zeros(3)}, r"features.ndim"),
        ({"targets": torch.zeros(3)}, r"targets.ndim"),
        ({"targets": torch.zeros(2, 1)}, r"number of targets"),
        ({"feature_names": ("a",)}, r"number of feature names"),
        ({"target_names": ()}, r"number of target names"),
        ({"categories": {2: ("a",)}}, r"column of categories"),
        ({"categories": {-1: ("a",)}}, r"column of categories"),
        ({"features": torch.full((3, 2), NAN)}, r"no mask"),
        ({"missing": torch.ones(3, 2, dtype=torch.bool)}, r"must be NaN"),
        ({"missing": torch.zeros(3, 1, dtype=torch.bool)}, r"missing.shape"),
        ({"missing": torch.zeros(3, 2)}, r"missing.dtype"),
        ({"contributions": torch.zeros(3, 2)}, r"contributions.shape"),
        ({"contributions": torch.zeros(2, 2, 1)}, r"contributions.shape"),
        ({"contributions": torch.zeros(3, 1, 1)}, r"contributions.shape"),
        ({"contributions": torch.zeros(3, 2, 2)}, r"contributions.shape"),
    ],
)
def test_tabular_data_incorrect_shape(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_data(**kwargs)


def test_tabular_data_contributions_default() -> None:
    assert make_data().contributions is None


def test_tabular_data_contributions() -> None:
    contributions = torch.ones(3, 2, 1)
    assert make_data(contributions=contributions).contributions is contributions


def test_tabular_data_missing_default() -> None:
    assert make_data().missing is None


def test_tabular_data_missing() -> None:
    features = torch.tensor([[NAN, 0.0], [0.0, 0.0], [0.0, 0.0]])
    missing = torch.isnan(features)
    assert make_data(features=features, missing=missing).missing is missing


def test_tabular_data_categories_default() -> None:
    assert make_data().categories == {}


def test_tabular_data_categorical_features_default() -> None:
    assert make_data().categorical_features == {}


def test_tabular_data_categorical_features() -> None:
    data = make_data(categories={1: ("a", "b", "c"), 0: ("d",)})
    assert list(data.categorical_features.items()) == [(0, 1), (1, 3)]


def test_tabular_data_numerical_features_default() -> None:
    assert make_data().numerical_features == (0, 1)


def test_tabular_data_numerical_features() -> None:
    assert make_data(categories={0: ("a",)}).numerical_features == (1,)


def test_tabular_data_summary() -> None:
    assert make_data(class_names=("n", "p")).summary() == (
        "TabularData(\n"
        "  (num_examples): 3\n"
        "  (num_features): 2\n"
        "  (num_outputs): 1\n"
        "  (target_names): ('y',)\n"
        "  (class_names): ('n', 'p')\n"
        "  (dtype): torch.float32\n"
        "  (device): cpu\n"
        ")"
    )


################################
#     Tests for split_data     #
################################


def test_split_data() -> None:
    data = make_split_data()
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
    data = make_split_data()
    assert objects_are_equal(split_data(data, (len(data.features),)), [data])


def test_split_data_empty_part() -> None:
    data = make_split_data()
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
    first, second = split_data(make_split_data(), [3, 1])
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
        split_data(make_split_data(), [1])


def test_split_data_negative_size() -> None:
    data = make_split_data()
    with pytest.raises(RuntimeError, match=r"split_with_sizes"):
        split_data(data, [len(data.features) + 1, -1])

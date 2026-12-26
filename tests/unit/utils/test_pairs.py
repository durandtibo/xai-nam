from __future__ import annotations

from typing import Any

import pytest

from xainam.utils.pairs import resolve_pairs

###################################
#     Tests for resolve_pairs     #
###################################


def test_resolve_pairs_all() -> None:
    assert resolve_pairs(4) == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def test_resolve_pairs_all_given() -> None:
    assert resolve_pairs(3, "all") == ((0, 1), (0, 2), (1, 2))


def test_resolve_pairs_unknown_string() -> None:
    with pytest.raises(ValueError, match=r"pairs"):
        resolve_pairs(3, "some")


def test_resolve_pairs_none() -> None:
    with pytest.raises(TypeError, match=r"not iterable"):
        resolve_pairs(3, None)  # ty: ignore[invalid-argument-type]


def test_resolve_pairs_of_one_feature() -> None:
    assert resolve_pairs(1) == ()


def test_resolve_pairs_empty() -> None:
    assert resolve_pairs(3, []) == ()


def test_resolve_pairs_keeps_the_order() -> None:
    assert resolve_pairs(3, [[2, 1], [0, 1]]) == ((2, 1), (0, 1))


@pytest.mark.parametrize("pair", [(0,), (0, 1, 2), (1, 1)])
def test_resolve_pairs_not_two_different_features(pair: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"two different features"):
        resolve_pairs(3, [pair])


@pytest.mark.parametrize("index", [-1, 3])
def test_resolve_pairs_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        resolve_pairs(3, [(0, index)])


def test_resolve_pairs_index_not_integer() -> None:
    pairs: Any = [(0, 1.5)]
    with pytest.raises(TypeError, match=r"feature index"):
        resolve_pairs(3, pairs)


@pytest.mark.parametrize("second", [(0, 1), (1, 0)])
def test_resolve_pairs_duplicate(second: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match=r"more than once"):
        resolve_pairs(3, [(0, 1), second])

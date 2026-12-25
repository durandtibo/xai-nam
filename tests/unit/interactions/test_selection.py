from __future__ import annotations

import pytest
import torch

from xainam.interactions import satisfies_heredity, select_pairs

PAIRS = [(0, 1), (0, 2), (1, 2)]
STRENGTHS = torch.tensor([1.0, 3.0, 2.0])


########################################
#     Tests for satisfies_heredity     #
########################################


@pytest.mark.parametrize(
    ("main_effects", "heredity", "expected"),
    [
        (set(), "none", True),
        (set(), "weak", False),
        ({1}, "weak", True),
        ({0, 1}, "weak", True),
        (set(), "strong", False),
        ({1}, "strong", False),
        ({0, 1}, "strong", True),
    ],
)
def test_satisfies_heredity(main_effects: set[int], heredity: str, expected: bool) -> None:
    assert satisfies_heredity((0, 1), main_effects, heredity=heredity) is expected


def test_satisfies_heredity_unknown() -> None:
    with pytest.raises(ValueError, match=r"heredity"):
        satisfies_heredity((0, 1), {0}, heredity="medium")


##################################
#     Tests for select_pairs     #
##################################


@pytest.mark.parametrize(
    ("num_pairs", "expected"),
    [(0, ()), (1, ((0, 2),)), (3, ((0, 2), (1, 2), (0, 1))), (10, ((0, 2), (1, 2), (0, 1)))],
)
def test_select_pairs_strongest(num_pairs: int, expected: tuple) -> None:
    assert select_pairs(PAIRS, STRENGTHS, num_pairs=num_pairs) == expected


@pytest.mark.parametrize(
    ("heredity", "expected"),
    [("weak", ((1, 2), (0, 1))), ("strong", ())],
)
def test_select_pairs_heredity(heredity: str, expected: tuple) -> None:
    pairs = select_pairs(PAIRS, STRENGTHS, num_pairs=3, main_effects={1}, heredity=heredity)
    assert pairs == expected


def test_select_pairs_ties_keep_the_order() -> None:
    assert select_pairs(PAIRS, torch.ones(3), num_pairs=2) == ((0, 1), (0, 2))


def test_select_pairs_no_candidate() -> None:
    assert select_pairs([], torch.empty(0), num_pairs=2) == ()


@pytest.mark.parametrize("strengths", [torch.ones(2), torch.ones(3, 1)])
def test_select_pairs_wrong_strengths(strengths: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"Expected strengths"):
        select_pairs(PAIRS, strengths, num_pairs=1)


def test_select_pairs_negative_num_pairs() -> None:
    with pytest.raises(ValueError, match=r"num_pairs"):
        select_pairs(PAIRS, STRENGTHS, num_pairs=-1)


def test_select_pairs_unknown_heredity() -> None:
    with pytest.raises(ValueError, match=r"heredity"):
        select_pairs([], torch.empty(0), num_pairs=1, heredity="medium")

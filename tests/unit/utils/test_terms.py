from __future__ import annotations

from typing import Any

import pytest

from xainam.utils.terms import main_effect_terms

#######################################
#     Tests for main_effect_terms     #
#######################################


@pytest.mark.parametrize(("num_features", "expected"), [(1, ((0,),)), (3, ((0,), (1,), (2,)))])
def test_main_effect_terms(num_features: int, expected: tuple[tuple[int, ...], ...]) -> None:
    assert main_effect_terms(num_features) == expected


def test_main_effect_terms_too_small() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        main_effect_terms(0)


def test_main_effect_terms_not_integer() -> None:
    value: Any = 1.5
    with pytest.raises(TypeError, match=r"num_features"):
        main_effect_terms(value)

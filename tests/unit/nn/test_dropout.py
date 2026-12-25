from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.nn import TermDropout

#################################
#     Tests for TermDropout     #
#################################


def test_term_dropout_repr() -> None:
    assert repr(TermDropout(0.25)) == "TermDropout(p=0.25)"


@pytest.mark.parametrize("p", [-0.1, 1.0, 2.0])
def test_term_dropout_invalid_p(p: float) -> None:
    with pytest.raises(ValueError, match=r"p"):
        TermDropout(p)


def test_term_dropout_eval_mode_is_identity() -> None:
    x = torch.ones(4, 3, 2)
    assert objects_are_equal(TermDropout(0.5).eval()(x), torch.ones(4, 3, 2))


def test_term_dropout_zero_probability_is_identity() -> None:
    assert objects_are_equal(TermDropout(0.0)(torch.ones(4, 3, 2)), torch.ones(4, 3, 2))


def test_term_dropout_drops_whole_terms() -> None:
    torch.manual_seed(0)
    output = TermDropout(0.5)(torch.ones(20, 10, 4))
    assert objects_are_equal(output.amin(dim=2), output.amax(dim=2))


def test_term_dropout_rescales_kept_terms() -> None:
    torch.manual_seed(0)
    output = TermDropout(0.75)(torch.ones(20, 10, 1))
    assert objects_are_equal(output.unique(), torch.tensor([0.0, 4.0]))


def test_term_dropout_drops_samples_independently() -> None:
    torch.manual_seed(0)
    output = TermDropout(0.5)(torch.ones(20, 10, 1))
    assert not objects_are_equal(output[0], output[1])


@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 1, 1)])
def test_term_dropout_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        TermDropout(0.5)(torch.zeros(shape))

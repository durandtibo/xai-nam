from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.explain import shape_curves
from xainam.models import NAM, BaseAdditiveModel
from xainam.training import Ensemble

if TYPE_CHECKING:
    from collections.abc import Sequence

##################################
#     Tests for shape_curves     #
##################################


class _Product(BaseAdditiveModel):
    def __init__(self, terms: Sequence[Sequence[int]]) -> None:
        super().__init__(2, terms)

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.stack([input[:, list(t)].prod(dim=1) for t in self.terms], dim=1)[..., None]


def _data() -> torch.Tensor:
    return torch.tensor([[-1.0, 0.0], [1.0, 2.0]])


def test_shape_curves_values() -> None:
    model = _Product([(1,), (0,)])
    model.center(_data())
    curves = shape_curves(model, _data(), num_points=3)
    assert objects_are_equal(
        [(c.feature, c.x, c.y) for c in curves],
        [
            (1, torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[-1.0], [0.0], [1.0]])),
            (0, torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([[-1.0], [0.0], [1.0]])),
        ],
    )


def test_shape_curves_match_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(3, 2, hidden_sizes=(4,), dropout=0.5)
    data = torch.rand(10, 3, generator=make_generator())
    model.center(data)
    curve = shape_curves(model, data, num_points=4)[1]
    inputs = torch.zeros(4, 3)
    inputs[:, 1] = curve.x
    assert objects_are_allclose(curve.y, model.eval()(inputs).contributions[:, 1])


def test_shape_curves_ensemble() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,)) for _ in range(2)])
    ensemble.center(_data())
    assert len(shape_curves(ensemble, _data())) == 2


def test_shape_curves_single_point() -> None:
    model = NAM(2, hidden_sizes=(4,))
    model.center(_data())
    assert objects_are_equal(shape_curves(model, _data(), num_points=1)[0].x, torch.tensor([-1.0]))


@pytest.mark.parametrize("training", [True, False])
def test_shape_curves_restores_the_mode(training: bool) -> None:
    model = NAM(2, hidden_sizes=(4,)).train(training)
    model.center(_data())
    shape_curves(model, _data())
    assert model.training is training


def test_shape_curves_keeps_the_members_in_eval_mode() -> None:
    torch.manual_seed(0)
    members = [NAM(2, hidden_sizes=(4,)).eval() for _ in range(2)]
    ensemble = Ensemble(members)
    ensemble.center(_data())
    shape_curves(ensemble, _data())
    assert not members[0].training
    assert not members[1].training


def test_shape_curves_skips_the_interaction_terms() -> None:
    model = _Product([(0, 1), (1,)])
    model.center(_data())
    curves = shape_curves(model, _data(), num_points=3)
    assert objects_are_equal(
        [(c.feature, c.y) for c in curves], [(1, torch.tensor([[-1.0], [0.0], [1.0]]))]
    )


def test_shape_curves_without_main_effect() -> None:
    model = _Product([(0, 1)])
    model.center(_data())
    assert shape_curves(model, _data()) == []


def test_shape_curves_without_sample() -> None:
    model = _Product([(0,)])
    model.center(_data())
    with pytest.raises(ValueError, match=r"Expected data of shape"):
        shape_curves(model, torch.zeros(0, 2))


def test_shape_curves_of_a_constant_feature() -> None:
    model = _Product([(0,)])
    model.center(_data())
    curve = shape_curves(model, torch.ones(3, 2), num_points=3)[0]
    assert objects_are_equal(curve.x, torch.ones(3))


def test_shape_curves_not_centered() -> None:
    with pytest.raises(RuntimeError, match=r"not centered"):
        shape_curves(NAM(2), _data())


def test_shape_curves_invalid_num_points() -> None:
    with pytest.raises(ValueError, match=r"num_points"):
        shape_curves(NAM(2), _data(), num_points=0)


def test_shape_curves_ignore_missing_values() -> None:
    model = NAM(num_features=1, hidden_sizes=(4,))
    model.enable_missing_values()
    data = torch.tensor([[1.0], [torch.nan], [3.0]])
    model.center(data)
    curve = shape_curves(model, data, num_points=3)[0]
    assert objects_are_equal(curve.x, torch.tensor([1.0, 2.0, 3.0]))

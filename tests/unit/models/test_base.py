from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal
from torch import nn

from tests.helpers import make_generator
from xainam.models import NAM, NBM, AdditiveOutput, BaseAdditiveModel
from xainam.models.base import _validate_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Sum(BaseAdditiveModel):
    r"""Contribution of a term: the sum of its features."""

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.stack([input[:, list(t)].sum(dim=1) for t in self.terms], dim=1)[..., None]


####################################
#     Tests for AdditiveOutput     #
####################################


def test_additive_output_fields() -> None:
    assert AdditiveOutput._fields == ("prediction", "contributions")


#######################################
#     Tests for BaseAdditiveModel     #
#######################################


def test_base_additive_model_attributes() -> None:
    model = _Sum(3, [[0], [1, 2]], 1)
    assert model.num_features == 3
    assert model.num_outputs == 1
    assert model.num_terms == 2
    assert model.terms == ((0,), (1, 2))


def test_base_additive_model_bias_is_zero() -> None:
    assert objects_are_equal(_Sum(2, [(0,)]).bias.detach(), torch.zeros(1))


def test_base_additive_model_forward() -> None:
    model = _Sum(3, [(0,), (1, 2)])
    with torch.no_grad():
        model.bias.fill_(10.0)
    output = model(torch.tensor([[1.0, 2.0, 3.0]]))
    assert objects_are_equal(
        tuple(output), (torch.tensor([[16.0]]), torch.tensor([[[1.0], [5.0]]]))
    )


@pytest.mark.parametrize("shape", [(3,), (2, 4), (2, 3, 1)])
def test_base_additive_model_forward_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(batch_size, 3\)"):
        _Sum(3, [(0,)])(torch.zeros(shape))


def test_base_additive_model_feature_dropout_keeps_additivity() -> None:
    torch.manual_seed(0)
    output = _Sum(4, [(0,), (1,), (2,), (3,)], feature_dropout=0.5)(torch.ones(8, 4))
    assert objects_are_equal(output.prediction, output.contributions.sum(dim=1))


@pytest.mark.parametrize("name", ["num_features", "num_outputs"])
def test_base_additive_model_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_features": 2, "terms": [(0,)], "num_outputs": 1} | {name: 0}
    with pytest.raises(ValueError, match=name):
        _Sum(**kwargs)


def test_base_additive_model_invalid_feature_dropout() -> None:
    with pytest.raises(ValueError, match=r"p"):
        _Sum(2, [(0,)], feature_dropout=1.0)


#####################################
#     Tests for _validate_terms     #
#####################################


def test_validate_terms() -> None:
    assert _validate_terms([[0], (1, 2)], 3) == ((0,), (1, 2))


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ([], r"at least one term"),
        ([()], r"at least one feature index"),
        ([(3,)], r"feature index"),
        ([(-1,)], r"feature index"),
    ],
)
def test_validate_terms_invalid(terms: Sequence[Sequence[int]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_terms(terms, 3)


def test_validate_terms_index_not_int() -> None:
    terms: Any = [(0.5,)]
    with pytest.raises(TypeError, match=r"feature index"):
        _validate_terms(terms, 3)


def _data() -> torch.Tensor:
    return torch.tensor([[1.0, 2.0], [3.0, 6.0]])


###########################################################
#     Tests for switch_off, switch_on and active_terms    #
###########################################################


def test_active_terms_default() -> None:
    assert NAM(3, hidden_sizes=(4,)).active_terms == (0, 1, 2)


@pytest.mark.parametrize(
    ("indices", "expected"), [([2, 0], (1,)), ([1, 1], (0, 2)), ([], (0, 1, 2))]
)
def test_switch_off_active_terms(indices: list[int], expected: tuple[int, ...]) -> None:
    model = NAM(3, hidden_sizes=(4,))
    model.switch_off(indices, torch.zeros(2, 3))
    assert model.active_terms == expected


def test_switch_off_replaces_the_contribution_by_its_mean() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], _data())
    assert objects_are_equal(
        model(_data()).contributions, torch.tensor([[[1.0], [4.0]], [[3.0], [4.0]]])
    )


def test_switch_off_keeps_the_mean_prediction() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([0, 1], _data())
    assert objects_are_equal(model(_data()).prediction.detach(), torch.tensor([[6.0], [6.0]]))


def test_switch_off_does_not_change_the_bias() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], _data())
    assert objects_are_equal(model.bias.detach(), torch.zeros(1))


def test_switch_off_again_updates_the_constant() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], _data())
    model.switch_off([1], _data() + 1.0)
    assert objects_are_equal(model.constants, torch.tensor([[0.0], [5.0]]))


@pytest.mark.parametrize("training", [True, False])
def test_switch_off_restores_the_mode(training: bool) -> None:
    model = _Sum(2, [(0,)]).train(training)
    model.switch_off([0], _data())
    assert model.training is training


def test_switch_off_restores_the_mode_of_each_submodule() -> None:
    model = NAM(2, hidden_sizes=(4,))
    model.shape_module.eval()
    model.switch_off([0], _data())
    assert model.training
    assert not model.shape_module.training


def test_switch_off_restores_the_mode_after_an_error() -> None:
    model = NAM(2, hidden_sizes=(4,))
    # float64 data do not match the float32 weights.
    with pytest.raises(RuntimeError, match=r"expected scalar type"):
        model.switch_off([0], _data().double())
    assert model.training


def test_switch_off_is_saved_in_state_dict() -> None:
    source = _Sum(2, [(0,), (1,)])
    source.switch_off([1], _data())
    target = _Sum(2, [(0,), (1,)])
    target.load_state_dict(source.state_dict())
    assert objects_are_equal(tuple(target(_data())), tuple(source(_data())))


def test_switch_off_without_samples() -> None:
    model = _Sum(2, [(0,)])
    with pytest.raises(ValueError, match=r"Expected data of shape \(num_samples >= 1, 2\)"):
        model.switch_off([0], torch.zeros(0, 2))
    assert model.active_terms == (0,)


def test_switch_off_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected data of shape"):
        _Sum(2, [(0,)]).switch_off([0], torch.zeros(3, 3))


def test_switch_on_restores_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(3, hidden_sizes=(4,))
    x = torch.rand(5, 3, generator=make_generator())
    expected = model(x).prediction
    model.switch_off([1, 2], x)
    model.switch_on([2, 1])
    assert objects_are_equal(model(x).prediction, expected)


def test_switch_on_only_the_given_terms() -> None:
    model = NAM(3, hidden_sizes=(4,))
    model.switch_off([0, 1], torch.zeros(2, 3))
    model.switch_on([1])
    assert model.active_terms == (1, 2)


@pytest.mark.parametrize("index", [-1, 3])
def test_switch_off_out_of_range(index: int) -> None:
    model = NAM(3, hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"term index"):
        model.switch_off([0, index], torch.zeros(2, 3))
    assert model.active_terms == (0, 1, 2)


@pytest.mark.parametrize("index", [-1, 3])
def test_switch_on_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"term index"):
        NAM(3, hidden_sizes=(4,)).switch_on([index])


@pytest.mark.parametrize("index", [1.5, "1"])
def test_validate_term_indices_not_integer(index: Any) -> None:
    with pytest.raises(TypeError, match=r"term index"):
        NAM(3, hidden_sizes=(4,))._validate_term_indices([index])


def test_validate_term_indices_returns_a_list() -> None:
    assert NAM(3, hidden_sizes=(4,))._validate_term_indices(iter([2, 0])) == [2, 0]


def test_rows() -> None:
    parameters = [torch.zeros(2, 3), torch.zeros(2)]
    terms = torch.tensor([1, 0])
    assert objects_are_equal(
        _Sum(2, [(0,), (1,)])._rows(parameters, terms),
        [(parameters[0], terms), (parameters[1], terms)],
    )


def test_intercept_is_the_bias() -> None:
    model = NAM(2, hidden_sizes=(4,))
    assert model.intercept is model.bias


#####################################
#     Tests for term_parameters     #
#####################################


class _VectorTerms(BaseAdditiveModel):
    r"""A model with one parameter per term."""

    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,)])
        self.vector = nn.Parameter(torch.tensor([0.0, 3.0]))

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return (input * self.vector).unsqueeze(-1)

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.vector, torch.tensor([0, 1]))]


class _NoTermParameters(BaseAdditiveModel):
    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def test_term_parameters_are_those_of_the_model() -> None:
    model = _VectorTerms()
    groups = model.term_parameters()
    assert len(groups) == 1
    assert groups[0][0] is model.vector
    assert objects_are_equal(groups[0][1], torch.tensor([0, 1]))


def test_term_parameters_with_missing_values() -> None:
    model = _VectorTerms()
    model.enable_missing_values()
    parameter, terms = model.term_parameters()[1]
    assert parameter is model.missing_values
    assert objects_are_equal(terms, torch.tensor([0, 1]))


def test_term_parameters_does_not_list_shared_parameters() -> None:
    assert len(NBM(num_features=2, num_bases=3, hidden_sizes=(4,)).term_parameters()) == 1


def test_term_parameters_without_term_parameters() -> None:
    assert _NoTermParameters(1, [(0,)]).term_parameters() == []


def test_term_parameters_without_term_parameters_ignores_missing_values() -> None:
    model = _NoTermParameters(1, [(0,)])
    model.enable_missing_values()
    assert model.term_parameters() == []


def test_compute_term_parameters_default() -> None:
    assert _NoTermParameters(1, [(0,)]).compute_term_parameters() == []


##############################################################
#     Tests for _extend_terms and _compute_term_features     #
##############################################################


def test_extend_terms() -> None:
    model = _Sum(2, [(0,)])
    model._extend_terms([(1,), (0, 1)])
    assert model.terms == ((0,), (1,), (0, 1))
    assert model.active_terms == (0, 1, 2)
    assert objects_are_equal(model.constants, torch.zeros(3, 1))


def test_extend_terms_without_term() -> None:
    model = _Sum(2, [(0,)])
    with pytest.raises(ValueError, match=r"at least one term"):
        model._extend_terms([])
    assert model.terms == ((0,),)


def test_compute_term_features() -> None:
    assert objects_are_equal(
        _Sum(3, [(0,), (2, 1)])._compute_term_features(),
        torch.tensor([[True, False, False], [False, True, True]]),
    )

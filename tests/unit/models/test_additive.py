from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import (
    ComputedModel,
    categorical_schema,
    get_shape_module,
    make_generator,
    make_missing_data,
    make_missing_model,
)
from xainam.data import Categorical, Numeric, Schema
from xainam.models import (
    NAM,
    NATT,
    NBM,
    AdditiveModel,
    AdditiveOutput,
    BayesNAM,
    Block,
    DNAMite,
    FeatureTerms,
    SplineNAM,
)
from xainam.models.additive import (
    _schema_config,
    _validate_blocks,
    _validate_terms,
)
from xainam.shapes import BinnedShapeModule, MLPShapeModule, SplineShapeModule
from xainam.tasks import Binary, DiscreteTime, EvidentialRegression, Multiclass, Regression

if TYPE_CHECKING:
    from collections.abc import Sequence

NAN = float("nan")


class _Identity(Block):
    r"""A block whose contributions are the features of its terms."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input[:, [term[0] for term in self.terms]].unsqueeze(-1)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(torch.zeros(len(self.terms)), torch.arange(len(self.terms)))]


class _Handles(_Identity):
    r"""A block that replaces the missing values itself."""

    handles_missing = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.nan_to_num(super().forward(input), nan=7.0)


def _model(*, missing_values: bool = False) -> AdditiveModel:
    blocks = [_Identity([(2,)]), _Identity([(0,), (1,)])]
    return AdditiveModel(Schema.numeric(3), blocks, Regression(), missing_values=missing_values)


class _FeatureValues(ComputedModel):
    r"""A model whose contributions are the features."""

    def __init__(self, *, missing_values: bool = False) -> None:
        super().__init__(2, [(0,), (1,)], missing_values=missing_values)

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


###################################
#     Tests for AdditiveModel     #
###################################


def test_additive_model_terms_are_those_of_the_blocks() -> None:
    assert _model().terms == ((2,), (0,), (1,))


def test_additive_model_concatenates_the_blocks() -> None:
    output = _model()(torch.tensor([[1.0, 2.0, 3.0]]))
    assert objects_are_equal(output.contributions, torch.tensor([[[3.0], [1.0], [2.0]]]))
    assert objects_are_equal(output.outputs.detach(), torch.tensor([[6.0]]))


def test_additive_model_accepts_an_iterable_of_blocks() -> None:
    assert AdditiveModel(Schema.numeric(1), iter([_Identity([(0,)])]), Regression()).num_terms == 1


def test_additive_model_weights_are_shifted() -> None:
    indices = [terms for _, terms in _model().weights()]
    assert objects_are_equal(indices, [torch.tensor([0]), torch.tensor([1, 2])])


def test_additive_model_blocks() -> None:
    blocks = [_Identity([(0,)])]
    assert AdditiveModel(Schema.numeric(1), blocks, Regression())._blocks() == blocks


def test_additive_model_without_block() -> None:
    with pytest.raises(ValueError, match=r"at least one term"):
        AdditiveModel(Schema.numeric(2), [], Regression())


def test_additive_model_feature_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        AdditiveModel(Schema.numeric(2), [_Identity([(2,)])], Regression())


def test_additive_model_wrong_number_of_outputs() -> None:
    model = AdditiveModel(Schema.numeric(2), [_Identity([(0,)])], task=Regression(2))
    with pytest.raises(ValueError, match=r"Expected contributions of shape \(batch_size, 1, 2\)"):
        model(torch.zeros(3, 2))


def test_additive_model_missing_values() -> None:
    model = _model(missing_values=True)
    with torch.no_grad():
        assert model.missing_values is not None
        model.missing_values.fill_(9.0)
    x = torch.tensor([[NAN, 2.0, 3.0]])
    output = model(x, missing=x.isnan())
    assert objects_are_equal(output.contributions.detach(), torch.tensor([[[3.0], [9.0], [2.0]]]))


def test_additive_model_block_that_handles_missing_values() -> None:
    blocks = [_Handles([(0,)]), _Identity([(1,)])]
    model = AdditiveModel(Schema.numeric(2), blocks, Regression(), missing_values=True)
    x = torch.tensor([[NAN, NAN]])
    output = model(x, missing=x.isnan())
    assert objects_are_equal(output.contributions.detach(), torch.tensor([[[7.0], [0.0]]]))


def test_additive_model_without_missing_values() -> None:
    output = _model()(torch.tensor([[1.0, 2.0, NAN]]))
    assert torch.isnan(output.contributions[0, 0]).all()


def test_additive_model_private_compute_contributions_hides_the_missing_values() -> None:
    model = _model(missing_values=True)
    result = model._compute_contributions(torch.tensor([[NAN, 2.0, 3.0]]))
    assert objects_are_equal(result, torch.tensor([[[3.0], [0.0], [2.0]]]))


def test_additive_model_invalid_feature_dropout() -> None:
    value: Any = 1.0
    with pytest.raises(ValueError, match=r"p"):
        AdditiveModel(Schema.numeric(1), [_Identity([(0,)])], Regression(), term_dropout=value)


def test_additive_model_state_dict_round_trip() -> None:
    torch.manual_seed(0)
    source = AdditiveModel(
        Schema.numeric(2), [FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1))], Regression()
    )
    target = AdditiveModel(
        Schema.numeric(2), [FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1))], Regression()
    )
    target.load_state_dict(source.state_dict())
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_equal(tuple(target(x)), tuple(source(x)))


class _Sum(ComputedModel):
    r"""Contribution of a term: the sum of its features."""

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.stack([input[:, list(t)].sum(dim=1) for t in self.terms], dim=1)[..., None]


####################################
#     Tests for AdditiveOutput     #
####################################


def test_additive_output_fields() -> None:
    assert AdditiveOutput._fields == ("outputs", "contributions")


#######################################
#     Tests for AdditiveModel     #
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
    output = _Sum(4, [(0,), (1,), (2,), (3,)], term_dropout=0.5)(torch.ones(8, 4))
    assert objects_are_equal(output.outputs, output.contributions.sum(dim=1))


@pytest.mark.parametrize("name", ["num_features", "num_outputs"])
def test_base_additive_model_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_features": 2, "terms": [(0,)], "num_outputs": 1} | {name: 0}
    with pytest.raises(ValueError, match=name):
        _Sum(**kwargs)


def test_base_additive_model_invalid_feature_dropout() -> None:
    with pytest.raises(ValueError, match=r"p"):
        _Sum(2, [(0,)], term_dropout=1.0)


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
    assert NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)).active_terms == (0, 1, 2)


@pytest.mark.parametrize(
    ("indices", "expected"), [([2, 0], (1,)), ([1, 1], (0, 2)), ([], (0, 1, 2))]
)
def test_switch_off_active_terms(indices: list[int], expected: tuple[int, ...]) -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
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
    assert objects_are_equal(model(_data()).outputs.detach(), torch.tensor([[6.0], [6.0]]))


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
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    get_shape_module(model, MLPShapeModule).eval()
    model.switch_off([0], _data())
    assert model.training
    assert not get_shape_module(model, MLPShapeModule).training


def test_switch_off_restores_the_mode_after_an_error() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    error = RuntimeError("interrupted")
    with (
        patch.object(NAM, "_compute_terms", side_effect=error),
        pytest.raises(RuntimeError, match=r"interrupted"),
    ):
        model.switch_off([0], _data())
    assert model.training


def test_switch_off_is_saved_in_state_dict() -> None:
    source = _Sum(2, [(0,), (1,)])
    source.switch_off([1], _data())
    target = _Sum(2, [(0,), (1,)])
    target.load_state_dict(source.state_dict())
    assert objects_are_equal(tuple(target(_data())), tuple(source(_data())))


def test_switch_off_without_samples() -> None:
    model = _Sum(2, [(0,)])
    with pytest.raises(ValueError, match=r"Expected features of shape \(num_samples >= 1, 2\)"):
        model.switch_off([0], torch.zeros(0, 2))
    assert model.active_terms == (0,)


def test_switch_off_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        _Sum(2, [(0,)]).switch_off([0], torch.zeros(3, 3))


def test_switch_on_restores_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    x = torch.rand(5, 3, generator=make_generator())
    expected = model(x).outputs
    model.switch_off([1, 2], x)
    model.switch_on([2, 1])
    assert objects_are_equal(model(x).outputs, expected)


def test_switch_on_only_the_given_terms() -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    model.switch_off([0, 1], torch.zeros(2, 3))
    model.switch_on([1])
    assert model.active_terms == (1, 2)


@pytest.mark.parametrize("index", [-1, 3])
def test_switch_off_out_of_range(index: int) -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"term index"):
        model.switch_off([0, index], torch.zeros(2, 3))
    assert model.active_terms == (0, 1, 2)


@pytest.mark.parametrize("index", [-1, 3])
def test_switch_on_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"term index"):
        NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)).switch_on([index])


@pytest.mark.parametrize("index", [1.5, "1"])
def test_validate_term_indices_not_integer(index: Any) -> None:
    with pytest.raises(TypeError, match=r"term index"):
        NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))._validate_term_indices([index])


def test_validate_term_indices_returns_a_list() -> None:
    assert NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))._validate_term_indices(
        iter([2, 0])
    ) == [2, 0]


def test_intercept_is_the_bias() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert model.intercept is model.bias


#####################################
#     Tests for weights     #
#####################################


class _NoTermParameters(ComputedModel):
    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def test_weights_are_those_of_the_blocks() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    expected = model._blocks()[0].weights()
    assert [id(p) for p, _ in model.weights()] == [id(p) for p, _ in expected]


def test_weights_with_missing_values() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), missing_values=True)
    parameter, terms = model.weights()[-1]
    assert parameter is model.missing_values
    assert objects_are_equal(terms, torch.tensor([0, 1]))


def test_weights_offsets_the_terms_of_the_blocks() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    assert objects_are_equal(model.weights()[-1][1], torch.tensor([2]))


def test_weights_does_not_list_shared_parameters() -> None:
    assert (
        len(
            NBM(
                schema=Schema.numeric(2), task=Regression(), num_bases=3, hidden_sizes=(4,)
            ).weights()
        )
        == 1
    )


def test_weights_without_term_parameters() -> None:
    assert _NoTermParameters(1, [(0,)]).weights() == []


def test_weights_without_term_parameters_ignores_missing_values() -> None:
    model = _NoTermParameters(1, [(0,)], missing_values=True)
    assert model.weights() == []


############################################
#     Tests for _compute_term_features     #
############################################


def test_compute_term_features() -> None:
    assert objects_are_equal(
        _Sum(3, [(0,), (2, 1)])._compute_term_features(),
        torch.tensor([[True, False, False], [False, True, True]]),
    )


################################
#     Tests for initialize     #
################################


class _Recorder(Block):
    r"""A block that records what it is initialized with."""

    def initialize(
        self, features: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> None:
        self.received = (features, generator)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def test_initialize_passes_the_features_to_every_block() -> None:
    blocks = [_Recorder([(0,)]), _Recorder([(1,)])]
    features, generator = torch.zeros(3, 2), make_generator()
    AdditiveModel(Schema.numeric(2), blocks, Regression()).initialize(features, generator=generator)
    # The blocks receive the scaled features: a constant feature is mapped to -1.
    assert objects_are_equal(blocks[0].received[0], torch.full((3, 2), -1.0))
    assert blocks[0].received[1] is generator
    assert objects_are_equal(blocks[1].received[0], torch.full((3, 2), -1.0))


@pytest.mark.parametrize("features", [torch.zeros(3), torch.zeros(3, 4), torch.zeros(0, 3)])
def test_initialize_invalid_features(features: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"shape|samples"):
        _model().initialize(features)


def test_initialize_twice_raises_and_keeps_the_predictions() -> None:
    torch.manual_seed(0)
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).eval()
    x = torch.rand(8, 2, generator=make_generator())
    model.initialize(x)
    expected = model(x).outputs
    with pytest.raises(RuntimeError, match=r"The NAM is already initialized"):
        model.initialize(10 * x)
    assert objects_are_equal(model(x).outputs, expected)


def test_additive_model_structural_parameters() -> None:
    model = _model()
    parameters = model.structural_parameters()
    assert len(parameters) == 1
    assert parameters[0] is model.bias


class _Doubled(NAM):
    def transform_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        return contributions * 2


def test_transform_contributions_is_the_identity() -> None:
    contributions = torch.ones(2, 3, 1)
    assert (
        NAM(schema=Schema.numeric(3), task=Regression()).transform_contributions(contributions)
        is contributions
    )


def test_transform_contributions_changes_the_contributions() -> None:
    torch.manual_seed(0)
    model = _Doubled(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).eval()
    x = torch.ones(1, 2)
    assert objects_are_allclose(model(x).contributions, model._compute_contributions(x) * 2)


def test_transform_contributions_is_applied_to_the_missing_values() -> None:
    model = _Doubled(
        schema=Schema.numeric(1), task=Regression(), hidden_sizes=(4,), missing_values=True
    ).eval()
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(1.0)
    x = torch.tensor([[NAN]])
    output = model(x, missing=x.isnan())
    assert objects_are_equal(output.contributions, torch.tensor([[[2.0]]]))


def test_transform_contributions_is_applied_before_switch_off() -> None:
    torch.manual_seed(0)
    model = _Doubled(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).eval()
    x = torch.rand(5, 2, generator=torch.Generator().manual_seed(0))
    means = model(x).contributions.mean(dim=0)
    model.switch_off([0], x)
    assert objects_are_allclose(model.constants[0], means[0].detach())


################################
#     Tests for copy_terms     #
################################


def _nam(seed: int, **kwargs: Any) -> NAM:
    torch.manual_seed(seed)
    return NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,), **kwargs).eval()


def test_copy_terms_copies_the_contributions_of_the_shared_terms() -> None:
    source, target = _nam(0), _nam(1, pairs=[(0, 1)])
    target.copy_terms(source)
    x = torch.ones(2, 3)
    assert objects_are_equal(target(x).contributions[:, :3], source(x).contributions)


def test_copy_terms_does_not_change_the_other_terms() -> None:
    source, target = _nam(0), _nam(1, pairs=[(0, 1)])
    x = torch.ones(2, 3)
    before = target(x).contributions[:, 3].detach().clone()
    target.copy_terms(source)
    assert objects_are_equal(target(x).contributions[:, 3].detach(), before)


def test_copy_terms_from_a_source_that_is_not_initialized_keeps_the_scaling() -> None:
    source, target = _nam(0), _nam(1)
    target.initialize(torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]]))
    target.copy_terms(source)
    assert objects_are_equal(target.scaler.data_range, torch.tensor([10.0, 10.0, 10.0]))
    assert target.initialized


def test_copy_terms_copies_the_bias() -> None:
    source, target = _nam(0), _nam(1)
    with torch.no_grad():
        source.bias.fill_(2.0)
    target.copy_terms(source)
    assert objects_are_equal(target.bias.detach(), torch.tensor([2.0]))


def test_copy_terms_copies_the_switched_off_terms() -> None:
    source, target = _nam(0), _nam(1, pairs=[(0, 1)])
    source.switch_off([1], torch.zeros(2, 3))
    target.copy_terms(source)
    assert target.active_terms == (0, 2, 3)
    assert objects_are_equal(target.constants[:3], source.constants)


def test_copy_terms_copies_the_missing_values() -> None:
    source = _nam(0, missing_values=True)
    target = _nam(1, pairs=[(0, 1)], missing_values=True)
    assert source.missing_values is not None
    with torch.no_grad():
        source.missing_values.fill_(3.0)
    target.copy_terms(source)
    assert target.missing_values is not None
    assert objects_are_equal(
        target.missing_values.detach(), torch.tensor([[3.0], [3.0], [3.0], [0.0]])
    )


def test_copy_terms_does_not_modify_the_source() -> None:
    source, target = _nam(0), _nam(1)
    before = {key: value.clone() for key, value in source.state_dict().items()}
    target.copy_terms(source)
    assert objects_are_equal(dict(source.state_dict()), before)


@pytest.mark.parametrize(("num_features", "num_outputs"), [(4, 1), (3, 2)])
def test_copy_terms_incompatible_sizes(num_features: int, num_outputs: int) -> None:
    with pytest.raises(ValueError, match=r"Expected a model"):
        _nam(0).copy_terms(
            NAM(Schema.numeric(num_features), Regression(num_outputs), hidden_sizes=(4,))
        )


def test_copy_terms_missing_values_only_in_the_source() -> None:
    with pytest.raises(ValueError, match=r"handles the missing values"):
        _nam(0).copy_terms(_nam(1, missing_values=True))


def test_copy_terms_without_matching_block() -> None:
    with pytest.raises(ValueError, match=r"no block matching the terms"):
        _nam(0).copy_terms(_nam(1, pairs=[(0, 1)]))


def test_copy_terms_incompatible_shapes() -> None:
    with pytest.raises(RuntimeError, match=r"size mismatch"):
        _nam(0).copy_terms(NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(5,)))


def test_match_blocks() -> None:
    source, target = _nam(0), _nam(1, pairs=[(0, 1)])
    [(offset, block, source_offset, source_block)] = target._match_blocks(source)
    assert offset == 0
    assert block is target.blocks[0]
    assert source_offset == 0
    assert source_block is source.blocks[0]


def test_matching_terms() -> None:
    assert _nam(1, pairs=[(0, 1)])._matching_terms(_nam(0)) == [(0, 0), (1, 1), (2, 2)]


def test_additive_model_block_that_is_not_a_term_block() -> None:
    with pytest.raises(TypeError, match=r"block"):
        AdditiveModel(Schema.numeric(2), [nn.Linear(2, 2)], Regression())  # ty: ignore[invalid-argument-type]


def test_additive_model_block_with_the_wrong_number_of_outputs() -> None:
    block = FeatureTerms([(0,)], MLPShapeModule(1, 1, 2, hidden_sizes=(4,)))
    with pytest.raises(ValueError, match=r"Expected blocks with 1 outputs"):
        AdditiveModel(Schema.numeric(2), [block], Regression())


@pytest.mark.parametrize("terms", [[(0,), (0,)], [(0, 1), (1, 0)]])
def test_additive_model_duplicate_terms(terms: list) -> None:
    with pytest.raises(ValueError, match=r"already have a term"):
        AdditiveModel(Schema.numeric(2), [_Identity(terms[:1]), _Identity(terms[1:])], Regression())


def test_additive_model_pairs() -> None:
    model = AdditiveModel(Schema.numeric(3), [_Identity([(0,), (2, 1), (0, 1, 2)])], Regression())
    assert model.pairs == ((2, 1),)


######################################
#     Tests for _validate_blocks     #
######################################


def test_validate_blocks_without_number_of_outputs() -> None:
    _validate_blocks([_Identity([(0,)])], 3)


def test_validate_blocks_wrong_number_of_outputs() -> None:
    block = FeatureTerms([(0,)], MLPShapeModule(1, 1, 2, hidden_sizes=(4,)))
    with pytest.raises(ValueError, match=r"has 2"):
        _validate_blocks([block], 1)


@pytest.mark.parametrize("pairs", [[(0, 2)], [(1, 0)], []])
def test_additive_model_load_state_dict_with_other_terms(pairs: list) -> None:
    source = _nam(0, pairs=[(0, 1)])
    target = _nam(1, pairs=pairs)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.load_state_dict(source.state_dict())
    assert objects_are_equal(dict(target.state_dict()), before)


def test_additive_model_load_state_dict_nested_in_a_module_with_other_terms() -> None:
    source = nn.Sequential(_nam(0, pairs=[(0, 1)]))
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        nn.Sequential(_nam(1, pairs=[(0, 2)])).load_state_dict(source.state_dict())


def test_additive_model_load_state_dict_without_the_terms() -> None:
    state = _nam(0).state_dict()
    del state["saved_config"]
    with pytest.raises(RuntimeError, match=r"Missing key.*config"):
        _nam(1).load_state_dict(state)


#######################################################
#     Tests for AdditiveModel._add_missing_values     #
#######################################################


def test_add_missing_values() -> None:
    model = NAM(Schema.numeric(2), Regression(3), pairs="all", hidden_sizes=(2,))
    model._add_missing_values()
    assert objects_are_equal(model.missing_values, nn.Parameter(torch.zeros(3, 3)))
    assert objects_are_equal(
        model.term_features, torch.tensor([[True, False], [False, True], [True, True]])
    )


def _handling(*, missing_values: bool = True) -> AdditiveModel:
    r"""Create a model whose second block handles the missing values."""
    return AdditiveModel(
        Schema.numeric(2),
        [
            FeatureTerms([(0,)], MLPShapeModule(1, 1, 1, hidden_sizes=(2,))),
            FeatureTerms([(1,)], BinnedShapeModule(1, 1, num_bins=4, embedding_dim=2)),
        ],
        Regression(),
        missing_values=missing_values,
    )


def test_add_missing_values_only_for_the_replaced_terms() -> None:
    assert objects_are_equal(_handling().missing_values, nn.Parameter(torch.zeros(1, 1)))


def test_add_missing_values_replaced_terms() -> None:
    assert objects_are_equal(_handling().replaced_terms, torch.tensor([0]))


def test_compute_missing_contributions_of_handled_terms_are_zero() -> None:
    model = _handling()
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(2.0)
    assert objects_are_equal(
        model._compute_missing_contributions().detach(), torch.tensor([[2.0], [0.0]])
    )


def test_weights_lists_the_missing_values_of_the_replaced_terms() -> None:
    model = _handling()
    parameter, terms = model.weights()[-1]
    assert parameter is model.missing_values
    assert objects_are_equal(terms, torch.tensor([0]))


def test_weights_without_replaced_term() -> None:
    model = AdditiveModel(
        Schema.numeric(1),
        [FeatureTerms([(0,)], BinnedShapeModule(1, 1, num_bins=4, embedding_dim=2))],
        Regression(),
        missing_values=True,
    )
    assert all(parameter is not model.missing_values for parameter, _ in model.weights())


def test_copy_terms_copies_the_missing_values_of_the_replaced_terms() -> None:
    source, target = _handling(), _handling()
    assert source.missing_values is not None
    with torch.no_grad():
        source.missing_values.fill_(3.0)
    target.copy_terms(source)
    assert objects_are_equal(target.missing_values, nn.Parameter(torch.tensor([[3.0]])))


##################################################
#     Tests for AdditiveModel._compute_terms     #
##################################################


def test_compute_terms_replaces_the_terms_of_the_missing_features() -> None:
    model = _FeatureValues(missing_values=True)
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.copy_(torch.tensor([[5.0], [7.0]]))
    assert objects_are_equal(
        model._compute_terms(
            torch.tensor([[float("nan"), 2.0]]), missing=torch.tensor([[True, False]])
        ),
        torch.tensor([[[5.0], [2.0]]]),
    )


def test_compute_terms_without_missing_values_keeps_nan() -> None:
    contributions = _FeatureValues()._compute_terms(torch.tensor([[float("nan"), 2.0]]))
    assert objects_are_equal(contributions, torch.tensor([[[float("nan")], [2.0]]]), equal_nan=True)


def test_compute_terms_does_not_replace_the_switched_off_terms() -> None:
    model = _FeatureValues()
    model.switch_off([0], torch.tensor([[4.0, 0.0]]))
    assert objects_are_equal(
        model._compute_terms(torch.tensor([[1.0, 2.0]])), torch.tensor([[[1.0], [2.0]]])
    )


##############################
#     Tests for the mask     #
##############################


def _masked() -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return features and a mask of one missing value."""
    features = torch.rand(4, 3, generator=make_generator())
    missing = torch.zeros(4, 3, dtype=torch.bool)
    missing[1, 0] = True
    return features, missing


@pytest.mark.parametrize(("missing_values", "expected"), [(False, False), (True, True)])
def test_additive_model_handles_missing(missing_values: bool, expected: bool) -> None:
    assert (
        NAM(
            schema=Schema.numeric(2), task=Regression(), missing_values=missing_values
        ).handles_missing
        is expected
    )


def test_additive_model_handles_missing_all_blocks() -> None:
    assert DNAMite(schema=Schema.numeric(2), task=Regression()).handles_missing


def test_additive_model_handles_missing_some_blocks() -> None:
    assert not NATT(
        categorical_schema(2, {1: 2}),
        Regression(),
    ).handles_missing


def test_additive_model_mask_ignores_the_masked_values() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,), missing_values=True)
    features, missing = _masked()
    nan_features = torch.where(missing, torch.nan, features)
    assert objects_are_equal(model(features, missing=missing), model(nan_features, missing=missing))


@pytest.mark.parametrize("missing_values", [True, False])
def test_additive_model_nan_without_mask_gives_nan(missing_values: bool) -> None:
    model = NAM(
        schema=Schema.numeric(3),
        task=Regression(),
        hidden_sizes=(4,),
        missing_values=missing_values,
    )
    features, _ = _masked()
    features[2, 1] = torch.nan
    contributions = model(features).contributions.detach()
    expected = torch.zeros(4, 3, 1, dtype=torch.bool)
    expected[2, 1] = True
    assert objects_are_equal(contributions.isnan(), expected)


def test_additive_model_nan_without_mask_in_a_block_that_handles_missing_values() -> None:
    model = AdditiveModel(Schema.numeric(2), [_Handles([(0,)]), _Identity([(1,)])], Regression())
    output = model(torch.tensor([[NAN, 1.0]]))
    assert objects_are_equal(
        output.contributions.detach(), torch.tensor([[[NAN], [1.0]]]), equal_nan=True
    )


def test_additive_model_mask_does_not_modify_input() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,), missing_values=True)
    features, missing = _masked()
    expected = features.clone()
    model(features, missing=missing)
    assert objects_are_equal(features, expected)


def test_additive_model_mask_without_missing_values() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"NAM does not handle missing values"):
        model(torch.zeros(4, 3), missing=torch.zeros(4, 3, dtype=torch.bool))


@pytest.mark.parametrize(
    ("missing", "match"),
    [
        (torch.zeros(4, 2, dtype=torch.bool), r"missing.shape"),
        (torch.zeros(4, 3), r"missing.dtype"),
    ],
)
def test_additive_model_incorrect_mask(missing: torch.Tensor, match: str) -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,), missing_values=True)
    with pytest.raises(ValueError, match=match):
        model(torch.zeros(4, 3), missing=missing)


def test_apply_missing() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,), missing_values=True)
    output = model._apply_missing(torch.ones(1, 2), torch.tensor([[True, False]]))
    assert objects_are_equal(output, torch.tensor([[torch.nan, 1.0]]), equal_nan=True)


def test_apply_missing_without_missing_values() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        model._apply_missing(torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.bool))


def test_additive_model_initialize_mask() -> None:
    features, missing = _masked()
    features = torch.where(missing, torch.nan, features)
    torch.manual_seed(0)
    model = SplineNAM(schema=Schema.numeric(3), task=Regression())
    model.initialize(features, missing=missing)
    torch.manual_seed(0)
    expected = SplineNAM(schema=Schema.numeric(3), task=Regression())
    expected.initialize(features, missing=features.isnan())
    assert objects_are_equal(model.state_dict(), expected.state_dict())


def test_additive_model_initialize_incorrect_mask() -> None:
    features, missing = _masked()
    with pytest.raises(ValueError, match=r"must be NaN"):
        NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,)).initialize(
            features, missing=missing
        )


#################################################
#     Tests for the masks of missing values     #
#################################################


def test_switch_off_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    expected = model(x, missing=missing).contributions.detach().mean(dim=0)
    assert objects_are_allclose(switch_off_constants(model, x, missing=missing), expected)


def test_switch_off_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        switch_off_constants(model, x, missing=torch.zeros(8, 2, dtype=torch.bool))


def test_switch_off_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        switch_off_constants(model, x, missing=torch.ones(8, 2, dtype=torch.bool))


def switch_off_constants(
    model: AdditiveModel, data: torch.Tensor, *, missing: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Switch off all the terms and return their constants."""
    model.switch_off([0, 1], data, batch_size=3, missing=missing)
    return model.constants.clone()


def test_compute_terms_sets_the_terms_of_unmasked_nan_to_nan() -> None:
    model = _FeatureValues(missing_values=True)
    contributions = model._compute_terms(torch.tensor([[float("nan"), 2.0]]))
    assert objects_are_equal(
        contributions.detach(), torch.tensor([[[float("nan")], [2.0]]]), equal_nan=True
    )


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_forward_not_floating_point(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        NAM(schema=Schema.numeric(2), task=Regression())(torch.zeros(3, 2, dtype=dtype))


##############################################################
#     Tests for AdditiveModel.compute_mean_contributions     #
##############################################################


def test_compute_mean_contributions() -> None:
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    assert objects_are_equal(
        _FeatureValues().compute_mean_contributions(data), torch.tensor([[2.0], [4.0]])
    )


def test_compute_mean_contributions_empty_data() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        _FeatureValues().compute_mean_contributions(torch.zeros(0, 2))


def test_compute_mean_contributions_one_sample() -> None:
    assert objects_are_equal(
        _FeatureValues().compute_mean_contributions(torch.tensor([[1.0, 2.0]])),
        torch.tensor([[1.0], [2.0]]),
    )


def test_compute_mean_contributions_promotes_to_float32() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    assert _FeatureValues().compute_mean_contributions(data).dtype == torch.float32


def test_compute_mean_contributions_of_a_float64_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert _FeatureValues().double().compute_mean_contributions(data).dtype == torch.float64


def test_compute_mean_contributions_uses_the_dtype_of_the_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert _FeatureValues().compute_mean_contributions(data).dtype == torch.float32


def test_compute_mean_contributions_ignores_dropout() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), dropout=0.5)
    data = torch.rand(8, 2, generator=make_generator())
    result = model.compute_mean_contributions(data)
    assert objects_are_allclose(result, model.eval()(data).contributions.mean(dim=0).detach())


def test_compute_mean_contributions_does_not_track_the_gradient() -> None:
    result = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).compute_mean_contributions(
        torch.zeros(3, 2)
    )
    assert not result.requires_grad


@pytest.mark.parametrize("training", [True, False])
def test_compute_mean_contributions_restores_the_mode(training: bool) -> None:
    model = _FeatureValues().train(training)
    model.compute_mean_contributions(torch.zeros(3, 2))
    assert model.training is training


@pytest.mark.parametrize("device", get_available_devices())
def test_compute_mean_contributions_device(device: str) -> None:
    result = (
        _FeatureValues().to(device).compute_mean_contributions(torch.zeros(3, 2, device=device))
    )
    assert result.device == torch.zeros(1, device=device).device


@pytest.mark.parametrize("batch_size", [1, 3, 10, 100])
def test_compute_mean_contributions_batch_size(batch_size: int) -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
    data = torch.rand(10, 3, generator=make_generator())
    assert objects_are_allclose(
        model.compute_mean_contributions(data, batch_size=batch_size),
        model.compute_mean_contributions(data),
    )


def test_compute_mean_contributions_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_mean_contributions(
            torch.zeros(2, 3), batch_size=0
        )


#########################################################
#     Tests for AdditiveModel.compute_contributions     #
#########################################################


@pytest.mark.parametrize("batch_size", [1, 3, 10, 100])
def test_compute_contributions(batch_size: int) -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,), dropout=0.5).eval()
    data = torch.rand(10, 3, generator=make_generator())
    with torch.no_grad():
        expected = model(data).contributions
    assert objects_are_allclose(model.compute_contributions(data, batch_size=batch_size), expected)


def test_compute_contributions_restores_the_mode() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), dropout=0.5).train()
    model.compute_contributions(torch.zeros(4, 3), batch_size=2)
    assert model.training


def test_compute_contributions_has_no_gradient() -> None:
    output = NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
        torch.zeros(4, 3)
    )
    assert not output.requires_grad


def test_compute_contributions_without_rows() -> None:
    output = NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
        torch.zeros(0, 3)
    )
    assert output.shape == (0, 3, 1)


@pytest.mark.parametrize(("batch_size", "error"), [(0, ValueError), (2.0, TypeError)])
def test_compute_contributions_invalid_batch_size(batch_size: int, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"batch_size"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
            torch.zeros(2, 3), batch_size=batch_size
        )


#############################################
#     Tests for AdditiveModel._sum_rows     #
#############################################


def test_sum_rows() -> None:
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert objects_are_equal(AdditiveModel._sum_rows(values), torch.tensor([4.0, 6.0]))


def test_sum_rows_promotes_to_float32() -> None:
    assert AdditiveModel._sum_rows(torch.ones(2, 1, dtype=torch.float16)).dtype == torch.float32


def test_sum_rows_keeps_float64() -> None:
    assert AdditiveModel._sum_rows(torch.ones(2, 1, dtype=torch.float64)).dtype == torch.float64


######################################################################
#     Tests for the masks of AdditiveModel.compute_contributions     #
######################################################################


def test_compute_contributions_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    assert objects_are_allclose(
        model.compute_contributions(x, batch_size=3, missing=missing),
        model(x, missing=missing).contributions.detach(),
    )


def test_compute_contributions_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        model.compute_contributions(x, batch_size=3, missing=torch.zeros(8, 2, dtype=torch.bool))


def test_compute_contributions_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        model.compute_contributions(x, batch_size=3, missing=torch.ones(8, 2, dtype=torch.bool))


def test_compute_mean_contributions_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    assert objects_are_allclose(
        model.compute_mean_contributions(x, batch_size=3, missing=missing),
        model(x, missing=missing).contributions.detach().mean(dim=0),
    )


def test_compute_mean_contributions_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        model.compute_mean_contributions(
            x, batch_size=3, missing=torch.zeros(8, 2, dtype=torch.bool)
        )


def test_compute_mean_contributions_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        model.compute_mean_contributions(
            x, batch_size=3, missing=torch.ones(8, 2, dtype=torch.bool)
        )


def test_compute_mean_contributions_nan_without_mask() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        make_missing_model().compute_mean_contributions(x)


def test_compute_contributions_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(torch.zeros(4, 2))


def test_compute_contributions_integer_features() -> None:
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
            torch.zeros(4, 3, dtype=torch.long)
        )


#################################################
#     Tests for AdditiveModel._compute_mean     #
#################################################


@pytest.mark.parametrize("batch_size", [1, 2, 10])
def test_compute_mean(batch_size: int) -> None:
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    mean = _FeatureValues()._compute_mean(
        lambda values, _: values.unsqueeze(-1), data, batch_size=batch_size, missing=None
    )
    assert objects_are_equal(mean, torch.tensor([[3.0], [6.0]]))


def test_compute_mean_gives_the_batches_of_the_mask() -> None:
    mask = torch.tensor([[True, False], [False, False], [False, True]])
    mean = _FeatureValues()._compute_mean(
        lambda _, missing: torch.as_tensor(missing).float().unsqueeze(-1),
        torch.zeros(3, 2),
        batch_size=2,
        missing=mask,
    )
    assert objects_are_allclose(mean, torch.tensor([[0.3333333333333333], [0.3333333333333333]]))


######################################################
#     Tests for AdditiveModel._compute_raw_terms     #
######################################################


def test_compute_raw_terms_ignores_the_switched_off_terms() -> None:
    model = _FeatureValues()
    model.switch_off([0], torch.zeros(2, 2))
    x = torch.tensor([[1.0, 2.0]])
    assert objects_are_equal(model._compute_raw_terms(x, None), torch.tensor([[[1.0], [2.0]]]))


def test_compute_raw_terms_applies_the_mask() -> None:
    model = _FeatureValues(missing_values=True)
    output = model._compute_raw_terms(torch.tensor([[1.0, 2.0]]), torch.tensor([[True, False]]))
    assert objects_are_equal(output.detach(), torch.tensor([[[0.0], [2.0]]]))


def test_compute_raw_terms_mask_without_missing_values() -> None:
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        _FeatureValues()._compute_raw_terms(torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))


##################################################
#     Tests for the scaling of AdditiveModel     #
##################################################


def _raw() -> torch.Tensor:
    return torch.tensor([[10.0, 100.0], [20.0, 300.0]])


def test_initialized_before_initialize() -> None:
    assert not _FeatureValues().initialized


def test_initialized_after_initialize() -> None:
    model = _FeatureValues()
    model.initialize(_raw())
    assert model.initialized


def test_forward_before_initialize_does_not_scale() -> None:
    assert objects_are_equal(_FeatureValues()(_raw()).contributions, _raw().unsqueeze(-1))


def test_forward_scales_the_features() -> None:
    model = _FeatureValues()
    model.initialize(_raw())
    expected = torch.tensor([[[-1.0], [-1.0]], [[1.0], [1.0]]])
    assert objects_are_equal(model(_raw()).contributions, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_scale_converts_to_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    model = _FeatureValues()
    model.initialize(_raw())
    assert model._scale(_raw().to(dtype)).dtype == torch.float32


def test_forward_keeps_a_large_offset_of_float64_features() -> None:
    model = _FeatureValues()
    model.initialize(_raw().double() + 1.7e9)
    expected = torch.tensor([[[-1.0], [-1.0]], [[1.0], [1.0]]])
    assert objects_are_allclose(model(_raw().double() + 1.7e9).contributions, expected)


def test_initialize_with_a_feature_without_observed_value() -> None:
    x = torch.tensor([[float("nan"), 1.0]])
    with pytest.raises(ValueError, match=r"no observed value"):
        _FeatureValues().initialize(x, missing=x.isnan())


def test_copy_terms_copies_the_scaling() -> None:
    source, target = _nam(0), _nam(1)
    source.initialize(torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]]))
    target.copy_terms(source)
    assert objects_are_equal(target.scaler.state_dict(), source.scaler.state_dict())


def test_switch_off_computes_the_means_of_the_scaled_model() -> None:
    model = _FeatureValues()
    model.initialize(_raw())
    model.switch_off([0, 1], torch.tensor([[20.0, 300.0]]))
    assert objects_are_equal(model.constants, torch.tensor([[1.0], [1.0]]))


def test_validate_handles_missing() -> None:
    _FeatureValues(missing_values=True)._validate_handles_missing()


def test_validate_handles_missing_without_missing_values() -> None:
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        _FeatureValues()._validate_handles_missing()


#################################
#     Tests for _find_block     #
#################################


def test_find_block_returns_the_first_block_of_the_class() -> None:
    blocks = [_Recorder([(0,)]), _Recorder([(1,)])]
    assert (
        AdditiveModel(Schema.numeric(2), blocks, Regression())._find_block(_Recorder) is blocks[0]
    )


def test_find_block_without_a_block_of_the_class() -> None:
    model = AdditiveModel(Schema.numeric(1), [_Recorder([(0,)])], Regression())
    with pytest.raises(StopIteration, match=r"^$"):
        model._find_block(FeatureTerms)


###########################################
#     Tests for _missing_values_error     #
###########################################


def test_missing_values_error() -> None:
    error = _FeatureValues()._missing_values_error()
    assert isinstance(error, ValueError)
    assert "_FeatureValues does not handle missing values" in str(error)


#############################
#     Tests for predict     #
#############################


def _dropout_model() -> NAM:
    torch.manual_seed(0)
    return NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(8,), dropout=0.5)


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_predict(batch_size: int) -> None:
    model = _dropout_model()
    x = torch.rand(7, 2, generator=make_generator())
    prediction = model.predict(x, batch_size=batch_size)
    assert objects_are_allclose(prediction, model.eval()(x).outputs)


def test_predict_restores_the_training_mode() -> None:
    model = _dropout_model()
    model.predict(torch.zeros(3, 2))
    assert model.training


def test_predict_has_no_gradient() -> None:
    assert not _dropout_model().predict(torch.zeros(3, 2)).requires_grad


def test_predict_without_row() -> None:
    assert _dropout_model().predict(torch.zeros(0, 2)).shape == (0, 1)


def test_predict_with_a_mask() -> None:
    model = NAM(
        schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,), missing_values=True
    ).eval()
    x = torch.tensor([[float("nan"), 0.0]])
    assert objects_are_equal(
        model.predict(x, missing=x.isnan()), model(x, missing=x.isnan()).outputs
    )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_predict_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        _dropout_model().predict(torch.zeros(3, 2), batch_size=batch_size)


def test_predict_wrong_width() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _dropout_model().predict(torch.zeros(3, 3))


def test_evaluate_batches_selects_from_the_output() -> None:
    values = _dropout_model()._evaluate_batches(
        torch.zeros(3, 2), lambda output: 2 * output.outputs, batch_size=2, missing=None
    )
    assert values.shape == (3, 1)


##################################
#     Tests for the task     #
##################################


def test_additive_model_is_not_a_task() -> None:
    task: Any = 1
    with pytest.raises(TypeError, match=r"task"):
        NAM(Schema.numeric(2), task)


def test_additive_model_num_outputs_of_the_task() -> None:
    assert NAM(Schema.numeric(2), Multiclass(3), hidden_sizes=(4,)).num_outputs == 3


def test_intercept_goes_through_the_activation_of_the_task() -> None:
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,))
    assert objects_are_equal(model.intercept, EvidentialRegression().activate_intercept(model.bias))


def test_activate_contributions() -> None:
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,))
    values = torch.zeros(1, 2, 4)
    assert objects_are_equal(
        model.activate_contributions(values), EvidentialRegression().activate(values)
    )


def test_forward_activates_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,))
    assert (model(torch.rand(5, 2)).contributions[..., 1:] > 0).all()


def test_predict_is_the_mean_of_the_task() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Binary(), hidden_sizes=(4,)).eval()
    x = torch.rand(5, 2)
    assert objects_are_allclose(model.predict(x), torch.sigmoid(model(x).outputs))


def test_compute_outputs_is_on_the_link_scale() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Binary(), hidden_sizes=(4,)).eval()
    x = torch.rand(5, 2)
    assert objects_are_allclose(model.compute_outputs(x, batch_size=2), model(x).outputs)


def test_initialize_with_targets_sets_the_intercept() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    model.initialize(torch.rand(4, 2), torch.full((4, 1), 3.0))
    assert objects_are_equal(model.intercept.detach(), torch.tensor([3.0]))


def test_initialize_keeps_a_frozen_bias() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    model.bias.requires_grad_(False)
    model.initialize(torch.rand(4, 2), torch.full((4, 1), 3.0))
    assert objects_are_equal(model.bias.detach(), torch.tensor([0.0]))


def test_initialize_with_invalid_targets_does_not_modify_the_model() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        model.initialize(torch.rand(4, 2), torch.full((4, 1), float("nan")))
    assert not model.initialized


def test_initialize_task() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(
        model._initialize_task(torch.zeros(2, 2), torch.tensor([[1.0], [3.0]])),
        torch.tensor([2.0]),
    )


def test_initialize_task_wrong_number_of_targets() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected 4 targets but received 3"):
        model._initialize_task(torch.zeros(4, 2), torch.zeros(3, 1))


def test_copy_terms_of_another_task() -> None:
    source = NAM(Schema.numeric(2), Binary(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected a model of the task Regression"):
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).copy_terms(source)


def test_copy_terms_copies_the_state_of_the_task() -> None:
    source = NAM(Schema.numeric(2), DiscreteTime(num_eval_times=2), hidden_sizes=(4,))
    target = NAM(Schema.numeric(2), DiscreteTime(num_eval_times=2), hidden_sizes=(4,))
    source.task.initialize(torch.tensor([[1.0, 1.0], [2.0, 1.0]]))
    target.copy_terms(source)
    assert objects_are_equal(dict(target.task.state_dict()), dict(source.task.state_dict()))


def test_copy_terms_keeps_the_task_of_an_uninitialized_source() -> None:
    source = NAM(Schema.numeric(2), DiscreteTime(num_eval_times=2), hidden_sizes=(4,))
    target = NAM(Schema.numeric(2), DiscreteTime(num_eval_times=2), hidden_sizes=(4,))
    target.task.initialize(torch.tensor([[1.0, 1.0], [2.0, 1.0]]))
    target.copy_terms(source)
    assert target.task.initialized


def test_state_dict_does_not_load_into_another_task() -> None:
    source = NAM(Schema.numeric(2), Binary(), hidden_sizes=(4,))
    with pytest.raises(RuntimeError, match=r"task"):
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).load_state_dict(source.state_dict())


def test_additive_model_roughness_concatenates_the_blocks() -> None:
    torch.manual_seed(0)
    spline = SplineShapeModule(2, 1, num_knots=4)
    model = AdditiveModel(
        Schema.numeric(3),
        [
            FeatureTerms([(0, 1)], MLPShapeModule(1, 2, 1, hidden_sizes=(4,))),
            FeatureTerms([(0,), (2,)], spline),
        ],
        Regression(),
    )
    expected = torch.cat([torch.zeros(1), spline.roughness().sum(dim=1)])
    assert objects_are_allclose(model.roughness(), expected)


def test_additive_model_kl_sums_the_blocks() -> None:
    torch.manual_seed(0)
    model = BayesNAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert objects_are_allclose(model.kl(), block.kl())


def test_additive_model_kl_without_variational_layer() -> None:
    assert objects_are_equal(
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).kl(), torch.tensor(0.0)
    )


def test_additive_model_has_no_gates() -> None:
    assert NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).gates() is None


####################################
#     Tests for _schema_config     #
####################################


def test_schema_config() -> None:
    schema = Schema([Numeric("age", nullable=True), Categorical("city", ("a", "b"))])
    assert _schema_config(schema) == [["age", True, None], ["city", False, ["a", "b"]]]


def test_additive_model_schema() -> None:
    assert NAM(Schema.numeric(3), Regression()).schema == Schema.numeric(3)


def test_additive_model_schema_not_a_schema() -> None:
    schema: Any = 3
    with pytest.raises(TypeError, match=r"schema"):
        NAM(schema, Regression())


def test_additive_model_load_state_dict_of_another_schema() -> None:
    source = NAM(Schema([Numeric("age")]), Regression(), hidden_sizes=(4,))
    target = NAM(Schema([Numeric("income")]), Regression(), hidden_sizes=(4,))
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.load_state_dict(source.state_dict())

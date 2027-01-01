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
    as_table,
    categorical_schema,
    get_shape_module,
    make_generator,
    make_missing_data,
    make_missing_model,
)
from xainam.data import Categorical, Numeric, Schema
from xainam.models import (
    NAM,
    NBM,
    AdditiveModel,
    AdditiveOutput,
    BayesNAM,
    Block,
    FeatureTerms,
)
from xainam.models.additive import (
    _schema_config,
    _validate_blocks,
    _validate_terms,
)
from xainam.shapes import MLPShapeModule, SplineShapeModule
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


def _model(*, nullable: bool = False) -> AdditiveModel:
    blocks = [_Identity([(2,)]), _Identity([(0,), (1,)])]
    return AdditiveModel(Schema.numeric(3, nullable=nullable), blocks, Regression())


class _FeatureValues(ComputedModel):
    r"""A model whose contributions are the features."""

    def __init__(self, *, nullable: bool = False) -> None:
        super().__init__(2, [(0,), (1,)], nullable=nullable)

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
    model = _model(nullable=True)
    with torch.no_grad():
        assert model.missing_effects is not None
        model.missing_effects.fill_(9.0)
    x = torch.tensor([[NAN, 2.0, 3.0]])
    output = model(x)
    assert objects_are_equal(output.contributions.detach(), torch.tensor([[[3.0], [9.0], [2.0]]]))


def test_additive_model_nan_in_a_feature_that_is_not_nullable() -> None:
    output = _model()(torch.tensor([[1.0, 2.0, NAN]]))
    assert torch.isnan(output.contributions).any()


def test_additive_model_private_block_values_replaces_nan_by_zero() -> None:
    values = _model()._block_values(torch.tensor([[NAN, 2.0, 3.0]]))
    assert objects_are_equal(values[:, :1], torch.zeros(1, 1))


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
    model.switch_off(indices, as_table(model, torch.zeros(2, 3)))
    assert model.active_terms == expected


def test_switch_off_replaces_the_contribution_by_its_mean() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], as_table(model, _data()))
    assert objects_are_equal(
        model(_data()).contributions, torch.tensor([[[1.0], [4.0]], [[3.0], [4.0]]])
    )


def test_switch_off_keeps_the_mean_prediction() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([0, 1], as_table(model, _data()))
    assert objects_are_equal(model(_data()).outputs.detach(), torch.tensor([[6.0], [6.0]]))


def test_switch_off_does_not_change_the_bias() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], as_table(model, _data()))
    assert objects_are_equal(model.bias.detach(), torch.zeros(1))


def test_switch_off_again_updates_the_constant() -> None:
    model = _Sum(2, [(0,), (1,)])
    model.switch_off([1], as_table(model, _data()))
    model.switch_off([1], as_table(model, _data() + 1.0))
    assert objects_are_equal(model.constants, torch.tensor([[0.0], [5.0]]))


@pytest.mark.parametrize("training", [True, False])
def test_switch_off_restores_the_mode(training: bool) -> None:
    model = _Sum(2, [(0,)]).train(training)
    model.switch_off([0], as_table(model, _data()))
    assert model.training is training


def test_switch_off_restores_the_mode_of_each_submodule() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    get_shape_module(model, MLPShapeModule).eval()
    model.switch_off([0], as_table(model, _data()))
    assert model.training
    assert not get_shape_module(model, MLPShapeModule).training


def test_switch_off_restores_the_mode_after_an_error() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    error = RuntimeError("interrupted")
    with (
        patch.object(NAM, "_compute_terms", side_effect=error),
        pytest.raises(RuntimeError, match=r"interrupted"),
    ):
        model.switch_off([0], as_table(model, _data()))
    assert model.training


def test_switch_off_is_saved_in_state_dict() -> None:
    source = _Sum(2, [(0,), (1,)])
    source.switch_off([1], as_table(source, _data()))
    target = _Sum(2, [(0,), (1,)])
    target.load_state_dict(source.state_dict())
    assert objects_are_equal(tuple(target(_data())), tuple(source(_data())))


def test_switch_off_without_samples() -> None:
    model = _Sum(2, [(0,)])
    with pytest.raises(ValueError, match=r"Expected features of shape \(num_samples >= 1, 2\)"):
        model.switch_off([0], as_table(model, torch.zeros(0, 2)))
    assert model.active_terms == (0,)


def test_switch_off_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected data with the schema"):
        _Sum(2, [(0,)]).switch_off([0], as_table(Schema.numeric(3), torch.zeros(3, 3)))


def test_switch_on_restores_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    x = torch.rand(5, 3, generator=make_generator())
    expected = model(x).outputs
    model.switch_off([1, 2], as_table(model, x))
    model.switch_on([2, 1])
    assert objects_are_equal(model(x).outputs, expected)


def test_switch_on_only_the_given_terms() -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    model.switch_off([0, 1], as_table(model, torch.zeros(2, 3)))
    model.switch_on([1])
    assert model.active_terms == (1, 2)


@pytest.mark.parametrize("index", [-1, 3])
def test_switch_off_out_of_range(index: int) -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"term index"):
        model.switch_off([0, index], as_table(model, torch.zeros(2, 3)))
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
    model = NAM(Schema.numeric(2, nullable=True), Regression(), hidden_sizes=(4,))
    parameter, terms = model.weights()[-1]
    assert parameter is model.missing_effects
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
    model = _NoTermParameters(1, [(0,)])
    assert model.weights() == []


################################
#     Tests for initialize     #
################################


class _Recorder(Block):
    r"""A block that records what it is initialized with."""

    def initialize(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self.received = (values, generator, observed)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def test_initialize_passes_the_features_to_every_block() -> None:
    blocks = [_Recorder([(0,)]), _Recorder([(1,)])]
    features, generator = torch.zeros(3, 2), make_generator()
    AdditiveModel(Schema.numeric(2), blocks, Regression()).initialize(
        as_table(Schema.numeric(2), features), generator=generator
    )
    # The blocks receive the scaled features: a constant feature is mapped to -1.
    assert objects_are_equal(blocks[0].received[0], torch.full((3, 2), -1.0))
    assert blocks[0].received[1] is generator
    assert objects_are_equal(blocks[1].received[0], torch.full((3, 2), -1.0))
    assert objects_are_equal(blocks[0].received[2], torch.ones(3, 2, dtype=torch.bool))


@pytest.mark.parametrize("features", [torch.zeros(3), torch.zeros(3, 4), torch.zeros(0, 3)])
def test_initialize_invalid_features(features: torch.Tensor) -> None:
    with pytest.raises(
        ValueError, match=r"features.ndim|number of features|Expected features of shape"
    ):
        _model().initialize(as_table(_model(), features))


def test_initialize_twice_raises_and_keeps_the_predictions() -> None:
    torch.manual_seed(0)
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).eval()
    x = torch.rand(8, 2, generator=make_generator())
    model.initialize(as_table(model, x))
    expected = model(x).outputs
    with pytest.raises(RuntimeError, match=r"The NAM is already initialized"):
        model.initialize(as_table(model, 10 * x))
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
        schema=Schema.numeric(1, nullable=True), task=Regression(), hidden_sizes=(4,)
    ).eval()
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.fill_(1.0)
    x = torch.tensor([[NAN]])
    output = model(x)
    assert objects_are_equal(output.contributions, torch.tensor([[[2.0]]]))


def test_transform_contributions_is_applied_before_switch_off() -> None:
    torch.manual_seed(0)
    model = _Doubled(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).eval()
    x = torch.rand(5, 2, generator=torch.Generator().manual_seed(0))
    means = model(x).contributions.mean(dim=0)
    model.switch_off([0], as_table(model, x))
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
    target.initialize(as_table(target, torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]])))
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
    source.switch_off([1], as_table(source, torch.zeros(2, 3)))
    target.copy_terms(source)
    assert target.active_terms == (0, 2, 3)
    assert objects_are_equal(target.constants[:3], source.constants)


def test_copy_terms_copies_the_missing_values() -> None:
    schema = Schema.numeric(3, nullable=True)
    source = NAM(schema, Regression(), hidden_sizes=(4,))
    target = NAM(schema, Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    assert source.missing_effects is not None
    with torch.no_grad():
        source.missing_effects.fill_(3.0)
    target.copy_terms(source)
    assert target.missing_effects is not None
    assert objects_are_equal(
        target.missing_effects.detach(), torch.tensor([[3.0], [3.0], [3.0], [0.0]])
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


##################################################
#     Tests for AdditiveModel._compute_terms     #
##################################################


def test_compute_terms_replaces_the_terms_of_the_missing_features() -> None:
    model = _FeatureValues(nullable=True)
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.copy_(torch.tensor([[5.0], [7.0]]))
    x = torch.tensor([[float("nan"), 2.0]])
    assert objects_are_equal(
        model._compute_terms(torch.nan_to_num(x), x.isnan()),
        torch.tensor([[[5.0], [2.0]]]),
    )


def test_compute_terms_does_not_replace_the_switched_off_terms() -> None:
    model = _FeatureValues()
    model.switch_off([0], as_table(model, torch.tensor([[4.0, 0.0]])))
    assert objects_are_equal(
        model._compute_terms(torch.tensor([[1.0, 2.0]]), torch.zeros(1, 2, dtype=torch.bool)),
        torch.tensor([[[1.0], [2.0]]]),
    )


#################################################
#     Tests for the NaN of the forward pass     #
#################################################


def _masked() -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return features and a mask of one missing value."""
    features = torch.rand(4, 3, generator=make_generator())
    missing = torch.zeros(4, 3, dtype=torch.bool)
    missing[1, 0] = True
    return features, missing


def test_additive_model_nan_in_a_numerical_feature_gives_nan_in_its_term() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
    features = torch.rand(4, 3, generator=make_generator())
    features[2, 1] = torch.nan
    expected = torch.zeros(4, 3, 1, dtype=torch.bool)
    expected[2, 1] = True
    assert objects_are_equal(model(features).contributions.detach().isnan(), expected)


def test_additive_model_missing_values_do_not_modify_input() -> None:
    model = NAM(schema=Schema.numeric(3, nullable=True), task=Regression(), hidden_sizes=(4,))
    features, _ = _masked()
    expected = features.clone()
    model(features)
    assert objects_are_equal(features, expected)


def test_additive_model_initialize_ignores_missing_values() -> None:
    features = torch.tensor([[0.0], [NAN], [2.0]])
    model = NAM(schema=Schema.numeric(1, nullable=True), task=Regression(), hidden_sizes=(4,))
    model.initialize(as_table(model, features))
    assert torch.isfinite(model(features).outputs).all()


########################################
#     Tests for the missing values     #
########################################


def test_switch_off_with_missing_values() -> None:
    model = make_missing_model()
    x, _ = make_missing_data()
    expected = model(x).contributions.detach().mean(dim=0)
    assert objects_are_allclose(switch_off_constants(model, x), expected)


def switch_off_constants(model: AdditiveModel, data: torch.Tensor) -> torch.Tensor:
    r"""Switch off all the terms and return their constants."""
    model.switch_off([0, 1], as_table(model, data), batch_size=3)
    return model.constants.clone()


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
        _FeatureValues().compute_mean_contributions(as_table(_FeatureValues(), data)),
        torch.tensor([[2.0], [4.0]]),
    )


def test_compute_mean_contributions_empty_data() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        _FeatureValues().compute_mean_contributions(as_table(_FeatureValues(), torch.zeros(0, 2)))


def test_compute_mean_contributions_one_sample() -> None:
    assert objects_are_equal(
        _FeatureValues().compute_mean_contributions(
            as_table(_FeatureValues(), torch.tensor([[1.0, 2.0]]))
        ),
        torch.tensor([[1.0], [2.0]]),
    )


def test_compute_mean_contributions_promotes_to_float32() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    assert (
        _FeatureValues().compute_mean_contributions(as_table(_FeatureValues(), data)).dtype
        == torch.float32
    )


def test_compute_mean_contributions_of_a_float64_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert (
        _FeatureValues()
        .double()
        .compute_mean_contributions(as_table(_FeatureValues().double(), data))
        .dtype
        == torch.float64
    )


def test_compute_mean_contributions_uses_the_dtype_of_the_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert (
        _FeatureValues().compute_mean_contributions(as_table(_FeatureValues(), data)).dtype
        == torch.float32
    )


def test_compute_mean_contributions_ignores_dropout() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), dropout=0.5)
    data = torch.rand(8, 2, generator=make_generator())
    result = model.compute_mean_contributions(as_table(model, data))
    assert objects_are_allclose(result, model.eval()(data).contributions.mean(dim=0).detach())


def test_compute_mean_contributions_does_not_track_the_gradient() -> None:
    result = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).compute_mean_contributions(
        as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)), torch.zeros(3, 2))
    )
    assert not result.requires_grad


@pytest.mark.parametrize("training", [True, False])
def test_compute_mean_contributions_restores_the_mode(training: bool) -> None:
    model = _FeatureValues().train(training)
    model.compute_mean_contributions(as_table(model, torch.zeros(3, 2)))
    assert model.training is training


@pytest.mark.parametrize("device", get_available_devices())
def test_compute_mean_contributions_device(device: str) -> None:
    result = (
        _FeatureValues()
        .to(device)
        .compute_mean_contributions(
            as_table(_FeatureValues().to(device), torch.zeros(3, 2, device=device))
        )
    )
    assert result.device == torch.zeros(1, device=device).device


@pytest.mark.parametrize("batch_size", [1, 3, 10, 100])
def test_compute_mean_contributions_batch_size(batch_size: int) -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
    data = torch.rand(10, 3, generator=make_generator())
    assert objects_are_allclose(
        model.compute_mean_contributions(as_table(model, data), batch_size=batch_size),
        model.compute_mean_contributions(as_table(model, data)),
    )


def test_compute_mean_contributions_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_mean_contributions(
            as_table(NAM(schema=Schema.numeric(3), task=Regression()), torch.zeros(2, 3)),
            batch_size=0,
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
    assert objects_are_allclose(
        model.compute_contributions(as_table(model, data), batch_size=batch_size), expected
    )


def test_compute_contributions_restores_the_mode() -> None:
    model = NAM(schema=Schema.numeric(3), task=Regression(), dropout=0.5).train()
    model.compute_contributions(as_table(model, torch.zeros(4, 3)), batch_size=2)
    assert model.training


def test_compute_contributions_has_no_gradient() -> None:
    output = NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
        as_table(NAM(schema=Schema.numeric(3), task=Regression()), torch.zeros(4, 3))
    )
    assert not output.requires_grad


def test_compute_contributions_without_rows() -> None:
    output = NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
        as_table(NAM(schema=Schema.numeric(3), task=Regression()), torch.zeros(0, 3))
    )
    assert output.shape == (0, 3, 1)


@pytest.mark.parametrize(("batch_size", "error"), [(0, ValueError), (2.0, TypeError)])
def test_compute_contributions_invalid_batch_size(batch_size: int, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"batch_size"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
            as_table(NAM(schema=Schema.numeric(3), task=Regression()), torch.zeros(2, 3)),
            batch_size=batch_size,
        )


###############################################################################
#     Tests for the missing values of AdditiveModel.compute_contributions     #
###############################################################################


def test_compute_contributions_with_missing_values() -> None:
    model = make_missing_model()
    x, _ = make_missing_data()
    assert objects_are_allclose(
        model.compute_contributions(as_table(model, x), batch_size=3),
        model(x).contributions.detach(),
    )


def test_compute_mean_contributions_with_missing_values() -> None:
    model = make_missing_model()
    x, _ = make_missing_data()
    assert objects_are_allclose(
        model.compute_mean_contributions(as_table(model, x), batch_size=3),
        model(x).contributions.detach().mean(dim=0),
    )


def test_compute_mean_contributions_nan_not_nullable() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"is not nullable"):
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).compute_mean_contributions(
            as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)), x)
        )


def test_compute_contributions_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"number of features"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
            as_table(NAM(schema=Schema.numeric(3), task=Regression()), torch.zeros(4, 2))
        )


def test_compute_contributions_integer_features() -> None:
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        NAM(schema=Schema.numeric(3), task=Regression()).compute_contributions(
            as_table(
                NAM(schema=Schema.numeric(3), task=Regression()),
                torch.zeros(4, 3, dtype=torch.long),
            )
        )


######################################################
#     Tests for AdditiveModel._compute_raw_terms     #
######################################################


def test_compute_raw_terms_ignores_the_switched_off_terms() -> None:
    model = _FeatureValues()
    model.switch_off([0], as_table(model, torch.zeros(2, 2)))
    x = torch.tensor([[1.0, 2.0]])
    assert objects_are_equal(model._compute_raw_terms(x), torch.tensor([[[1.0], [2.0]]]))


##################################################
#     Tests for the scaling of AdditiveModel     #
##################################################


def _raw() -> torch.Tensor:
    return torch.tensor([[10.0, 100.0], [20.0, 300.0]])


def test_initialized_before_initialize() -> None:
    assert not _FeatureValues().initialized


def test_initialized_after_initialize() -> None:
    model = _FeatureValues()
    model.initialize(as_table(model, _raw()))
    assert model.initialized


def test_forward_before_initialize_does_not_scale() -> None:
    assert objects_are_equal(_FeatureValues()(_raw()).contributions, _raw().unsqueeze(-1))


def test_forward_scales_the_features() -> None:
    model = _FeatureValues()
    model.initialize(as_table(model, _raw()))
    expected = torch.tensor([[[-1.0], [-1.0]], [[1.0], [1.0]]])
    assert objects_are_equal(model(_raw()).contributions, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_scale_converts_to_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    model = _FeatureValues()
    model.initialize(as_table(model, _raw()))
    assert model._scale(_raw().to(dtype)).dtype == torch.float32


def test_forward_keeps_a_large_offset_of_float64_features() -> None:
    model = _FeatureValues()
    model.initialize(as_table(model, _raw().double() + 1.7e9))
    expected = torch.tensor([[[-1.0], [-1.0]], [[1.0], [1.0]]])
    assert objects_are_allclose(model(_raw().double() + 1.7e9).contributions, expected)


def test_initialize_with_a_feature_without_observed_value() -> None:
    x = torch.tensor([[float("nan"), 1.0]])
    with pytest.raises(ValueError, match=r"no observed value"):
        _FeatureValues(nullable=True).initialize(as_table(_FeatureValues(nullable=True), x))


def test_copy_terms_copies_the_scaling() -> None:
    source, target = _nam(0), _nam(1)
    source.initialize(as_table(source, torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]])))
    target.copy_terms(source)
    assert objects_are_equal(target.scaler.state_dict(), source.scaler.state_dict())


def test_switch_off_computes_the_means_of_the_scaled_model() -> None:
    model = _FeatureValues()
    model.initialize(as_table(model, _raw()))
    model.switch_off([0, 1], as_table(model, torch.tensor([[20.0, 300.0]])))
    assert objects_are_equal(model.constants, torch.tensor([[1.0], [1.0]]))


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
    prediction = model.predict(as_table(model, x), batch_size=batch_size)
    assert objects_are_allclose(prediction, model.eval()(x).outputs)


def test_predict_restores_the_training_mode() -> None:
    model = _dropout_model()
    model.predict(as_table(model, torch.zeros(3, 2)))
    assert model.training


def test_predict_has_no_gradient() -> None:
    assert not _dropout_model().predict(as_table(_dropout_model(), torch.zeros(3, 2))).requires_grad


def test_predict_without_row() -> None:
    assert _dropout_model().predict(as_table(_dropout_model(), torch.zeros(0, 2))).shape == (0, 1)


def test_predict_with_missing_values() -> None:
    model = NAM(
        schema=Schema.numeric(2, nullable=True), task=Regression(), hidden_sizes=(4,)
    ).eval()
    x = torch.tensor([[float("nan"), 0.0]])
    assert objects_are_equal(model.predict(as_table(model, x)), model(x).outputs)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_predict_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        _dropout_model().predict(
            as_table(_dropout_model(), torch.zeros(3, 2)), batch_size=batch_size
        )


def test_predict_wrong_width() -> None:
    with pytest.raises(ValueError, match=r"number of features"):
        _dropout_model().predict(as_table(_dropout_model(), torch.zeros(3, 3)))


def test_evaluate_data_selects_from_the_output() -> None:
    model = _dropout_model()
    values = model._evaluate_data(
        as_table(model, torch.zeros(3, 2)), lambda output: 2 * output.outputs, batch_size=2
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
    assert objects_are_allclose(model.predict(as_table(model, x)), torch.sigmoid(model(x).outputs))


def test_compute_outputs_is_on_the_link_scale() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Binary(), hidden_sizes=(4,)).eval()
    x = torch.rand(5, 2)
    assert objects_are_allclose(
        model.compute_outputs(as_table(model, x), batch_size=2), model(x).outputs
    )


def test_initialize_with_targets_sets_the_intercept() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    model.initialize(as_table(model, torch.rand(4, 2), torch.full((4, 1), 3.0)))
    assert objects_are_equal(model.intercept.detach(), torch.tensor([3.0]))


def test_initialize_keeps_a_frozen_bias() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    model.bias.requires_grad_(False)
    model.initialize(as_table(model, torch.rand(4, 2), torch.full((4, 1), 3.0)))
    assert objects_are_equal(model.bias.detach(), torch.tensor([0.0]))


def test_initialize_with_invalid_targets_does_not_modify_the_model() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        model.initialize(as_table(model, torch.rand(4, 2), torch.full((4, 1), float("nan"))))
    assert not model.initialized


def test_initialize_task() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(
        model._initialize_task(torch.tensor([[1.0], [3.0]])),
        torch.tensor([2.0]),
    )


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


#####################################################
#     Tests for AdditiveModel._add_missing_rule     #
#####################################################


def test_add_missing_rule_pads_the_columns_of_the_terms() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    assert objects_are_equal(model.term_columns, torch.tensor([[0, 0], [1, 1], [0, 1]]))


def test_add_missing_rule_nullable_columns() -> None:
    model = NAM(categorical_schema(2, {}, nullable=True), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(model.nullable_columns, torch.tensor([True, True]))


def test_add_missing_rule_replaced_terms() -> None:
    schema = Schema([Numeric("a"), Numeric("b", nullable=True)])
    model = NAM(schema, Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    assert objects_are_equal(model.replaced_terms, torch.tensor([1, 2]))


def test_add_missing_rule_without_nullable_feature() -> None:
    assert NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).missing_effects is None


def test_add_missing_rule_buffers_are_not_saved() -> None:
    assert "term_columns" not in NAM(Schema.numeric(2), Regression()).state_dict()


#######################################################
#     Tests for AdditiveModel._apply_missing_rule     #
#######################################################


def _pair_model() -> NAM:
    r"""Create a model of two main effects and a pair, with ``a`` not
    nullable and constants equal to 2, 3 for the terms with ``b``."""
    schema = Schema([Numeric("a"), Numeric("b", nullable=True)])
    model = NAM(schema, Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.copy_(torch.tensor([[2.0], [3.0]]))
    return model


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        ([False, False], [1.0, 1.0, 1.0]),
        ([False, True], [1.0, 2.0, 3.0]),
        ([True, False], [float("nan"), 1.0, float("nan")]),
        ([True, True], [float("nan"), 2.0, float("nan")]),
    ],
)
def test_apply_missing_rule(missing: list[bool], expected: list[float]) -> None:
    output = _pair_model()._apply_missing_rule(torch.ones(1, 3, 1), torch.tensor([missing]))
    assert objects_are_equal(output.detach().flatten(), torch.tensor(expected), equal_nan=True)


def test_apply_missing_rule_pair_with_two_nullable_features() -> None:
    schema = Schema.numeric(2, nullable=True)
    model = NAM(schema, Regression(), hidden_sizes=(4,), pairs=[(0, 1)])
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.copy_(torch.tensor([[2.0], [3.0], [4.0]]))
    missing = torch.tensor([[True, False], [False, True], [True, True]])
    output = model._apply_missing_rule(torch.ones(3, 3, 1), missing)
    assert objects_are_equal(output[:, 2].detach(), torch.tensor([[4.0], [4.0], [4.0]]))


#################################################
#     Tests for AdditiveModel._block_values     #
#################################################


def test_block_values() -> None:
    x = torch.tensor([[float("nan"), 2.0]])
    assert objects_are_equal(_FeatureValues()._block_values(x), torch.tensor([[0.0, 2.0]]))


def test_block_values_does_not_modify_input() -> None:
    x = torch.tensor([[float("nan"), 2.0]])
    _FeatureValues()._block_values(x)
    assert x[0, 0].isnan()


##################################################################
#     Tests for AdditiveModel._compute_missing_contributions     #
##################################################################


def test_compute_missing_contributions_without_nullable_feature() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert objects_are_equal(model._compute_missing_contributions(), torch.zeros(2, 1))

from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NODEGAM
from xainam.models.node_gam import _ObliviousTreeLayer, _resample_missing, _TreeTerms
from xainam.tasks import Regression


def _make(num_outputs: int = 1, **kwargs: Any) -> NODEGAM:
    torch.manual_seed(0)
    return NODEGAM(
        Schema.numeric(3), Regression(num_outputs), num_layers=2, num_trees=6, depth=2, **kwargs
    )


def _x() -> torch.Tensor:
    return torch.rand(10, 3, generator=make_generator()) * 2 - 1


def _layer(**kwargs: Any) -> _ObliviousTreeLayer:
    torch.manual_seed(0)
    return _ObliviousTreeLayer(3, 4, 2, **kwargs)


def _empty(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(batch_size, 0), torch.zeros(3, 0)


def _tree_block(model: NODEGAM) -> _TreeTerms:
    r"""Return the block of the trees of a model."""
    block = model.blocks[0]
    assert isinstance(block, _TreeTerms)
    return block


#############################
#     Tests for NODEGAM     #
#############################


@pytest.mark.parametrize("attention_dim", [None, 4])
def test_node_gam_contributions_only_depend_on_their_feature(attention_dim: int | None) -> None:
    model = _make(attention_dim=attention_dim).eval()
    x = _x()
    changed = x.clone()
    changed[:, 0] = -changed[:, 0]
    assert objects_are_equal(model(changed).contributions[:, 1:], model(x).contributions[:, 1:])


def test_node_gam_training_counts_the_steps() -> None:
    model = _make()
    model(_x())
    model(_x())
    assert model.get_buffer("blocks.0.num_steps").item() == 2


def test_node_gam_evaluation_does_not_count_the_steps() -> None:
    model = _make().eval()
    model(_x())
    assert model.get_buffer("blocks.0.num_steps").item() == 0


@pytest.mark.parametrize(("steps", "expected"), [(0, 1.0), (50, 0.1), (100, 0.01), (500, 0.01)])
def test_node_gam_temperature(steps: int, expected: float) -> None:
    model = _make(anneal_steps=100)
    model.get_buffer("blocks.0.num_steps").fill_(steps)
    assert model.temperature.item() == pytest.approx(expected)


def test_node_gam_choice_is_hard_after_annealing() -> None:
    model = _make(anneal_steps=1)
    model.get_buffer("blocks.0.num_steps").fill_(1)
    x = _x()
    expected = model.eval()(x).contributions
    assert objects_are_allclose(model.train()(x).contributions, expected)


def test_node_gam_choice_is_soft_before_annealing() -> None:
    model = _make()
    x = _x()
    expected = model.eval()(x).contributions
    assert not torch.allclose(model.train()(x).contributions, expected)


def test_node_gam_initialize_sets_the_splits() -> None:
    model = _make()
    before = model.get_submodule("blocks.0.layers.0").state_dict()["thresholds"].clone()
    model.initialize(as_table(model, _x()))
    assert not torch.equal(
        model.get_submodule("blocks.0.layers.0").state_dict()["thresholds"], before
    )


def _initialize(seed: int) -> torch.Tensor:
    model = _make()
    model.initialize(as_table(model, _x()), generator=make_generator(seed))
    layer = model.get_submodule("blocks.0.layers.0")
    assert isinstance(layer, _ObliviousTreeLayer)
    return layer.thresholds.detach().clone()


def test_node_gam_initialize_with_the_same_generator_is_reproducible() -> None:
    torch.manual_seed(0)
    first = _initialize(1)
    torch.manual_seed(0)
    assert objects_are_equal(_initialize(1), first)


def test_node_gam_initialize_uses_the_generator() -> None:
    torch.manual_seed(0)
    first = _initialize(1)
    torch.manual_seed(0)
    assert not torch.equal(_initialize(2), first)


def test_node_gam_initialize_with_a_generator_does_not_use_the_global_one() -> None:
    model = _make()
    state = torch.get_rng_state()
    model.initialize(as_table(model, _x()), generator=make_generator())
    assert objects_are_equal(torch.get_rng_state(), state)


def test_node_gam_initialize_does_not_count_a_step() -> None:
    model = _make()
    model.initialize(as_table(model, _x()))
    assert model.get_buffer("blocks.0.num_steps").item() == 0


@pytest.mark.parametrize("data", [torch.zeros(3), torch.zeros(3, 2), torch.zeros(0, 3)])
def test_node_gam_initialize_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(
        ValueError,
        match=r"features.ndim|number of features|without samples|Expected features of shape",
    ):
        _make().initialize(as_table(_make(), data))


def test_node_gam_output_dropout_in_training_mode() -> None:
    model = _make(output_dropout=0.5, anneal_steps=1)
    model.get_buffer("blocks.0.num_steps").fill_(1)
    x = _x()
    torch.manual_seed(1)
    first = model(x).outputs
    torch.manual_seed(2)
    assert not torch.allclose(model(x).outputs, first)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_layers": 0}, ValueError, r"num_layers"),
        ({"num_trees": 0}, ValueError, r"num_trees"),
        ({"depth": 0}, ValueError, r"depth"),
        ({"depth": 2.0}, TypeError, r"depth"),
        ({"attention_dim": 0}, ValueError, r"attention_dim"),
        ({"output_dropout": 1.0}, ValueError, r"output_dropout"),
        ({"last_dropout": -0.1}, ValueError, r"last_dropout"),
        ({"min_temperature": 0.0}, ValueError, r"min_temperature"),
        ({"min_temperature": 2.0}, ValueError, r"min_temperature"),
        ({"anneal_steps": 0}, ValueError, r"anneal_steps"),
    ],
)
def test_node_gam_invalid_argument(kwargs: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        NODEGAM(Schema.numeric(3), Regression(), **kwargs)


#########################################
#     Tests for _ObliviousTreeLayer     #
#########################################


def test_oblivious_tree_layer_parameter_shapes() -> None:
    layer = _layer(num_previous=5, attention_dim=2)
    assert layer.logits.shape == (3, 4)
    assert layer.thresholds.shape == (4, 2)
    assert layer.responses.shape == (4, 4)
    assert layer.key is not None
    assert layer.query is not None
    assert layer.key.shape == (5, 2)
    assert layer.query.shape == (2, 4)


def test_oblivious_tree_layer_without_previous_trees_has_no_attention() -> None:
    assert _layer(attention_dim=2).key is None


def test_oblivious_tree_layer_output_of_a_hard_tree() -> None:
    layer = _layer()
    with torch.no_grad():
        layer.thresholds.zero_()
        # A small scale makes the splits exact.
        layer.log_scales.fill_(-20.0)
        layer.responses.copy_(torch.arange(4.0).expand(4, -1))
    x = torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    output, _ = layer(x, *_empty(2))
    # Bit d of a leaf is 0 if the value is above the threshold of level d.
    assert objects_are_equal(output, torch.tensor([[0.0] * 4, [3.0] * 4]))


def test_oblivious_tree_layer_hard_selector_is_one_hot() -> None:
    layer = _layer()
    _, selector = layer(torch.zeros(1, 3), *_empty(1))
    assert objects_are_equal(selector.argmax(dim=0), layer.logits.argmax(dim=0))
    assert objects_are_equal(selector.sum(dim=0), torch.ones(4))


@pytest.mark.parametrize("soft", [True, False])
def test_oblivious_tree_layer_soft_selector(soft: bool) -> None:
    layer = _layer()
    _, selector = layer(
        torch.zeros(1, 3), *_empty(1), temperature=torch.tensor(1.0), soft=torch.tensor(soft)
    )
    assert bool(((selector > 0) & (selector < 1)).any()) is soft


def test_oblivious_tree_layer_reads_the_previous_trees_of_the_same_feature() -> None:
    layer = _layer()
    selector = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    previous_selectors = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    values = layer._read(
        torch.tensor([[1.0, 5.0]]), selector, torch.tensor([[2.0, 6.0]]), previous_selectors
    )
    # The first tree averages 1, 2 and 6; the second one has no previous tree of its feature.
    assert objects_are_equal(values, torch.tensor([[3.0, 5.0]]))


def test_oblivious_tree_layer_attention_weights_the_previous_trees() -> None:
    layer = _layer(num_previous=2, attention_dim=2)
    selector = torch.zeros(3, 4)
    selector[0] = 1.0
    previous_selectors = torch.zeros(3, 2)
    previous_selectors[0, 0] = 1.0
    values = layer._read(torch.ones(1, 4), selector, torch.tensor([[2.0, 7.0]]), previous_selectors)
    # Only the first previous tree has the feature: its attention is one.
    assert objects_are_allclose(values, torch.full((1, 4), 3.0))


def test_oblivious_tree_layer_initialize_thresholds_are_values_of_the_batch() -> None:
    layer = _layer()
    x = _x()
    layer(x, *_empty(10), initialize=True)
    selected = x[:, layer.logits.argmax(dim=0)]
    assert bool(torch.isin(layer.thresholds, selected).all())


def test_oblivious_tree_layer_initialize_scales_cover_the_values() -> None:
    layer = _layer()
    x = _x()
    layer._initialize(x[:, [0, 1, 2, 0]])
    distance = (x[:, [0, 1, 2, 0]].unsqueeze(-1) - layer.thresholds).abs().amax(dim=0)
    assert objects_are_allclose(layer.log_scales.exp(), distance + 1e-6)


def test_oblivious_tree_layer_initialize_with_a_generator() -> None:
    layer = _layer()
    x = _x()[:, [0, 1, 2, 0]]
    layer._initialize(x, generator=make_generator(1))
    first = layer.thresholds.detach().clone()
    layer._initialize(x, generator=make_generator(1))
    assert objects_are_equal(layer.thresholds.detach(), first)


################################
#     Tests for _TreeTerms     #
################################


def test_tree_terms_block() -> None:
    torch.manual_seed(0)
    block = _TreeTerms(
        3,
        2,
        num_layers=2,
        num_trees=4,
        depth=2,
        attention_dim=None,
        output_dropout=0.0,
        last_dropout=0.0,
        min_temperature=0.1,
        anneal_steps=10,
    ).eval()
    assert block.terms == ((0,), (1,), (2,))
    assert block(torch.zeros(5, 3)).shape == (5, 3, 2)
    assert block.temperature.item() == 1.0
    assert block.weights() == []


def test_tree_terms_initialize() -> None:
    torch.manual_seed(0)
    block = _TreeTerms(
        2,
        1,
        num_layers=1,
        num_trees=4,
        depth=2,
        attention_dim=None,
        output_dropout=0.0,
        last_dropout=0.0,
        min_temperature=0.1,
        anneal_steps=10,
    )
    before = block.get_parameter("layers.0.thresholds").detach().clone()
    block.initialize(
        torch.rand(8, 2),
        torch.ones(8, 2, dtype=torch.bool),
        generator=torch.Generator().manual_seed(0),
    )
    assert not torch.equal(block.get_parameter("layers.0.thresholds"), before)


@pytest.mark.parametrize(("num_layers", "count"), [(1, 3), (2, 5)])
def test_node_gam_structural_parameters_of_the_last_layer(num_layers: int, count: int) -> None:
    model = NODEGAM(
        Schema.numeric(3),
        Regression(),
        num_layers=num_layers,
        num_trees=4,
        depth=2,
        attention_dim=2,
    )
    layer = [m for m in model.modules() if isinstance(m, _ObliviousTreeLayer)][-1]
    assert len(layer.structural_parameters()) == count


#######################################
#     Tests for _resample_missing     #
#######################################


def test_resample_missing_without_missing_values_returns_the_input() -> None:
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert _resample_missing(features) is features


def test_resample_missing_uses_the_observed_values_of_the_feature() -> None:
    features = torch.tensor([[1.0, 5.0], [float("nan"), 6.0], [1.0, float("nan")]])
    result = _resample_missing(features[:, :1], generator=make_generator())
    assert objects_are_equal(result, torch.tensor([[1.0], [1.0], [1.0]]))


def test_resample_missing_does_not_mutate_the_input() -> None:
    features = torch.tensor([[1.0], [float("nan")]])
    _resample_missing(features, generator=make_generator())
    assert torch.isnan(features[1, 0])


def test_resample_missing_is_reproducible() -> None:
    features = torch.tensor([[1.0], [2.0], [3.0], [float("nan")]])
    assert objects_are_equal(
        _resample_missing(features, generator=make_generator()),
        _resample_missing(features, generator=make_generator()),
    )


def test_resample_missing_feature_without_observed_value() -> None:
    with pytest.raises(ValueError, match=r"The features \[1\] have no observed value"):
        _resample_missing(torch.tensor([[1.0, float("nan")]]))


def test_node_gam_initialize_with_missing_values_gives_finite_predictions() -> None:
    model = NODEGAM(Schema.numeric(2, nullable=True), Regression(), num_trees=4, depth=2)
    features = torch.rand(20, 2, generator=make_generator())
    features[0, 0] = torch.nan
    model.initialize(as_table(model, features), generator=make_generator())
    assert torch.isfinite(model.eval()(features).outputs).all()


def test_node_gam_initialize_with_missing_values_keeps_observed_rows_finite() -> None:
    model = NODEGAM(Schema.numeric(2, nullable=True), Regression(), num_trees=4, depth=2)
    features = torch.rand(20, 2, generator=make_generator())
    features[0, 0] = torch.nan
    model.initialize(as_table(model, features), generator=make_generator())
    assert torch.isfinite(model.eval()(features[1:]).outputs).all()


############################################
#     Tests for _TreeTerms._run_layers     #
############################################


@pytest.mark.parametrize("hard", [True, False])
def test_run_layers_yields_one_result_per_layer(hard: bool) -> None:
    block = _tree_block(
        NODEGAM(Schema.numeric(3), Regression(), num_layers=2, num_trees=3, depth=2)
    )
    results = list(block._run_layers(_x(), hard=hard))
    assert len(results) == 2
    assert results[1][0].shape == (len(_x()), 3)
    assert results[1][1].shape == (_x().shape[1], 3)


def test_run_layers_keeps_the_dtype_of_the_input() -> None:
    block = _tree_block(_make())
    output, selector = next(block._run_layers(_x().double(), hard=True))
    assert output.dtype == torch.float64
    assert selector.dtype == torch.float64


#################################################
#     Tests for _ObliviousTreeLayer._select     #
#################################################


def test_select_without_temperature_picks_one_feature_per_tree() -> None:
    layer = _ObliviousTreeLayer(2, 2, 1)
    with torch.no_grad():
        layer.logits.copy_(torch.tensor([[0.0, 5.0], [3.0, 1.0]]))
    assert objects_are_equal(layer._select(None), torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


def test_select_with_temperature_weights_of_a_tree_sum_to_one() -> None:
    torch.manual_seed(0)
    selector = _ObliviousTreeLayer(3, 2, 1)._select(torch.tensor(1.0))
    assert objects_are_allclose(selector.sum(dim=0), torch.ones(2))


##################################################
#     Tests for _ObliviousTreeLayer._respond     #
##################################################


def test_respond_blends_the_two_leaves_of_a_tree() -> None:
    layer = _ObliviousTreeLayer(1, 1, 1)
    with torch.no_grad():
        layer.thresholds.zero_()
        layer.log_scales.zero_()
        layer.responses.copy_(torch.tensor([[2.0, 6.0]]))
    # Far above, at, and far below the threshold.
    values = torch.tensor([[100.0], [0.0], [-100.0]])
    assert objects_are_equal(layer._respond(values), torch.tensor([[2.0], [4.0], [6.0]]))


#######################################
#     Tests for _TreeTerms.config     #
#######################################


def test_treeterms_config() -> None:
    assert _TreeTerms(
        3,
        1,
        num_layers=2,
        num_trees=4,
        depth=2,
        attention_dim=None,
        output_dropout=0.0,
        last_dropout=0.0,
        min_temperature=0.5,
        anneal_steps=10,
    ).config() == {
        "num_features": 3,
        "num_outputs": 1,
        "num_layers": 2,
        "num_trees": 4,
        "depth": 2,
        "attention_dim": None,
        "output_dropout": 0.0,
        "last_dropout": 0.0,
        "min_temperature": 0.5,
        "anneal_steps": 10,
    }


def test_treeterms_from_config() -> None:
    config = _TreeTerms(
        3,
        1,
        num_layers=2,
        num_trees=4,
        depth=2,
        attention_dim=None,
        output_dropout=0.0,
        last_dropout=0.0,
        min_temperature=0.5,
        anneal_steps=10,
    ).config()
    assert _TreeTerms.from_config(config).config() == config

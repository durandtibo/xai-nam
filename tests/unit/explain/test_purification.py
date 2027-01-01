from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import ComputedModel, make_generator, make_missing_data, make_missing_model
from xainam.data import Schema
from xainam.explain import PurifiedModel, local_contributions, purify
from xainam.explain.purification import _compute_means, _PurifiedTerms, _purify_pair
from xainam.models import NAM, Block, Ensemble
from xainam.tasks import EvidentialRegression, Regression


class _Product(ComputedModel):
    r"""A model with one pair equal to ``x0 * x1``."""

    def __init__(self) -> None:
        super().__init__(2, [(0, 1)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return (input[:, 0] * input[:, 1]).reshape(-1, 1, 1)


class _Triple(ComputedModel):
    r"""A model with a term of three features."""

    def __init__(self) -> None:
        super().__init__(3, [(0, 1, 2)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.prod(dim=1).reshape(-1, 1, 1)


# A balanced design: each value of x0 appears with each value of x1.
GRID = torch.tensor([[1.0, 2.0], [1.0, 4.0], [3.0, 2.0], [3.0, 4.0]])


def _make_data() -> torch.Tensor:
    return torch.rand(50, 2, generator=make_generator()) * 2 - 1


###################################
#     Tests for PurifiedModel     #
###################################


def test_purified_model_adds_the_missing_main_effects() -> None:
    assert PurifiedModel(_Product()).terms == ((0, 1), (0,), (1,))


def test_purified_model_keeps_the_terms_of_a_model_with_main_effects() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    assert PurifiedModel(model).terms == model.terms


def test_purified_model_keeps_the_predictions_before_purification() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    x = _make_data()
    assert objects_are_allclose(PurifiedModel(model)(x).outputs, model(x).outputs)


def test_purified_model_does_not_train_the_copy() -> None:
    purified = PurifiedModel(
        NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,), dropout=0.5)
    ).train()
    assert purified.training
    assert not purified.model.training


def test_purified_model_has_no_trainable_parameter() -> None:
    purified = PurifiedModel(NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)))
    assert not any(p.requires_grad for p in purified.parameters())


def test_purified_model_does_not_modify_the_model() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    PurifiedModel(model)
    assert model.bias.requires_grad


def test_purified_model_keeps_an_inactive_pair_inactive() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.switch_off([1, 2], _make_data())
    assert PurifiedModel(model).active_terms == (0,)


def test_purified_model_keeps_the_constants_of_the_inactive_terms() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    x = _make_data()
    model.switch_off([1], x)
    assert objects_are_allclose(PurifiedModel(model)(x).outputs, model(x).outputs)


def test_purified_model_activates_the_main_effects_of_an_active_pair() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.switch_off([0, 1], _make_data())
    assert PurifiedModel(model).active_terms == (0, 1, 2)


def test_purified_model_compute_bins() -> None:
    purified = PurifiedModel(_Product(), num_bins=3)
    purified.edges.copy_(torch.tensor([[0.0, 1.0], [2.0, torch.inf]]))
    x = torch.tensor([[-1.0, 1.0], [0.0, 3.0], [5.0, 2.0]])
    assert objects_are_equal(purified.compute_bins(x), torch.tensor([[0, 0], [0, 1], [2, 0]]))


def test_purified_model_compute_bins_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        PurifiedModel(_Product()).compute_bins(torch.zeros(2, 3))


def test_purified_model_more_than_two_features() -> None:
    with pytest.raises(TypeError, match=r"_Triple has terms of more than two features"):
        PurifiedModel(_Triple())


def test_purified_model_invalid_num_bins() -> None:
    with pytest.raises(ValueError, match=r"num_bins"):
        PurifiedModel(_Product(), num_bins=0)


############################
#     Tests for purify     #
############################


def test_purify_product_on_a_balanced_design() -> None:
    purified = purify(_Product(), GRID)
    output = local_contributions(purified, GRID, GRID)
    # x0 x1 = 6 + 3 (x0 - 2) + 2 (x1 - 3) + (x0 - 2) (x1 - 3)
    expected = torch.tensor(
        [
            [[1.0], [-3.0], [-2.0]],
            [[-1.0], [-3.0], [2.0]],
            [[-1.0], [3.0], [-2.0]],
            [[1.0], [3.0], [2.0]],
        ]
    )
    assert objects_are_allclose(output.contributions, expected, atol=1e-5)
    assert objects_are_allclose(
        output.prediction - output.contributions.sum(dim=1), torch.full((4, 1), 6.0), atol=1e-5
    )


def test_purify_matches_the_least_squares_projection() -> None:
    x = torch.rand(200, 2, generator=make_generator(), dtype=torch.float64)
    x = (x * 4).floor()
    x[:, 1] = torch.where(x[:, 0] > 1, x[:, 1], (x[:, 1] / 2).floor())  # unbalanced design
    model = _Product().double()
    design = torch.cat(
        [torch.nn.functional.one_hot(x[:, i].long(), 4).double() for i in (0, 1)], dim=1
    )
    target = x.prod(dim=1, keepdim=True)
    fit = design @ torch.linalg.lstsq(design, target, driver="gelsd").solution
    output = purify(model, x, tolerance=1e-12)(x)
    assert objects_are_allclose(output.contributions[:, 0], target - fit, atol=1e-8)


def test_purify_keeps_the_predictions_of_new_data() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    purified = purify(model, _make_data(), num_bins=4)
    x = torch.tensor([[-3.0, 0.5], [3.0, -0.5]])
    assert objects_are_allclose(purified(x).outputs, model(x).outputs, atol=1e-5)


def test_purify_model_without_pair() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    x = _make_data()
    purified = purify(model, x)
    assert objects_are_allclose(purified(x).contributions, model(x).contributions, atol=1e-6)


def test_purify_ensemble() -> None:
    ensemble = Ensemble(
        [NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)) for _ in range(2)]
    )
    x = _make_data()
    assert objects_are_allclose(purify(ensemble, x)(x).outputs, ensemble(x).outputs, atol=1e-5)


def test_purify_ensemble_with_members_with_different_active_terms() -> None:
    torch.manual_seed(0)
    first, second = (
        NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)),
        NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)),
    )
    x = torch.rand(30, 3, generator=make_generator())
    first.switch_off([1, 2, 4, 5], x)
    second.switch_off([0, 2, 3, 5], x)
    ensemble = Ensemble([first, second])
    assert objects_are_allclose(
        purify(ensemble, x, num_bins=4)(x).outputs, ensemble(x).outputs, atol=1e-5
    )


def test_purify_skips_inactive_pairs() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.switch_off([2], _make_data())
    assert objects_are_equal(purify(model, _make_data()).tables, torch.zeros(1, 2, 32, 1))


def test_purify_state_dict_round_trip() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    x = _make_data()
    purified = purify(model, x, num_bins=4)
    loaded = PurifiedModel(model, num_bins=4)
    loaded.load_state_dict(purified.state_dict())
    assert objects_are_equal(loaded(x).contributions, purified(x).contributions)


@pytest.mark.parametrize("device", get_available_devices())
def test_purify_device(device: str) -> None:
    x = _make_data().to(device)
    purified = purify(
        NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)).to(device), x
    )
    assert purified(x).contributions.device == x.device


@pytest.mark.parametrize("shape", [(0, 2), (2,), (2, 2, 2)])
def test_purify_wrong_number_of_samples_or_dimensions(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        purify(_Product(), torch.zeros(shape))


def test_purify_wrong_number_of_features() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        purify(_Product(), torch.zeros(4, 3))


def test_purify_non_finite_data() -> None:
    with pytest.raises(ValueError, match=r"infinite values"):
        purify(_Product(), torch.full((4, 2), torch.inf))


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("inf")])
def test_purify_invalid_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError, match=r"tolerance"):
        purify(_Product(), GRID, tolerance=tolerance)


def test_purify_invalid_max_iterations() -> None:
    with pytest.raises(ValueError, match=r"max_iterations"):
        purify(_Product(), GRID, max_iterations=0)


def test_purify_not_converged() -> None:
    x = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    with pytest.raises(RuntimeError, match=r"not purified after 1 iterations"):
        purify(_Product(), x + 1, max_iterations=1)


##################################
#     Tests for _purify_pair     #
##################################


def test_purify_pair_value() -> None:
    values = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    bins = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    tables = _purify_pair(values, bins, 2, tolerance=1e-6, max_iterations=2)
    assert objects_are_equal(tables, torch.tensor([[[2.0], [6.0]], [[-1.0], [1.0]]]))


def test_purify_pair_of_zeros() -> None:
    bins = torch.tensor([[0, 0], [1, 1]])
    tables = _purify_pair(torch.zeros(2, 1), bins, 2, tolerance=1e-6, max_iterations=1)
    assert objects_are_equal(tables, torch.zeros(2, 2, 1))


####################################
#     Tests for _compute_means     #
####################################


def test_compute_means() -> None:
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    means = _compute_means(values, torch.tensor([0, 2, 0]), num_bins=3)
    assert objects_are_equal(means, torch.tensor([[3.0, 4.0], [0.0, 0.0], [3.0, 4.0]]))


def test_purify_model_with_a_constrained_intercept() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,)).eval()
    data = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
    assert objects_are_allclose(purify(model, data)(data).outputs, model(data).outputs)


####################################
#     Tests for _PurifiedTerms     #
####################################


def test_purified_terms_block() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    block = _PurifiedTerms(
        model.terms,
        model,
        pairs=[2],
        mains={0: 0, 1: 1},
        num_bins=4,
        reference=model.bias.detach(),
    )
    x = _make_data()
    assert block.tables.shape == (1, 2, 4, 1)
    assert block.compute_bins(x).shape == x.shape
    assert objects_are_allclose(block(x), model(x).contributions)
    assert block.weights() == []


def _purified_with_missing_values() -> tuple[NAM, PurifiedModel]:
    torch.manual_seed(0)
    model = NAM(
        Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,), missing_values=True
    ).eval()
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(0.5)
    return model, purify(model, _make_data(), num_bins=4)


@pytest.mark.parametrize("feature", [0, 1])
def test_purified_model_keeps_the_main_effect_of_a_missing_feature(feature: int) -> None:
    model, purified = _purified_with_missing_values()
    x = torch.zeros(1, 2)
    x[0, feature] = torch.nan
    assert objects_are_equal(
        purified(x, missing=x.isnan()).contributions[:, feature],
        model(x, missing=x.isnan()).contributions[:, feature],
    )


@pytest.mark.parametrize("feature", [0, 1])
def test_purified_model_main_effect_ignores_a_missing_other_feature(feature: int) -> None:
    _, purified = _purified_with_missing_values()
    x = torch.tensor([[0.3, 0.3], [0.3, 0.3]])
    x[1, 1 - feature] = torch.nan
    contributions = purified(x).contributions
    assert objects_are_equal(contributions[0, feature], contributions[1, feature])


def test_purified_model_keeps_the_predictions_with_missing_values() -> None:
    model, purified = _purified_with_missing_values()
    x = torch.tensor([[float("nan"), 0.2], [0.2, float("nan")], [float("nan"), float("nan")]])
    assert objects_are_allclose(
        purified(x, missing=x.isnan()).outputs, model(x, missing=x.isnan()).outputs, atol=1e-6
    )


################################################################
#     Tests for PurifiedModel.pair_terms and pair_features     #
################################################################


def test_purified_model_pair_terms_and_features() -> None:
    purified = PurifiedModel(
        NAM(Schema.numeric(3), Regression(), pairs=[(0, 2)], hidden_sizes=(2,))
    )
    assert objects_are_equal(purified.pair_terms, torch.tensor([3]))
    assert objects_are_equal(purified.pair_features, torch.tensor([[0, 2]]))


def test_purified_model_purified_block() -> None:
    purified = PurifiedModel(_Product())
    assert purified._purified_block() is purified.blocks[0]


#################################################
#     Tests for the masks of missing values     #
#################################################


def _pair_model() -> NAM:
    model = make_missing_model(pairs="all")
    assert model.missing_values is not None
    return model


def test_purify_with_mask_keeps_the_predictions() -> None:
    model = _pair_model()
    x, missing = make_missing_data(32, 2)
    purified = purify(model, x, missing=missing, tolerance=1e-4)
    assert objects_are_allclose(
        purified(x, missing=missing).outputs, model(x, missing=missing).outputs, atol=1e-5
    )


def test_purify_with_mask_uses_the_observed_rows_for_the_means() -> None:
    model = _pair_model()
    x, missing = make_missing_data(32, 2)
    rows = ~missing.any(dim=1)
    purified = purify(model, x, missing=missing, num_bins=4, tolerance=1e-4)
    contributions = purified(x[rows]).contributions[:, 2]
    bins = purified.compute_bins(x[rows])[:, 1]
    means = torch.stack([contributions[bins == i].mean() for i in bins.unique()])
    assert means.abs().max() < 1e-3


def test_purify_pair_without_observed_row() -> None:
    x = torch.tensor([[torch.nan, 1.0], [2.0, torch.nan]])
    purified = purify(_pair_model(), x, missing=torch.isnan(x))
    assert objects_are_equal(purified.tables, torch.zeros_like(purified.tables))


def test_purify_mask_not_matching() -> None:
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        purify(_pair_model(), x, missing=torch.ones(8, 2, dtype=torch.bool))


def test_purify_gives_the_mask_to_the_model() -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), pairs="all", hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        purify(model, x, missing=torch.zeros(8, 2, dtype=torch.bool))


@pytest.mark.parametrize("missing_values", [True, False])
def test_purified_model_handles_missing(missing_values: bool) -> None:
    model = NAM(
        schema=Schema.numeric(2), task=Regression(), pairs="all", missing_values=missing_values
    )
    assert PurifiedModel(model).handles_missing is missing_values


def test_purified_model_propagates_unmasked_nan() -> None:
    _, purified = _purified_with_missing_values()
    assert purified(torch.tensor([[float("nan"), 0.2]])).outputs.isnan().all()


def test_purify_nan_without_mask() -> None:
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        purify(_Product(), torch.full((4, 2), torch.nan))


def test_purified_model_initialize_raises() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    purified = PurifiedModel(model)
    with pytest.raises(RuntimeError, match=r"already initialized"):
        purified.initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    assert not purified.scaler.fitted
    assert not purified.model.scaler.fitted


def test_purified_model_initialized() -> None:
    assert PurifiedModel(
        NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    ).initialized


def test_purified_model_scale_is_the_identity() -> None:
    x = torch.zeros(2, 2, dtype=torch.float64)
    assert (
        PurifiedModel(NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)))._scale(
            x
        )
        is x
    )


def test_purified_model_set_edges_keeps_a_large_offset() -> None:
    model = PurifiedModel(
        NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)), num_bins=3
    )
    model.set_edges(0, torch.tensor([1.7e9 + 10.0], dtype=torch.float64))
    x = torch.tensor([[1.7e9 + 9.0, 0.0], [1.7e9 + 11.0, 0.0]], dtype=torch.float64)
    assert objects_are_equal(model.compute_bins(x)[:, 0], torch.tensor([0, 1]))


def test_purified_model_set_edges_feature_out_of_range() -> None:
    model = PurifiedModel(NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,)))
    with pytest.raises(ValueError, match=r"feature"):
        model.set_edges(2, torch.tensor([0.5]))


def test_purified_model_intercept_is_the_bias() -> None:
    model = NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,)).eval()
    purified = PurifiedModel(model)
    assert purified.intercept is purified.bias


def test_purified_model_does_not_activate_again() -> None:
    purified = PurifiedModel(
        NAM(Schema.numeric(2), EvidentialRegression(), hidden_sizes=(4,)).eval()
    )
    values = torch.full((1, 2, 4), -1.0)
    assert purified.activate_contributions(values) is values


def test_purified_model_copies_the_task() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).eval()
    assert PurifiedModel(model).task is not model.task


###########################################
#     Tests for _PurifiedTerms.config     #
###########################################


def test_purified_terms_config() -> None:
    block = PurifiedModel(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))).blocks[0]
    assert isinstance(block, Block)
    with pytest.raises(TypeError, match=r"The _PurifiedTerms has no configuration"):
        block.config()

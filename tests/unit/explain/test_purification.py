from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.explain import PurifiedModel, feature_importance, purify
from xainam.explain.purification import _compute_edges, _compute_means, _purify_pair
from xainam.models import NA2M, NAM, BaseAdditiveModel, EviNAM
from xainam.training import Ensemble


class _Product(BaseAdditiveModel):
    r"""A model with one pair equal to ``x0 * x1``."""

    def __init__(self) -> None:
        super().__init__(2, [(0, 1)])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return (input[:, 0] * input[:, 1]).reshape(-1, 1, 1)


class _Triple(BaseAdditiveModel):
    r"""A model with a term of three features."""

    def __init__(self) -> None:
        super().__init__(3, [(0, 1, 2)])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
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
    model = NA2M(2, hidden_sizes=(4,))
    assert PurifiedModel(model).terms == model.terms


def test_purified_model_keeps_the_predictions_before_purification() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    x = _make_data()
    assert objects_are_allclose(PurifiedModel(model)(x).prediction, model(x).prediction)


def test_purified_model_does_not_train_the_copy() -> None:
    purified = PurifiedModel(NA2M(2, hidden_sizes=(4,), dropout=0.5)).train()
    assert purified.training
    assert not purified.model.training


def test_purified_model_has_no_trainable_parameter() -> None:
    purified = PurifiedModel(NA2M(2, hidden_sizes=(4,)))
    assert not any(p.requires_grad for p in purified.parameters())


def test_purified_model_does_not_modify_the_model() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    PurifiedModel(model)
    assert model.bias.requires_grad


def test_purified_model_keeps_an_inactive_pair_inactive() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    model.set_active_terms([0])
    assert PurifiedModel(model).active_terms == (0,)


def test_purified_model_activates_the_main_effects_of_an_active_pair() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    model.set_active_terms([2])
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
    with pytest.raises(ValueError, match=r"Only main effects and pairs"):
        PurifiedModel(_Triple())


def test_purified_model_invalid_num_bins() -> None:
    with pytest.raises(ValueError, match=r"num_bins"):
        PurifiedModel(_Product(), num_bins=0)


############################
#     Tests for purify     #
############################


def test_purify_product_on_a_balanced_design() -> None:
    purified = purify(_Product(), GRID)
    output = purified(GRID)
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
    assert objects_are_allclose(purified.bias.detach(), torch.tensor([6.0]), atol=1e-5)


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
    model = NA2M(2, hidden_sizes=(4,))
    purified = purify(model, _make_data(), num_bins=4)
    x = torch.tensor([[-3.0, 0.5], [3.0, -0.5]])
    assert objects_are_allclose(purified(x).prediction, model(x).prediction, atol=1e-5)


def test_purify_returns_a_centered_model() -> None:
    purified = purify(NA2M(2, hidden_sizes=(4,)), _make_data())
    assert purified.is_centered
    assert feature_importance(purified, _make_data()).shape == (3, 1)


def test_purify_model_without_pair() -> None:
    model = NAM(2, hidden_sizes=(4,))
    x = _make_data()
    purified = purify(model, x)
    model.center(x)
    assert objects_are_allclose(purified(x).contributions, model(x).contributions, atol=1e-6)


def test_purify_ensemble() -> None:
    ensemble = Ensemble([NA2M(2, hidden_sizes=(4,)) for _ in range(2)])
    x = _make_data()
    assert objects_are_allclose(
        purify(ensemble, x)(x).prediction, ensemble(x).prediction, atol=1e-5
    )


def test_purify_skips_inactive_pairs() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    model.set_active_terms([0, 1])
    assert objects_are_equal(purify(model, _make_data()).tables, torch.zeros(1, 2, 32, 1))


def test_purify_state_dict_round_trip() -> None:
    model = NA2M(2, hidden_sizes=(4,))
    x = _make_data()
    purified = purify(model, x, num_bins=4)
    loaded = PurifiedModel(model, num_bins=4)
    loaded.load_state_dict(purified.state_dict())
    assert objects_are_equal(loaded(x).contributions, purified(x).contributions)


@pytest.mark.parametrize("device", get_available_devices())
def test_purify_device(device: str) -> None:
    x = _make_data().to(device)
    purified = purify(NA2M(2, hidden_sizes=(4,)).to(device), x)
    assert purified(x).contributions.device == x.device


@pytest.mark.parametrize("shape", [(0, 2), (2,), (2, 2, 2)])
def test_purify_wrong_number_of_samples_or_dimensions(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected data of shape"):
        purify(_Product(), torch.zeros(shape))


def test_purify_wrong_number_of_features() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        purify(_Product(), torch.zeros(4, 3))


def test_purify_non_finite_data() -> None:
    with pytest.raises(ValueError, match=r"Expected finite data"):
        purify(_Product(), torch.full((4, 2), torch.nan))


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


####################################
#     Tests for _compute_edges     #
####################################


def test_compute_edges_few_values() -> None:
    edges = _compute_edges(torch.tensor([3.0, 1.0, 1.0, 2.0]), num_bins=3)
    assert objects_are_equal(edges, torch.tensor([1.5, 2.5], dtype=torch.double))


def test_compute_edges_constant_feature() -> None:
    edges = _compute_edges(torch.ones(4), num_bins=3)
    assert objects_are_equal(edges, torch.zeros(0, dtype=torch.double))


def test_compute_edges_quantiles() -> None:
    edges = _compute_edges(torch.arange(9.0), num_bins=4)
    assert objects_are_equal(edges, torch.tensor([2.0, 4.0, 6.0], dtype=torch.double))


def test_compute_edges_removes_duplicated_quantiles() -> None:
    edges = _compute_edges(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]), num_bins=2)
    assert objects_are_equal(edges, torch.tensor([0.0], dtype=torch.double))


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
    model = EviNAM(2, hidden_sizes=(4,)).eval()
    data = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
    assert objects_are_allclose(purify(model, data)(data).prediction, model(data).prediction)

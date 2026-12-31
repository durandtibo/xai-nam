from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.models import NAM, SPAM, AdditiveModel, Ensemble, EviNAM, SplineNAM
from xainam.models.ensemble import _MeanTerms, _output_reading

##############################
#     Tests for Ensemble     #
##############################


def _members(num: int = 3) -> list[AdditiveModel]:
    torch.manual_seed(0)
    models = [NAM(2, hidden_sizes=(4,)) for _ in range(num)]
    with torch.no_grad():
        [model.bias.fill_(i) for i, model in enumerate(models)]
    return list(models)


def _inputs() -> torch.Tensor:
    return torch.rand(5, 2, generator=make_generator())


def test_ensemble_attributes() -> None:
    ensemble = Ensemble(_members())
    assert ensemble.num_features == 2
    assert ensemble.num_outputs == 1
    assert ensemble.num_terms == 2
    assert ensemble.terms == ((0,), (1,))


def test_ensemble_intercept_is_the_mean_of_the_biases() -> None:
    assert objects_are_equal(Ensemble(_members()).intercept.detach(), torch.tensor([1.0]))


@pytest.mark.parametrize("field", ["prediction", "contributions"])
def test_ensemble_forward_is_the_mean_of_the_members(field: str) -> None:
    members = _members()
    x = _inputs()
    expected = torch.stack([getattr(model(x), field) for model in members]).mean(dim=0)
    assert objects_are_allclose(getattr(Ensemble(members)(x), field), expected)


def test_ensemble_forward_is_additive() -> None:
    ensemble = Ensemble(_members())
    output = ensemble(_inputs())
    assert objects_are_allclose(
        output.prediction, ensemble.intercept + output.contributions.sum(dim=1)
    )


def test_ensemble_single_member_equals_it() -> None:
    members = _members(1)
    assert objects_are_equal(tuple(Ensemble(members)(_inputs())), tuple(members[0](_inputs())))


def test_ensemble_member_contributions() -> None:
    members = _members()
    x = _inputs()
    assert objects_are_equal(
        Ensemble(members).member_contributions(x),
        torch.stack([model(x).contributions for model in members]),
    )


def test_ensemble_forward_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        Ensemble(_members())(torch.zeros(2, 3))


def test_ensemble_without_model() -> None:
    with pytest.raises(ValueError, match=r"at least one model"):
        Ensemble([])


@pytest.mark.parametrize("kwargs", [{"num_features": 3}, {"num_features": 2, "num_outputs": 2}])
def test_ensemble_incompatible_models(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"same num_features, num_outputs and terms"):
        Ensemble([NAM(2), NAM(**kwargs)])


def test_ensemble_members() -> None:
    members = _members()
    assert Ensemble(members).members == members


################################################
#     Tests for the dimensions of Ensemble     #
################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_ensemble_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        Ensemble([NAM(num_features, num_outputs, hidden_sizes=(4,)) for _ in range(2)])
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.prediction.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, num_features, num_outputs)
    assert output.prediction.dtype == torch.float32
    assert output.prediction.device == torch.device(device)


def test_ensemble_intercept_is_the_mean_intercept() -> None:
    torch.manual_seed(0)
    members = [EviNAM(2, hidden_sizes=(4,)) for _ in range(2)]
    ensemble = Ensemble(members)
    assert objects_are_allclose(
        ensemble(_inputs()).prediction,
        ensemble.intercept + ensemble(_inputs()).contributions.sum(dim=1),
    )


def test_ensemble_is_an_additive_model() -> None:
    assert isinstance(Ensemble(_members()), AdditiveModel)


def test_ensemble_bias_is_zero() -> None:
    assert objects_are_equal(Ensemble(_members()).bias.detach(), torch.zeros(1))


def test_ensemble_does_not_modify_the_members() -> None:
    members = [NAM(2, hidden_sizes=(4,)).double(), NAM(2, hidden_sizes=(4,))]
    Ensemble(members)
    assert members[1].bias.dtype == torch.float32


def test_ensemble_term_parameters_are_those_of_the_members() -> None:
    members = _members(2)
    groups = Ensemble(members).term_parameters()
    expected = [p for model in members for p, _ in model.term_parameters()]
    assert [id(p) for p, _ in groups] == [id(p) for p in expected]


def test_ensemble_without_term_parameters() -> None:
    members = [SPAM(2), SPAM(2)]
    assert Ensemble(members).term_parameters() == []


def test_ensemble_switch_off() -> None:
    ensemble = Ensemble(_members())
    before = ensemble(_inputs()).prediction.mean().detach()
    ensemble.switch_off([0], _inputs())
    assert ensemble.active_terms == (1,)
    assert objects_are_allclose(ensemble(_inputs()).prediction.mean().detach(), before)


def test_ensemble_member_contributions_after_switch_off() -> None:
    ensemble = Ensemble(_members())
    ensemble.switch_off([0], _inputs())
    assert objects_are_allclose(
        ensemble.member_contributions(_inputs()).mean(dim=0),
        ensemble(_inputs()).contributions,
    )


def test_ensemble_member_contributions_of_a_switched_off_term_are_its_constant() -> None:
    ensemble = Ensemble(_members())
    ensemble.switch_off([0], _inputs())
    values = ensemble.member_contributions(_inputs())[:, :, 0]
    assert objects_are_equal(values, ensemble.constants[0].expand_as(values))


def _members_with_missing_values() -> list[NAM]:
    torch.manual_seed(0)
    return [NAM(2, hidden_sizes=(4,), missing_values=True) for _ in range(2)]


def test_ensemble_handles_the_missing_values_in_the_members() -> None:
    ensemble = Ensemble(_members_with_missing_values())
    assert ensemble.missing_values is None
    x = torch.tensor([[float("nan"), 0.0]])
    assert torch.isfinite(ensemble(x, missing=x.isnan()).prediction).all()


def test_ensemble_initialize_initializes_the_members() -> None:
    members = [SplineNAM(2), SplineNAM(2)]
    Ensemble(members).initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    assert objects_are_equal(members[0].scaler.data_min, torch.tensor([0.0, 2.0]))
    assert objects_are_equal(members[1].scaler.data_min, torch.tensor([0.0, 2.0]))


def test_ensemble_initialize_keeps_the_identity_scaling() -> None:
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,))])
    ensemble.initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    assert not ensemble.scaler.fitted


def test_ensemble_initialize_with_a_mask() -> None:
    members = [NAM(2, hidden_sizes=(4,), missing_values=True)]
    x = torch.tensor([[float("nan"), 2.0], [4.0, 6.0]])
    Ensemble(members).initialize(x, missing=x.isnan())
    assert objects_are_equal(members[0].scaler.data_min, torch.tensor([4.0, 2.0]))


def test_ensemble_initialized() -> None:
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,))])
    ensemble.initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    assert ensemble.initialized


def test_ensemble_initialize_twice_raises() -> None:
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,))])
    x = torch.tensor([[0.0, 2.0], [4.0, 6.0]])
    ensemble.initialize(x)
    with pytest.raises(RuntimeError, match=r"already initialized"):
        ensemble.initialize(x)


def test_ensemble_initialize_with_an_initialized_member_changes_no_member() -> None:
    first, second = NAM(2, hidden_sizes=(4,)), NAM(2, hidden_sizes=(4,))
    x = torch.tensor([[0.0, 2.0], [4.0, 6.0]])
    second.initialize(x)
    with pytest.raises(RuntimeError, match=r"A member of the ensemble is already initialized"):
        Ensemble([first, second]).initialize(x)
    assert not first.initialized


def test_ensemble_initialized_with_a_member_that_is_not() -> None:
    first, second = NAM(2, hidden_sizes=(4,)), NAM(2, hidden_sizes=(4,))
    first.initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    assert not Ensemble([first, second]).initialized


################################
#     Tests for _MeanTerms     #
################################


def test_mean_terms_block() -> None:
    members = _members(2)
    block = _MeanTerms(members[0].terms, members)
    x = _inputs()
    assert block.members == members
    assert block.member_contributions(x).shape == (2, 5, 2, 1)
    assert objects_are_allclose(
        block(x), (members[0](x).contributions + members[1](x).contributions) / 2
    )
    assert len(block.term_parameters()) == 2 * len(members[0].term_parameters())


def test_mean_terms_block_handles_missing() -> None:
    members = _members_with_missing_values()
    assert _MeanTerms(members[0].terms, members).handles_missing


def test_mean_terms_block_does_not_handle_missing() -> None:
    members = _members(2)
    assert not _MeanTerms(members[0].terms, members).handles_missing


def test_ensemble_mean_block() -> None:
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,))])
    assert ensemble._mean_block() is ensemble.blocks[0]


def _mask() -> torch.Tensor:
    r"""Return a mask of one missing value for ``_inputs``."""
    missing = torch.zeros_like(_inputs(), dtype=torch.bool)
    missing[0, 0] = True
    return missing


def test_ensemble_handles_missing_members() -> None:
    assert Ensemble(_members_with_missing_values()).handles_missing


def test_ensemble_does_not_handle_missing_members() -> None:
    assert not Ensemble(_members()).handles_missing


def test_ensemble_mask() -> None:
    model = Ensemble(_members_with_missing_values())
    x = _inputs()
    nan_x = torch.where(_mask(), torch.nan, x)
    assert objects_are_equal(model(x, missing=_mask()), model(nan_x, missing=_mask()))


def test_ensemble_mask_with_a_member_that_does_not_handle_missing_values() -> None:
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        Ensemble(_members())(_inputs(), missing=_mask())


def test_ensemble_member_contributions_mask() -> None:
    model = Ensemble(_members_with_missing_values())
    x = _inputs()
    nan_x = torch.where(_mask(), torch.nan, x)
    assert objects_are_equal(
        model.member_contributions(x, missing=_mask()),
        model.member_contributions(nan_x, missing=_mask()),
    )


def test_ensemble_member_contributions_mask_without_missing_values() -> None:
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        Ensemble(_members()).member_contributions(_inputs(), missing=_mask())


def test_ensemble_propagates_unmasked_nan() -> None:
    ensemble = Ensemble(_members_with_missing_values())
    assert ensemble(torch.tensor([[float("nan"), 0.0]])).prediction.isnan().all()


def test_ensemble_bias_does_not_require_a_gradient() -> None:
    assert not Ensemble(_members()).bias.requires_grad


@pytest.mark.parametrize(
    "models",
    [
        [EviNAM(2, hidden_sizes=(4,)), EviNAM(2, num_classes=4, hidden_sizes=(4,))],
        [EviNAM(2, hidden_sizes=(4,)), NAM(2, 4, hidden_sizes=(4,))],
    ],
    ids=["num_classes", "class"],
)
def test_ensemble_members_that_read_their_outputs_differently(
    models: list[AdditiveModel],
) -> None:
    with pytest.raises(ValueError, match=r"read their outputs in the same way"):
        Ensemble(models)


def test_ensemble_of_evinam() -> None:
    ensemble = Ensemble([EviNAM(2, num_classes=4, hidden_sizes=(4,)) for _ in range(2)])
    assert ensemble.num_outputs == 4


#####################################
#     Tests for _output_reading     #
#####################################


def test_output_reading_of_a_nam() -> None:
    assert _output_reading(NAM(2, hidden_sizes=(4,))) == (False, None)


@pytest.mark.parametrize("num_classes", [None, 3])
def test_output_reading_of_an_evinam(num_classes: int | None) -> None:
    model = EviNAM(2, num_classes=num_classes, hidden_sizes=(4,))
    assert _output_reading(model) == (True, num_classes)


def test_output_reading_of_an_ensemble() -> None:
    ensemble = Ensemble([EviNAM(2, num_classes=3, hidden_sizes=(4,))])
    assert _output_reading(ensemble) == (True, 3)


def test_ensemble_scale_is_the_identity() -> None:
    x = torch.zeros(2, 2, dtype=torch.float64)
    assert Ensemble(_members(2))._scale(x) is x


#########################################################
#     Tests for the batches of member_contributions     #
#########################################################


@pytest.mark.parametrize("batch_size", [1, 2, 100])
def test_ensemble_member_contributions_batch_size(batch_size: int) -> None:
    ensemble = Ensemble(_members())
    x = _inputs()
    assert objects_are_allclose(
        ensemble.member_contributions(x, batch_size=batch_size), ensemble.member_contributions(x)
    )


def test_ensemble_member_contributions_evaluates_at_most_batch_size_rows() -> None:
    members = _members(2)
    sizes: list[int] = []
    members[0].blocks[0].register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
    Ensemble(members).member_contributions(_inputs(), batch_size=2)
    assert sizes == [2, 2, 1]


def test_ensemble_member_contributions_without_row() -> None:
    assert Ensemble(_members()).member_contributions(torch.zeros(0, 2)).shape == (3, 0, 2, 1)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_ensemble_member_contributions_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        Ensemble(_members()).member_contributions(_inputs(), batch_size=batch_size)


@pytest.mark.parametrize("device", get_available_devices())
def test_ensemble_member_contributions_of_data_on_the_cpu(device: str) -> None:
    contributions = Ensemble(_members()).to(device).member_contributions(_inputs())
    assert contributions.shape == (3, 5, 2, 1)
    assert contributions.device == torch.device("cpu")


def test_ensemble_member_contributions_ignores_the_training_mode() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(2, hidden_sizes=(16,), dropout=0.5) for _ in range(2)])
    expected = ensemble.eval().member_contributions(_inputs())
    assert objects_are_equal(ensemble.train().member_contributions(_inputs()), expected)


def test_ensemble_member_contributions_restores_the_training_mode() -> None:
    ensemble = Ensemble(_members()).train()
    ensemble.member_contributions(_inputs())
    assert all(module.training for module in ensemble.modules())


def test_ensemble_member_contributions_records_no_gradient() -> None:
    assert not Ensemble(_members()).member_contributions(_inputs()).requires_grad

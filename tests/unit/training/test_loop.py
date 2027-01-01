from __future__ import annotations

import copy
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.data import Schema
from xainam.metrics import rmse
from xainam.models import NAM, NBM, Ensemble
from xainam.penalties import BasePenalty
from xainam.tasks import Binary, DiscreteTime, Regression, Task
from xainam.training import fit
from xainam.training.loop import (
    _check_divergence,
    _evaluate,
    _initialize_model,
    _merge_last_batch,
    _train_epoch,
    _validate_hyperparameters,
    _validate_masks,
    _validate_not_ensemble,
    _validate_samples,
    _validate_trainable,
    _validate_validation_data,
    _validate_widths,
)


def _data(num_samples: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(num_samples, 2, generator=make_generator())
    return x, x.sum(dim=1, keepdim=True)


def _model(task: Task | None = None) -> NAM:
    torch.manual_seed(0)
    return NAM(Schema.numeric(2), Regression() if task is None else task, hidden_sizes=(4,))


def _squared_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return (prediction - target).square().mean().item()


def _weights(model: NAM) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


class _Constant(BasePenalty):
    r"""Penalty of value 1 that records the step sizes."""

    def __init__(self) -> None:
        super().__init__()
        self.step_sizes: list[float] = []

    def compute_penalty(self, model: torch.nn.Module, contributions: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return contributions.new_ones(())

    def proximal_step(self, model: torch.nn.Module, step_size: float) -> None:  # noqa: ARG002
        self.step_sizes.append(step_size)


class _Infinite(BasePenalty):
    r"""Penalty of infinite value."""

    def compute_penalty(self, model: torch.nn.Module, contributions: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return contributions.new_tensor(float("inf"))


class _BreakingStep(BasePenalty):
    r"""Penalty whose proximal step sets the parameters to NaN."""

    def compute_penalty(self, model: torch.nn.Module, contributions: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return contributions.new_zeros(())

    def proximal_step(self, model: torch.nn.Module, step_size: float) -> None:  # noqa: ARG002
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))


#########################
#     Tests for fit     #
#########################


def test_fit_history_without_validation() -> None:
    history = fit(_model(), *_data(), max_epochs=2)
    assert [sorted(values) for values in history] == [["train_loss", "train_objective"]] * 2


def test_fit_ensemble() -> None:
    ensemble = Ensemble([_model()])
    expected = ensemble.bias.detach().clone()
    with pytest.raises(TypeError, match=r"fit does not train an Ensemble"):
        fit(ensemble, *_data())
    assert objects_are_equal(ensemble.bias.detach(), expected)


def test_fit_raises_a_divergence_with_a_metric() -> None:
    x, y = _data()
    with pytest.raises(RuntimeError, match=r"the validation loss is not finite"):
        fit(
            _model(_NaNEvaluation()),
            x,
            y,
            val_features=x,
            val_target=y,
            metrics={"rmse": rmse},
        )


def test_fit_history_with_validation_and_metrics() -> None:
    x, y = _data()
    history = fit(
        _model(),
        x,
        y,
        val_features=x,
        val_target=y,
        metrics={"rmse": rmse},
        max_epochs=1,
    )
    assert sorted(history[0]) == ["train_loss", "train_objective", "val_loss", "val_rmse"]


def test_fit_updates_the_parameters() -> None:
    model = _model()
    before = _weights(model)
    fit(model, *_data(), max_epochs=1)
    assert not objects_are_equal(_weights(model), before)


def test_fit_does_not_train_frozen_parameters() -> None:
    model = _model()
    model.intercept.requires_grad_(False)
    before = model.intercept.detach().clone()
    fit(model, *_data(), max_epochs=1)
    assert objects_are_equal(model.intercept.detach(), before)


def test_fit_does_not_mutate_the_data() -> None:
    x, y = _data()
    fit(_model(), x, y, max_epochs=1)
    assert objects_are_equal((x, y), _data())


@pytest.mark.parametrize("training", [True, False])
def test_fit_restores_the_mode(training: bool) -> None:
    model = _model().train(training)
    fit(model, *_data(), max_epochs=1)
    assert model.training is training


def test_fit_is_reproducible_with_a_generator() -> None:
    first = fit(_model(), *_data(), max_epochs=2, batch_size=3, generator=make_generator())
    second = fit(_model(), *_data(), max_epochs=2, batch_size=3, generator=make_generator())
    assert first == second


def test_fit_applies_the_proximal_step_with_the_decayed_learning_rate() -> None:
    penalty = _Constant()
    fit(
        _model(),
        *_data(),
        penalties=[penalty],
        learning_rate=0.1,
        lr_decay=0.5,
        max_epochs=2,
        batch_size=4,
    )
    assert penalty.step_sizes == [0.1, 0.1, 0.05, 0.05]


def test_fit_restores_the_best_weights() -> None:
    x, y = _data()
    model = _model()
    # Validating against the opposite target makes the first epoch the best one.
    history = fit(
        model,
        x,
        y,
        val_features=x,
        val_target=-y,
        learning_rate=0.1,
        max_epochs=3,
    )
    error = _squared_error(model.eval()(x).outputs, -y)
    assert objects_are_allclose(error, history[0]["val_loss"])


def test_fit_stops_after_patience() -> None:
    x, y = _data()
    history = fit(
        _model(),
        x,
        y,
        val_features=x,
        val_target=-y,
        learning_rate=0.1,
        max_epochs=10,
        patience=2,
    )
    assert len(history) == 3


class _NaNEvaluation(Regression):
    r"""A regression whose loss is NaN when no gradient is computed."""

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        value = super().loss(outputs, target)
        return value if torch.is_grad_enabled() else value * float("nan")


def test_nan_evaluation_is_nan_without_gradient() -> None:
    with torch.no_grad():
        assert _NaNEvaluation().loss(torch.ones(1, 1), torch.zeros(1, 1)).isnan().all()


def test_fit_raises_with_a_nan_validation_loss() -> None:
    x, y = _data()
    with pytest.raises(RuntimeError, match=r"epoch 0: the validation loss is not finite"):
        fit(_model(_NaNEvaluation()), x, y, val_features=x, val_target=y, max_epochs=3)


def test_fit_raises_with_a_diverging_training_objective() -> None:
    model = _model()
    with pytest.raises(RuntimeError, match=r"epoch 0: the training objective is not finite"):
        fit(model, *_data(), learning_rate=1e30, batch_size=4)


def test_fit_restores_the_weights_after_a_divergence() -> None:
    model = _model()
    expected = _weights(model)
    with pytest.raises(RuntimeError, match=r"The training diverged"):
        fit(model, *_data(), learning_rate=1e30, batch_size=4)
    assert objects_are_equal(_weights(model), expected)


@pytest.mark.parametrize("training", [True, False])
def test_fit_restores_the_mode_after_a_divergence(training: bool) -> None:
    model = _model().train(training)
    with pytest.raises(RuntimeError, match=r"The training diverged"):
        fit(model, *_data(), learning_rate=1e30, batch_size=4)
    assert model.training is training


def test_fit_raises_with_a_penalty_that_is_not_finite() -> None:
    with pytest.raises(RuntimeError, match=r"epoch 0: the training objective is not finite"):
        fit(_model(), *_data(), penalties=[_Infinite()])


def test_fit_raises_with_parameters_that_are_not_finite() -> None:
    # The only objective is finite, computed before the parameters break.
    with pytest.raises(RuntimeError, match=r"epoch 0: a parameter of the model is not finite"):
        fit(_model(), *_data(), penalties=[_BreakingStep()], max_epochs=1)


def test_fit_does_not_call_the_callback_for_a_diverged_epoch() -> None:
    callback = Mock()
    with pytest.raises(RuntimeError, match=r"The training diverged"):
        fit(_model(), *_data(), penalties=[_Infinite()], callback=callback)
    callback.assert_not_called()


def test_fit_calls_the_callback_after_each_epoch() -> None:
    callback = Mock()
    history = fit(_model(), *_data(), max_epochs=2, callback=callback)
    assert [call.args for call in callback.call_args_list] == [(0, history[0]), (1, history[1])]


@pytest.mark.parametrize("name", ["max_epochs", "batch_size", "patience"])
def test_fit_non_positive_integer(name: str) -> None:
    kwargs: dict[str, Any] = {name: 0}
    with pytest.raises(ValueError, match=name):
        fit(_model(), *_data(), **kwargs)


@pytest.mark.parametrize("name", ["max_epochs", "batch_size", "patience"])
def test_fit_non_integer(name: str) -> None:
    kwargs: dict[str, Any] = {name: 1.5}
    with pytest.raises(TypeError, match=name):
        fit(_model(), *_data(), **kwargs)


@pytest.mark.parametrize("learning_rate", [0.0, -1.0, float("inf"), float("nan")])
def test_fit_invalid_learning_rate(learning_rate: float) -> None:
    with pytest.raises(ValueError, match=r"learning_rate"):
        fit(_model(), *_data(), learning_rate=learning_rate)


@pytest.mark.parametrize("lr_decay", [0.0, 1.5])
def test_fit_invalid_lr_decay(lr_decay: float) -> None:
    with pytest.raises(ValueError, match=r"lr_decay"):
        fit(_model(), *_data(), lr_decay=lr_decay)


def test_fit_invalid_training_samples() -> None:
    with pytest.raises(ValueError, match=r"same non-zero number of samples"):
        fit(_model(), torch.zeros(3, 2), torch.zeros(2, 1))


def test_fit_invalid_validation_samples() -> None:
    with pytest.raises(ValueError, match=r"same non-zero number of samples"):
        fit(
            _model(),
            *_data(),
            val_features=torch.zeros(0, 2),
            val_target=torch.zeros(0, 1),
        )


@pytest.mark.parametrize("name", ["val_features", "val_target"])
def test_fit_incomplete_validation_data(name: str) -> None:
    kwargs: dict[str, Any] = {name: torch.zeros(2, 2)}
    with pytest.raises(ValueError, match=r"Expected both val_features and val_target"):
        fit(_model(), *_data(), **kwargs)


@pytest.mark.parametrize("kwargs", [{"patience": 1}, {"metrics": {"rmse": rmse}}])
def test_fit_requires_validation_data(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"need val_features and val_target"):
        fit(_model(), *_data(), **kwargs)


def test_fit_computes_the_metrics_of_the_task_by_default() -> None:
    x, y = _data()
    history = fit(_model(), x, y, val_features=x, val_target=y, max_epochs=1)
    assert sorted(history[0]) == ["train_loss", "train_objective", "val_loss", "val_rmse"]


def test_fit_empty_metrics_computes_none() -> None:
    x, y = _data()
    history = fit(_model(), x, y, val_features=x, val_target=y, metrics={}, max_epochs=1)
    assert sorted(history[0]) == ["train_loss", "train_objective", "val_loss"]


def test_fit_gives_the_predictions_of_the_task_to_the_metrics() -> None:
    x, _ = _data()
    y = (x[:, :1] > 0.5).float()
    model = _model(Binary())
    metric = Mock(return_value=torch.tensor(0.0))
    fit(model, x, y, val_features=x, val_target=y, metrics={"m": metric}, max_epochs=1)
    assert objects_are_allclose(metric.call_args.args[0], model.predict(x))


def test_fit_trains_with_the_loss_of_the_task() -> None:
    x, _ = _data()
    y = (x[:, :1] > 0.5).float()
    model = _model(Binary())
    history = fit(model, x, y, learning_rate=1e-12, max_epochs=1)
    expected = Binary().loss(model.eval()(x).outputs, y).mean().item()
    assert objects_are_allclose(history[0]["train_loss"], expected, atol=1e-5)


def test_fit_starts_the_intercept_at_the_mean_target() -> None:
    model = _model()
    x, y = _data()
    fit(model, x, y, learning_rate=1e-12, max_epochs=1)
    assert objects_are_allclose(model.intercept.detach(), y.mean(dim=0))


def test_fit_initializes_the_task_of_an_initialized_model() -> None:
    task = DiscreteTime(num_eval_times=2)
    model = _model(task)
    x, _ = _data()
    model.initialize(x)
    fit(model, x, torch.stack([x[:, 0] + 1.0, torch.ones(8)], dim=1), max_epochs=1)
    assert task.initialized


def test_fit_keeps_the_initialized_task() -> None:
    task = DiscreteTime(num_eval_times=2)
    model = _model(task)
    x, _ = _data()
    target = torch.stack([x[:, 0] + 1.0, torch.ones(8)], dim=1)
    fit(model, x, target, max_epochs=1)
    expected = task.eval_times.clone()
    fit(model, x, target * torch.tensor([2.0, 1.0]), max_epochs=1)
    assert objects_are_equal(task.eval_times, expected)


#######################################
#     Tests for _check_divergence     #
#######################################


@pytest.mark.parametrize(
    "values",
    [
        {"train_objective": 1.0},
        {"train_objective": 1.0, "val_loss": 2.0},
        {"train_objective": 1.0, "val_rmse": float("nan")},
    ],
)
def test_check_divergence_finite_keeps_the_weights(values: dict[str, float]) -> None:
    model = _model()
    expected = _weights(model)
    _check_divergence(model, values, epoch=0, initial_state={})
    assert objects_are_equal(_weights(model), expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_check_divergence_training_objective(value: float) -> None:
    model = _model()
    with pytest.raises(RuntimeError, match=r"epoch 2: the training objective is not finite"):
        _check_divergence(
            model, {"train_objective": value}, epoch=2, initial_state=model.state_dict()
        )


def test_check_divergence_validation_loss() -> None:
    model = _model()
    values = {"train_objective": 1.0, "val_loss": float("nan")}
    with pytest.raises(RuntimeError, match=r"epoch 0: the validation loss is not finite"):
        _check_divergence(model, values, epoch=0, initial_state=model.state_dict())


def test_check_divergence_parameter_restores_the_state() -> None:
    model = _model()
    state = copy.deepcopy(model.state_dict())
    expected = _weights(model)
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))
    with pytest.raises(RuntimeError, match=r"epoch 0: a parameter of the model is not finite"):
        _check_divergence(model, {"train_objective": 1.0}, epoch=0, initial_state=state)
    assert objects_are_equal(_weights(model), expected)


############################################
#     Tests for _validate_not_ensemble     #
############################################


def test_validate_not_ensemble_model() -> None:
    _validate_not_ensemble(_model())


def test_validate_not_ensemble_ensemble() -> None:
    with pytest.raises(TypeError, match=r"fit does not train an Ensemble"):
        _validate_not_ensemble(Ensemble([_model()]))


#######################################
#     Tests for _validate_samples     #
#######################################


def test_validate_samples_valid() -> None:
    assert _validate_samples(torch.zeros(2, 3), torch.zeros(2, 1)) is None


@pytest.mark.parametrize(("num_features", "num_targets"), [(0, 0), (2, 3)])
def test_validate_samples_invalid(num_features: int, num_targets: int) -> None:
    with pytest.raises(ValueError, match=r"same non-zero number of samples"):
        _validate_samples(torch.zeros(num_features, 3), torch.zeros(num_targets, 1))


def test_fit_takes_the_batches_from_the_task() -> None:
    task = Regression()
    task.split_batches = Mock(return_value=(torch.tensor([0, 1]),))
    x, y = _data()
    generator = make_generator()
    fit(
        _model(task),
        x,
        y,
        max_epochs=2,
        batch_size=3,
        shuffle=False,
        generator=generator,
    )
    assert [call.args[1] for call in task.split_batches.call_args_list] == [3, 3]
    assert task.split_batches.call_args.kwargs == {"shuffle": False, "generator": generator}


##################################
#     Tests for _train_epoch     #
##################################


def test_train_epoch_averages_over_the_samples() -> None:
    x, y = _data(3)
    model = _model()
    # A zero learning rate keeps the model, so the average is the loss of all the samples.
    values = _train_epoch(
        model,
        x,
        y,
        penalties=[_Constant()],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
        batches=[torch.tensor([0, 1]), torch.tensor([2])],
    )
    expected = _squared_error(model(x).outputs, y)
    assert objects_are_allclose(values, {"train_loss": expected, "train_objective": expected + 1.0})


###############################
#     Tests for _evaluate     #
###############################


def test_evaluate() -> None:
    x, y = _data(5)
    model = _model().eval()
    values = _evaluate(model, x, y, metrics={"rmse": rmse}, batch_size=2)
    prediction = model(x).outputs
    assert objects_are_allclose(
        values,
        {"val_loss": _squared_error(prediction, y), "val_rmse": rmse(prediction, y).item()},
    )


def test_evaluate_without_metric() -> None:
    values = _evaluate(_model().eval(), *_data(), metrics={}, batch_size=8)
    assert list(values) == ["val_loss"]


###############################################
#     Tests for _validate_validation_data     #
###############################################


@pytest.mark.parametrize("data", [None, torch.zeros(2, 1)])
def test_validate_validation_data_valid(data: torch.Tensor | None) -> None:
    assert _validate_validation_data(data, data, required=False) is None


def test_validate_validation_data_incomplete() -> None:
    with pytest.raises(ValueError, match=r"Expected both val_features and val_target"):
        _validate_validation_data(torch.zeros(2, 1), None, required=False)


def test_validate_validation_data_missing() -> None:
    with pytest.raises(ValueError, match=r"need val_features and val_target"):
        _validate_validation_data(None, None, required=True)


def test_validate_validation_data_empty() -> None:
    with pytest.raises(ValueError, match=r"same non-zero number of samples"):
        _validate_validation_data(torch.zeros(0, 2), torch.zeros(0, 1), required=False)


def _missing_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Return features with missing values, the targets and the mask."""
    x, y = _data()
    missing = torch.zeros_like(x, dtype=torch.bool)
    missing[::3, 0] = True
    return torch.where(missing, torch.nan, x), y, missing


def _missing_model() -> NAM:
    torch.manual_seed(0)
    return NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), missing_values=True)


########################################
#     Tests for the masks of fit     #
########################################


def test_fit_with_mask() -> None:
    x, y, missing = _missing_data()
    history = fit(
        _missing_model(),
        x,
        y,
        missing=missing,
        val_features=x,
        val_target=y,
        val_missing=missing,
        max_epochs=1,
    )
    assert sorted(history[0]) == ["train_loss", "train_objective", "val_loss", "val_rmse"]


def test_fit_with_mask_gives_finite_weights() -> None:
    x, y, missing = _missing_data()
    model = _missing_model()
    fit(model, x, y, missing=missing, max_epochs=2, shuffle=False)
    assert all(torch.isfinite(weight).all() for weight in _weights(model))


def test_fit_batches_the_mask_with_the_rows() -> None:
    x, y, missing = _missing_data()
    model = _missing_model()
    masks = []
    model.register_forward_pre_hook(
        lambda _, args, kwargs: masks.append((args[0], kwargs["missing"])), with_kwargs=True
    )
    fit(model, x, y, missing=missing, max_epochs=1, batch_size=3)
    assert objects_are_equal(
        [torch.isnan(batch) for batch, _ in masks], [mask for _, mask in masks]
    )


@pytest.mark.parametrize("name", ["missing", "val_missing"])
def test_fit_mask_not_matching(name: str) -> None:
    x, y = _data()
    kwargs: dict[str, Any] = {name: torch.ones_like(x, dtype=torch.bool)}
    with pytest.raises(ValueError, match=r"must be NaN"):
        fit(_missing_model(), x, y, val_features=x, val_target=y, **kwargs)


def test_fit_val_missing_without_validation_data() -> None:
    x, y = _data()
    with pytest.raises(ValueError, match=r"val_missing needs val_features"):
        fit(
            _missing_model(),
            x,
            y,
            val_missing=torch.zeros_like(x, dtype=torch.bool),
        )


def test_fit_mask_with_a_model_that_does_not_handle_missing_values() -> None:
    x, y, missing = _missing_data()
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        fit(_model(), x, y, missing=missing)


#####################################
#     Tests for _validate_masks     #
#####################################


def test_validate_masks_without_mask() -> None:
    x, _ = _data()
    assert _validate_masks(x, None, val_features=None, val_missing=None) is None


def test_validate_masks_with_masks() -> None:
    x, _, missing = _missing_data()
    assert _validate_masks(x, missing, val_features=x, val_missing=missing) is None


def test_validate_masks_incorrect_mask() -> None:
    x, _ = _data()
    with pytest.raises(ValueError, match=r"must be NaN"):
        _validate_masks(x, torch.ones_like(x) > 0, val_features=None, val_missing=None)


def test_validate_masks_incorrect_val_mask() -> None:
    x, _ = _data()
    with pytest.raises(ValueError, match=r"must be NaN"):
        _validate_masks(x, None, val_features=x, val_missing=torch.ones_like(x) > 0)


def test_validate_masks_val_missing_without_val_features() -> None:
    x, _ = _data()
    with pytest.raises(ValueError, match=r"val_missing needs val_features"):
        _validate_masks(x, None, val_features=None, val_missing=torch.zeros_like(x) > 0)


def test_train_epoch_stops_before_the_step_of_a_non_finite_objective() -> None:
    model = _model()
    expected = _weights(model)
    x, y = _data()
    values = _train_epoch(
        model,
        x,
        y,
        penalties=[_Infinite()],
        optimizer=torch.optim.Adam(model.parameters()),
        batches=[torch.arange(4), torch.arange(4, 8)],
    )
    assert values["train_objective"] == float("inf")
    assert objects_are_equal(_weights(model), expected)


def test_evaluate_skips_the_metrics_of_a_non_finite_loss() -> None:
    x, y = _data()
    metric = Mock()
    model = _model(_NaNEvaluation()).eval()
    values = _evaluate(model, x, y, metrics={"rmse": metric}, batch_size=4)
    assert list(values) == ["val_loss"]
    metric.assert_not_called()


#######################################
#     Tests for _initialize_model     #
#######################################


def test_initialize_model() -> None:
    model = _model()
    _initialize_model(
        model,
        torch.tensor([[0.0, 2.0], [4.0, 6.0]]),
        torch.zeros(2, 1),
        missing=None,
        val_missing=None,
    )
    assert objects_are_equal(model.scaler.data_range, torch.tensor([4.0, 4.0]))


def test_initialize_model_that_is_initialized() -> None:
    model = _model()
    model.initialize(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
    _initialize_model(model, torch.zeros(2, 2), torch.zeros(2, 1), missing=None, val_missing=None)
    assert objects_are_equal(model.scaler.data_range, torch.tensor([4.0, 4.0]))


def test_initialize_model_passes_the_generator() -> None:
    model, generator = _model(), make_generator()
    with patch.object(model, "initialize") as initialize:
        _initialize_model(
            model,
            torch.zeros(2, 2),
            torch.zeros(2, 1),
            missing=None,
            val_missing=None,
            generator=generator,
        )
    assert initialize.call_args.kwargs["generator"] is generator


@pytest.mark.parametrize("name", ["missing", "val_missing"])
def test_initialize_model_with_a_mask_that_it_does_not_handle(name: str) -> None:
    model = _model()
    masks: dict[str, torch.Tensor | None] = {"missing": None, "val_missing": None}
    masks[name] = torch.zeros(2, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        _initialize_model(
            model,
            torch.zeros(2, 2),
            torch.zeros(2, 1),
            missing=masks["missing"],
            val_missing=masks["val_missing"],
        )
    assert not model.initialized


def test_fit_initializes_the_model() -> None:
    model = _model()
    x, y = _data()
    fit(model, x, y, max_epochs=1)
    assert objects_are_allclose(model.scaler.data_range, x.amax(dim=0) - x.amin(dim=0))


def test_fit_twice_keeps_the_scaling() -> None:
    model = _model()
    x, y = _data()
    fit(model, x, y, max_epochs=1)
    fit(model, 2 * x, y, max_epochs=1)
    assert objects_are_allclose(model.scaler.data_range, x.amax(dim=0) - x.amin(dim=0))


def test_fit_restores_an_uninitialized_model_after_a_divergence() -> None:
    model = _model()
    with pytest.raises(RuntimeError, match=r"The training diverged"):
        fit(model, *_data(), learning_rate=1e30, batch_size=4)
    assert not model.initialized


def test_fit_model_without_trainable_parameter() -> None:
    model = _model()
    model.requires_grad_(False)
    with pytest.raises(TypeError, match=r"The NAM has no trainable parameter"):
        fit(model, *_data())
    assert not model.initialized


def test_fit_validation_features_of_the_wrong_width() -> None:
    model = _model()
    x, y = _data()
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        fit(model, x, y, val_features=torch.zeros(8, 3), val_target=y)
    assert not model.initialized


#########################################
#     Tests for _validate_trainable     #
#########################################


def test_validate_trainable() -> None:
    _validate_trainable(_model())


def test_validate_trainable_with_one_trainable_parameter() -> None:
    model = _model().requires_grad_(False)
    model.bias.requires_grad_(True)
    _validate_trainable(model)


def test_validate_trainable_without_trainable_parameter() -> None:
    with pytest.raises(TypeError, match=r"no trainable parameter"):
        _validate_trainable(_model().requires_grad_(False))


###############################################
#     Tests for _validate_hyperparameters     #
###############################################


def _hyperparameters(**kwargs: Any) -> dict[str, Any]:
    values = {"learning_rate": 0.1, "lr_decay": 1.0, "max_epochs": 1, "batch_size": 1}
    return values | {"patience": None} | kwargs


@pytest.mark.parametrize("patience", [None, 1])
def test_validate_hyperparameters(patience: int | None) -> None:
    _validate_hyperparameters(**_hyperparameters(patience=patience))


@pytest.mark.parametrize(
    "name", ["learning_rate", "lr_decay", "max_epochs", "batch_size", "patience"]
)
def test_validate_hyperparameters_zero(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        _validate_hyperparameters(**_hyperparameters(**{name: 0}))


@pytest.mark.parametrize("name", ["max_epochs", "batch_size", "patience"])
def test_validate_hyperparameters_not_an_integer(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        _validate_hyperparameters(**_hyperparameters(**{name: 1.5}))


######################################
#     Tests for _validate_widths     #
######################################


@pytest.mark.parametrize("val_features", [None, torch.zeros(4, 2)])
def test_validate_widths(val_features: torch.Tensor | None) -> None:
    _validate_widths(_model(), torch.zeros(3, 2), val_features=val_features)


@pytest.mark.parametrize(
    ("features", "val_features"),
    [(torch.zeros(3, 3), None), (torch.zeros(3, 2), torch.zeros(3, 1))],
)
def test_validate_widths_wrong(features: torch.Tensor, val_features: torch.Tensor | None) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _validate_widths(_model(), features, val_features=val_features)


# Regression test: a target of the wrong width raised after ``initialize``, which left the model
# initialized on those data.
def test_fit_incorrect_target_width_does_not_initialize_the_model() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        fit(model, torch.ones(4, 2), torch.zeros(4, 2))
    assert not model.initialized


def test_fit_incorrect_val_target_width_does_not_initialize_the_model() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        fit(
            model,
            torch.ones(4, 2),
            torch.zeros(4, 1),
            val_features=torch.ones(4, 2),
            val_target=torch.zeros(4, 2),
        )
    assert not model.initialized


#######################################
#     Tests for _merge_last_batch     #
#######################################


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ([3, 3, 1], [3, 4]),
        ([3, 1], [4]),
        ([3, 2], [3, 2]),
        ([1, 1, 1], [1, 1, 1]),
        ([1], [1]),
        ([], []),
    ],
)
def test_merge_last_batch_sizes(sizes: list[int], expected: list[int]) -> None:
    batches = torch.arange(sum(sizes)).split(sizes) if sizes else ()
    assert [len(batch) for batch in _merge_last_batch(batches)] == expected


def test_merge_last_batch_keeps_the_rows() -> None:
    batches = torch.arange(5).split(2)
    assert objects_are_equal(torch.cat(tuple(_merge_last_batch(batches))), torch.arange(5))


# Regression test: the batch normalization failed on a last batch of one row.
def test_fit_nbm_with_a_single_row_last_batch() -> None:
    x, y = _data(5)
    x = x[:, :1]
    torch.manual_seed(0)
    model = NBM(Schema.numeric(1), Regression(), num_bases=4, hidden_sizes=(4,))
    assert len(fit(model, x, y, batch_size=4, max_epochs=1)) == 1

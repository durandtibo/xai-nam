from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import as_table, make_generator, make_missing_data, make_missing_model
from xainam.data import Schema
from xainam.models import NAM, NBM, GrandSlamin
from xainam.penalties import MarginalClarityPenalty
from xainam.tasks import Cox, CoxTime, DiscreteTime, EvidentialRegression, Regression
from xainam.training import train_gaminet
from xainam.training.gaminet import _fit_frozen, _validate_data, _validate_options

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.models import AdditiveModel
    from xainam.penalties import BasePenalty
    from xainam.tasks import Task


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.rand(16, 3, generator=make_generator()) - 0.5
    return features, features[:, :1] * features[:, 1:2]


def _build(pairs: list[tuple[int, int]]) -> NAM:
    return NAM(Schema.numeric(3), Regression(), pairs=pairs, hidden_sizes=(4,))


class _Recorder:
    r"""A ``fit`` function that does not train and records its calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, list[bool], list[float]]] = []

    def __call__(self, model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        self.calls.append(
            (
                model.num_terms,
                [p.requires_grad for p in model.blocks[0].parameters()][:1],
                [p.weight for p in penalties if isinstance(p, MarginalClarityPenalty)],
            )
        )


def _train(**kwargs: Any) -> AdditiveModel:
    x, y = _data()
    torch.manual_seed(0)
    options: dict[str, Any] = {
        "fit": _Recorder(),
        "build": _build,
        "heredity": "none",
        "tolerance": 0.0,
    }
    options |= kwargs
    return train_gaminet(
        options.pop("build"),
        as_table(Schema.numeric(x.shape[1]), x, y),
        as_table(Schema.numeric(x.shape[1]), x, y),
        **options,
    )


###################################
#     Tests for train_gaminet     #
###################################


def test_train_gaminet_stages() -> None:
    fit = _Recorder()
    _train(fit=fit, max_pairs=2, clarity_weight=0.3)
    # The main effects, then the pairs with frozen main effects, then the fine tuning.
    assert fit.calls == [(3, [True], []), (5, [False], [0.3]), (5, [True], [0.3])]


@pytest.mark.parametrize(
    "task",
    [Cox(), CoxTime(), DiscreteTime(num_eval_times=2)],
    ids=lambda task: type(task).__qualname__,
)
def test_train_gaminet_task_without_residuals(task: Task) -> None:
    features = torch.rand(4, 3, generator=make_generator())
    # Two groups of a case and a control, which are also valid times and events.
    target = torch.tensor([[1.0, 1.0], [1.0, 0.0], [2.0, 1.0], [2.0, 0.0]])
    fit = _Recorder()
    with pytest.raises(TypeError, match=r"has no residual"):
        train_gaminet(
            lambda pairs: NAM(Schema.numeric(3), task, pairs=pairs, hidden_sizes=(4,)),
            as_table(Schema.numeric(features.shape[1]), features, target),
            as_table(Schema.numeric(features.shape[1]), features, target),
            fit=fit,
        )
    assert fit.calls == []


@pytest.mark.parametrize("name", ["target", "val_target"])
def test_train_gaminet_target_rejected_by_the_task(name: str) -> None:
    x, y = _data()
    targets = {"target": y, "val_target": y} | {name: torch.full_like(y, float("nan"))}
    fit = _Recorder()
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        train_gaminet(
            _build,
            as_table(Schema.numeric(x.shape[1]), x, targets["target"]),
            as_table(Schema.numeric(x.shape[1]), x, targets["val_target"]),
            fit=fit,
        )
    assert fit.calls == []


def test_train_gaminet_builds_no_pair_first_then_the_selected_ones() -> None:
    calls = []

    def build(pairs: list[tuple[int, int]]) -> NAM:
        calls.append(len(pairs))
        return _build(pairs)

    _train(build=build, max_pairs=2)
    assert calls == [0, 2]


@pytest.mark.parametrize(
    "build",
    [
        lambda pairs: NBM(
            Schema.numeric(3), Regression(), pairs=pairs, num_bases=4, hidden_sizes=(4,)
        ),
        lambda pairs: GrandSlamin(Schema.numeric(3), Regression(), pairs=pairs, hidden_sizes=(4,)),
        lambda pairs: NAM(
            Schema.numeric(3), EvidentialRegression(), pairs=pairs, hidden_sizes=(4,)
        ),
    ],
    ids=["NBM", "GrandSlamin", "evidential"],
)
def test_train_gaminet_trains_any_model_with_pairs(build: Any) -> None:
    model = _train(build=build, max_pairs=1)
    assert model.num_terms == 4


def test_train_gaminet_keeps_the_main_effects_of_the_first_stage() -> None:
    models = []

    def fit(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:  # noqa: ARG001
        models.append(model)

    model = _train(fit=fit, max_pairs=1)
    x, _ = _data()
    assert objects_are_equal(model(x).contributions[:, :3], models[0](x).contributions)


def test_train_gaminet_build_without_pair_returns_pairs() -> None:
    with pytest.raises(ValueError, match=r"main effects only"):
        _train(
            build=lambda pairs: NAM(  # noqa: ARG005
                Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)
            )
        )


def test_train_gaminet_build_ignores_the_pairs() -> None:
    with pytest.raises(ValueError, match=r"lacks"):
        _train(
            build=lambda pairs: NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)),  # noqa: ARG005
            max_pairs=1,
        )


def test_train_gaminet_without_pair_skips_the_second_stage() -> None:
    fit = _Recorder()
    model = _train(fit=fit, max_pairs=0)
    assert [call[0] for call in fit.calls] == [3, 3]
    assert model.terms == ((0,), (1,), (2,))


def test_train_gaminet_keeps_a_submodule_frozen_by_fit_in_eval_mode() -> None:
    modes = []

    def fit(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:  # noqa: ARG001
        modes.append(model.blocks[0].training)
        model.blocks[0].eval()

    _train(fit=fit, max_pairs=0)
    assert modes == [True, False]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_train_gaminet_keeps_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    x = torch.rand(32, 3, generator=make_generator(), dtype=torch.float64)
    model = train_gaminet(
        lambda pairs: _build(pairs).to(dtype),
        as_table(Schema.numeric(x.shape[1]), x, x[:, :1]),
        as_table(Schema.numeric(x.shape[1]), x, x[:, :1]),
        fit=_Recorder(),
        max_pairs=1,
    )
    assert model.bias.dtype == dtype


@pytest.mark.parametrize("device", get_available_devices())
def test_train_gaminet_keeps_the_device_of_the_model(device: str) -> None:
    model = _train(build=lambda pairs: _build(pairs).to(device), max_pairs=1)
    assert model.bias.device.type == torch.device(device).type


def test_train_gaminet_keeps_a_main_effect_frozen_by_build() -> None:
    def build(pairs: list[tuple[int, int]]) -> NAM:
        model = _build(pairs)
        next(model.blocks[0].parameters()).requires_grad_(False)
        return model

    model = _train(build=build, max_pairs=1)
    assert not next(model.blocks[0].parameters()).requires_grad


def test_train_gaminet_keeps_the_bias_frozen_by_build() -> None:
    def build(pairs: list[tuple[int, int]]) -> NAM:
        model = _build(pairs)
        model.bias.requires_grad_(False)
        return model

    model = _train(build=build, max_pairs=1)
    assert not model.bias.requires_grad


def test_train_gaminet_returns_trainable_parameters() -> None:
    assert all(p.requires_grad for p in _train().parameters())


@pytest.mark.parametrize("name", ["max_pairs", "clarity_weight", "tolerance"])
def test_train_gaminet_negative_argument(name: str) -> None:
    with pytest.raises(ValueError, match=name.removeprefix("clarity_")):
        _train(**{name: -1})


def test_train_gaminet_unknown_heredity() -> None:
    with pytest.raises(ValueError, match=r"heredity"):
        _train(heredity="medium")


def test_train_gaminet_without_target() -> None:
    x, y = _data()
    with pytest.raises(ValueError, match=r"Expected train with targets"):
        train_gaminet(
            _build,
            as_table(Schema.numeric(3), x),
            as_table(Schema.numeric(3), x, y),
            fit=_Recorder(),
        )


def test_train_gaminet_model_loads_into_a_new_model() -> None:
    model = _train(max_pairs=1)
    target = _build([(i, j) for i, j in model.pairs])
    target.load_state_dict(model.state_dict())
    x, _ = _data()
    assert objects_are_equal(target.eval()(x).outputs, model.eval()(x).outputs)


def test_train_gaminet_returns_the_model_with_the_pairs() -> None:
    model = _train(max_pairs=2)
    assert len(model.blocks) == 2
    assert model.terms[:3] == ((0,), (1,), (2,))
    assert len(model.terms) == 5


#################################
#     Tests for _fit_frozen     #
#################################


def test_fit_frozen_freezes_the_modules_during_the_training() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    flags = []
    _fit_frozen(
        lambda module, _: flags.extend(p.requires_grad for p in module.parameters()),
        model,
        [model[0]],
        (),
    )
    assert flags == [False, False, True, True]


def test_fit_frozen_gives_the_penalties() -> None:
    received = []
    penalty = MarginalClarityPenalty(0.5)
    _fit_frozen(lambda _, penalties: received.extend(penalties), nn.Linear(2, 1), [], (penalty,))
    assert received == [penalty]


def test_fit_frozen_restores_the_flags() -> None:
    model = nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    _fit_frozen(lambda _, __: None, model, [model], ())
    assert model.weight.requires_grad
    assert not model.bias.requires_grad


def test_fit_frozen_restores_the_flags_after_an_error() -> None:
    model = nn.Linear(2, 1)

    def fit(module: nn.Module, penalties: Sequence[BasePenalty]) -> None:  # noqa: ARG001
        msg = "interrupted"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match=r"interrupted"):
        _fit_frozen(fit, model, [model], ())
    assert model.weight.requires_grad


########################################
#     Tests for the missing values     #
########################################


def _build_missing(pairs: list[tuple[int, int]]) -> NAM:
    return make_missing_model(3, pairs=pairs)


def _fit_nothing(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
    pass


def test_train_gaminet_with_missing_values() -> None:
    x, _ = make_missing_data(32, 3)
    model = train_gaminet(
        _build_missing,
        as_table(
            Schema.numeric(x.shape[1], nullable=True), x, torch.nan_to_num(x[:, 1:2] * x[:, 2:3])
        ),
        as_table(
            Schema.numeric(x.shape[1], nullable=True), x, torch.nan_to_num(x[:, 1:2] * x[:, 2:3])
        ),
        fit=_fit_nothing,
        max_pairs=1,
        heredity="none",
    )
    assert model.num_terms == 4


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"heredity": "other"}, r"heredity"),
        ({"clarity_weight": -1.0}, r"clarity_weight"),
        ({"tolerance": -1.0}, r"tolerance"),
        ({"tolerance": float("nan")}, r"tolerance"),
        ({"batch_size": 0}, r"batch_size"),
    ],
)
def test_train_gaminet_bad_argument_raises_before_fit(kwargs: dict[str, Any], match: str) -> None:
    fit = _Recorder()
    with pytest.raises(ValueError, match=match):
        _train(fit=fit, **kwargs)
    assert fit.calls == []


@pytest.mark.parametrize(
    ("schema", "features", "target"),
    [
        (Schema.numeric(2), torch.zeros(4, 2), torch.zeros(4, 1)),
        (Schema.numeric(3), torch.zeros(4, 3), None),
        (Schema.numeric(3), torch.zeros(0, 3), torch.zeros(0, 1)),
    ],
)
def test_train_gaminet_bad_validation_data_raises_before_fit(
    schema: Schema, features: torch.Tensor, target: torch.Tensor | None
) -> None:
    x, y = _data()
    fit = _Recorder()
    with pytest.raises(ValueError, match=r"Expected"):
        train_gaminet(
            _build,
            as_table(Schema.numeric(3), x, y),
            as_table(schema, features, target),
            fit=fit,
        )
    assert fit.calls == []


####################################
#     Tests for _validate_data     #
####################################


def test_validate_data() -> None:
    data = as_table(Schema.numeric(3), torch.zeros(2, 3), torch.zeros(2, 1))
    _validate_data(data, name="train", min_samples=2)


@pytest.mark.parametrize(
    ("rows", "target"), [(2, None), (1, torch.zeros(1, 1))], ids=["no_target", "one_row"]
)
def test_validate_data_invalid(rows: int, target: torch.Tensor | None) -> None:
    data = as_table(Schema.numeric(3), torch.zeros(rows, 3), target)
    with pytest.raises(ValueError, match=r"Expected train with targets and at least 2 rows"):
        _validate_data(data, name="train", min_samples=2)


def test_validate_data_not_table_data() -> None:
    data: Any = torch.zeros(2, 3)
    with pytest.raises(TypeError, match=r"train"):
        _validate_data(data, name="train", min_samples=2)


#######################################
#     Tests for _validate_options     #
#######################################


def _options(**kwargs: Any) -> dict[str, Any]:
    values = {"max_pairs": 0, "heredity": "weak", "clarity_weight": 0.0, "tolerance": 0.0}
    return values | {"batch_size": 1} | kwargs


@pytest.mark.parametrize("heredity", ["none", "weak", "strong"])
def test_validate_options(heredity: str) -> None:
    _validate_options(**_options(heredity=heredity))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_pairs", -1),
        ("heredity", "other"),
        ("clarity_weight", float("inf")),
        ("tolerance", -0.1),
        ("batch_size", 0),
    ],
)
def test_validate_options_invalid(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        _validate_options(**_options(**{name: value}))


@pytest.mark.parametrize("name", ["max_pairs", "batch_size"])
def test_validate_options_not_an_integer(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        _validate_options(**_options(**{name: 1.5}))

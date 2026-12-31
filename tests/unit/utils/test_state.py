from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from xainam.utils.state import _check_config, save_config

#################################
#     Tests for save_config     #
#################################


def _configured(**config: object) -> nn.Linear:
    module = nn.Linear(2, 1)
    save_config(module, **config)
    return module


def test_save_config_saves_the_arguments_sorted() -> None:
    state = _configured(b=[1, 2], a="x").state_dict()
    assert bytes(state["saved_config"].tolist()) == b'{"a": "x", "b": [1, 2]}'


def test_save_config_dtype() -> None:
    assert _configured(a=1).double().get_buffer("saved_config").dtype == torch.uint8


def test_save_config_same_arguments_load() -> None:
    source, target = _configured(a=1), _configured(a=1)
    target.load_state_dict(source.state_dict())
    assert objects_are_equal(target.weight, source.weight)


@pytest.mark.parametrize("value", [2, 10, "1"])
def test_save_config_other_arguments_leave_the_module_unchanged(value: object) -> None:
    source, target = _configured(a=1), _configured(a=value)
    weight = target.weight.detach().clone()
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.load_state_dict(source.state_dict())
    assert objects_are_equal(target.weight.detach(), weight)


def test_save_config_state_dict_without_config_is_reported_as_missing() -> None:
    with pytest.raises(RuntimeError, match=r'Missing key\(s\) in state_dict: "saved_config"'):
        _configured(a=1).load_state_dict(nn.Linear(2, 1).state_dict())


def test_save_config_value_not_in_json() -> None:
    with pytest.raises(TypeError, match=r"object"):
        save_config(nn.Linear(2, 1), a=object())


def test_save_config_converts_the_values() -> None:
    state = _configured(a={2, 1}).state_dict()
    assert bytes(state["saved_config"].tolist()) == b'{"a": [1, 2]}'


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_save_config_value_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"Out of range float values"):
        save_config(nn.Linear(2, 1), a=value)


def test_save_config_module_with_a_config_attribute() -> None:
    module = nn.Linear(2, 1)
    module.saved_config = nn.Identity()
    with pytest.raises(KeyError, match=r"attribute 'saved_config' already exists"):
        save_config(module, a=1)


def test_save_config_merges_the_arguments_of_several_calls() -> None:
    module = _configured(b=1)
    save_config(module, a=2)
    assert bytes(module.get_buffer("saved_config").tolist()) == b'{"a": 2, "b": 1}'


def test_save_config_the_last_call_wins() -> None:
    module = _configured(a=1)
    save_config(module, a=2)
    assert bytes(module.get_buffer("saved_config").tolist()) == b'{"a": 2}'


def test_save_config_twice_registers_one_hook() -> None:
    module = _configured(a=1)
    save_config(module, b=2)
    assert len(module._load_state_dict_pre_hooks) == 1


def test_save_config_checks_the_arguments_of_every_call() -> None:
    source, target = _configured(a=1), _configured(a=2)
    save_config(source, b=3)
    save_config(target, b=3)
    with pytest.raises(RuntimeError, match=r"Expected a state_dict saved with"):
        target.load_state_dict(source.state_dict())


###################################
#     Tests for _check_config     #
###################################


def test_check_config_same_value() -> None:
    module = _configured(a=1)
    assert _check_config(module, module.state_dict(), "") is None


def test_check_config_uses_the_prefix() -> None:
    state = {"block.saved_config": _configured(a=2).get_buffer("saved_config")}
    with pytest.raises(RuntimeError, match=r'saved with \{"a": 1\} for the Linear'):
        _check_config(_configured(a=1), state, "block.")


@pytest.mark.parametrize("device", get_available_devices())
def test_check_config_same_value_on_another_device(device: str) -> None:
    module = _configured(a=1)
    state = {"saved_config": module.get_buffer("saved_config").to(device)}
    assert _check_config(module, state, "") is None


def test_check_config_missing_key() -> None:
    assert _check_config(_configured(a=1), {}, "") is None

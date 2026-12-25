r"""Contain fallback implementations used when ``matplotlib`` dependency
is not available."""

from __future__ import annotations

__all__ = ["matplotlib"]

from typing import TYPE_CHECKING

from coola.utils.fallback.factory import (
    make_fake_class,
    make_fake_function,
    make_fake_module,
)

if TYPE_CHECKING:
    from types import ModuleType

FakeClass: type = make_fake_class("matplotlib")

# Create a fake matplotlib package
matplotlib: ModuleType = make_fake_module(
    "matplotlib",
    axes=make_fake_module("matplotlib.axes", Axes=FakeClass),
    figure=make_fake_module("matplotlib.figure", Figure=FakeClass),
    pyplot=make_fake_module("matplotlib.pyplot", subplots=make_fake_function("matplotlib")),
)

r"""Contain fallback implementations used when ``lightning`` dependency
is not available."""

from __future__ import annotations

__all__ = ["lightning"]

from typing import TYPE_CHECKING

from coola.utils.fallback.factory import (
    make_fake_class,
    make_fake_function,
    make_fake_module,
)

if TYPE_CHECKING:
    from types import ModuleType

FakeClass: type = make_fake_class("lightning")

# Create a fake lightning package
lightning: ModuleType = make_fake_module(
    "lightning",
    LightningModule=FakeClass,
    Trainer=FakeClass,
    seed_everything=make_fake_function("lightning"),
)

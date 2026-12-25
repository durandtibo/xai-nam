r"""Contain fallback implementations used when ``sklearn`` dependency is
not available."""

from __future__ import annotations

__all__ = ["sklearn"]

from typing import TYPE_CHECKING

from coola.utils.fallback.factory import make_fake_function, make_fake_module

if TYPE_CHECKING:
    from types import ModuleType

# Create a fake sklearn package
sklearn: ModuleType = make_fake_module(
    "sklearn",
    datasets=make_fake_module(
        "sklearn.datasets", fetch_california_housing=make_fake_function("sklearn")
    ),
)

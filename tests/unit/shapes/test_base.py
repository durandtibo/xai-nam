from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from xainam.shapes import BaseShapeModule

if TYPE_CHECKING:
    import torch


class _Identity(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input


#####################################
#     Tests for BaseShapeModule     #
#####################################


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features"])
def test_base_shape_module_stores_sizes(name: str) -> None:
    assert (
        getattr(_Identity(2, 3, 4), name)
        == {"num_terms": 2, "in_features": 3, "out_features": 4}[name]
    )


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features"])
def test_base_shape_module_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_terms": 2, "in_features": 3, "out_features": 4} | {name: 0}
    with pytest.raises(ValueError, match=name):
        _Identity(**kwargs)


def test_base_shape_module_forward_is_abstract() -> None:
    assert BaseShapeModule.__abstractmethods__ == frozenset({"forward"})

from __future__ import annotations

from types import ModuleType

import pytest
from coola.utils.imports import MissingPackageError

from xainam.utils.fallback.matplotlib import matplotlib

#####################################
#     Tests for fake matplotlib     #
#####################################


def test_matplotlib_is_module() -> None:
    assert isinstance(matplotlib, ModuleType)


@pytest.mark.parametrize(
    "function",
    [matplotlib.axes.Axes, matplotlib.figure.Figure, matplotlib.pyplot.subplots],
    ids=["axes", "figure", "subplots"],
)
def test_matplotlib_attribute_raises(function: type) -> None:
    with pytest.raises(MissingPackageError, match=r"'matplotlib' package is required"):
        function()

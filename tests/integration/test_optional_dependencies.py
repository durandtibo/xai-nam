from __future__ import annotations

import subprocess
import sys

import pytest

############################################
#     Tests for the optional libraries     #
############################################

PACKAGES = [
    "xainam",
    "xainam.data",
    "xainam.datasets",
    "xainam.explain",
    "xainam.interactions",
    "xainam.losses",
    "xainam.metrics",
    "xainam.models",
    "xainam.nn",
    "xainam.penalties",
    "xainam.plot",
    "xainam.report",
    "xainam.shapes",
    "xainam.testing",
    "xainam.training",
    "xainam.utils",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_import_does_not_load_optional_library(name: str) -> None:
    result = subprocess.run(
        [sys.executable, "-"],
        input=f"import sys, {name}; print(*sys.modules)",
        capture_output=True,
        check=True,
        text=True,
    )
    loaded = set(result.stdout.split())
    assert not loaded & {"matplotlib", "pandas", "polars", "pyarrow", "sklearn"}

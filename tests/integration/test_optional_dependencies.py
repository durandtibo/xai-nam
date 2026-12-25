from __future__ import annotations

import subprocess
import sys

import pytest

############################################
#     Tests for the optional libraries     #
############################################


@pytest.mark.parametrize("package", ["lightning", "matplotlib", "pandas", "sklearn"])
def test_import_xainam_does_not_load_optional_library(package: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, xainam, xainam.data, xainam.losses, xainam.metrics, xainam.models, "
                "xainam.penalties, xainam.explain, xainam.utils.imports; print(*sys.modules)"
            ),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    assert package not in result.stdout.split()

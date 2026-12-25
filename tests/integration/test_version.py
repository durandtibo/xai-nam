from __future__ import annotations

import subprocess
import sys

############################################
#     Tests for importing the package     #
############################################


def test_import_in_a_new_interpreter_has_a_version() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import xainam; print(xainam.__version__)"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert result.stdout.strip() != "0.0.0+unknown"

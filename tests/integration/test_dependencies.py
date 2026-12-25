r"""Test that ``torch``, ``coola`` and ``rich`` are the only required
dependencies."""

from __future__ import annotations

import pkgutil
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import xainam

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"

########################################
#     Tests for the dependencies     #
########################################


def test_required_dependencies() -> None:
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    names = sorted(
        re.split(r"[ <>=~!\[;]", dependency, maxsplit=1)[0] for dependency in dependencies
    )
    assert names == ["coola", "rich", "torch"]


def test_modules_import_without_the_optional_libraries() -> None:
    modules = [m.name for m in pkgutil.walk_packages(xainam.__path__, "xainam.")]
    # The lightning module is the only one that needs its library to be imported.
    modules.remove("xainam.training.lightning")
    code = "\n".join(
        [
            "import sys",
            "for name in ('lightning', 'matplotlib', 'sklearn', 'numpy', 'pandas'):",
            "    sys.modules[name] = None",
            *[f"import {module}" for module in modules],
        ]
    )
    result = subprocess.run(
        [sys.executable, "-"], input=code, capture_output=True, check=False, text=True
    )
    assert result.returncode == 0, result.stderr

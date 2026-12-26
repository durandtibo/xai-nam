from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from tests.conftest import lightning_available, matplotlib_available

EXAMPLES = Path(__file__).parents[2] / "examples"

##################################
#     Tests for the examples     #
##################################


@lightning_available
@matplotlib_available
@pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning")
@pytest.mark.filterwarnings("ignore:GPU available but not used:UserWarning")
@pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:You defined a `validation_step`:UserWarning")
def test_nam_synthetic(tmp_path: Path) -> None:
    output = tmp_path / "curves.png"
    script = runpy.run_path(str(EXAMPLES / "nam_synthetic.py"))
    script["main"](["--num-samples=64", "--max-epochs=1", f"--output={output}"])
    assert output.stat().st_size > 0


@lightning_available
@matplotlib_available
@pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning")
@pytest.mark.filterwarnings("ignore:GPU available but not used:UserWarning")
@pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:You defined a `validation_step`:UserWarning")
def test_nam_synthetic_default_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_synthetic.py"))
    monkeypatch.chdir(tmp_path)
    script["main"](["--num-samples=64", "--max-epochs=1"])
    assert (tmp_path / "tmp" / "results" / "shape_curves.png").stat().st_size > 0


@lightning_available
@matplotlib_available
@pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning")
@pytest.mark.filterwarnings("ignore:GPU available but not used:UserWarning")
@pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:You defined a `validation_step`:UserWarning")
def test_nam_quickstart() -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_quickstart.py"))
    _, shape_errors = script["main"](num_samples=64, num_steps=2)
    assert list(shape_errors) == ["linear", "quadratic", "sine", "zero"]

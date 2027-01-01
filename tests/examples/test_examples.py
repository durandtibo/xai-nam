from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import torch
from coola.equality import objects_are_equal

from tests.conftest import matplotlib_available
from xainam.data import Schema
from xainam.data.synthetic import make_additive_data
from xainam.models import NAM
from xainam.tasks import Regression

EXAMPLES = Path(__file__).parents[2] / "examples"

##################################
#     Tests for the examples     #
##################################


@matplotlib_available
def test_nam_synthetic(tmp_path: Path) -> None:
    output = tmp_path / "curves.png"
    script = runpy.run_path(str(EXAMPLES / "nam_synthetic.py"))
    script["main"](["--num-samples=64", "--max-epochs=1", f"--output={output}"])
    assert output.stat().st_size > 0


@matplotlib_available
def test_nam_synthetic_default_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_synthetic.py"))
    monkeypatch.chdir(tmp_path)
    script["main"](["--num-samples=64", "--max-epochs=1"])
    assert (tmp_path / "tmp" / "results" / "shape_curves.png").stat().st_size > 0


@matplotlib_available
def test_nam_quickstart() -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_quickstart.py"))
    _, shape_errors = script["main"](num_samples=64, num_steps=2)
    assert list(shape_errors) == ["linear", "quadratic", "sine", "zero"]


@pytest.mark.parametrize(
    ("error", "results"),
    [(0.12, ["[green]✓ pass[/]"]), (0.13, ["[bold red]✗ fail[/]"])],
)
def test_nam_quickstart_results_table_test_error(error: float, results: list[str]) -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_quickstart.py"))
    table = script["make_results_table"](error, {})
    assert list(table.columns[3].cells) == results


def test_nam_quickstart_results_table_shape_errors() -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_quickstart.py"))
    table = script["make_results_table"](0.1, {"linear": 0.05, "sine": 0.06})
    assert [list(column.cells) for column in table.columns] == [
        ["test predictions", "shape of linear", "shape of sine"],
        ["0.1000", "0.0500", "0.0600"],
        ["0.12", "0.05", "0.05"],
        ["[green]✓ pass[/]", "[green]✓ pass[/]", "[bold red]✗ fail[/]"],
    ]


def test_nam_quickstart_train_updates_model() -> None:
    script = runpy.run_path(str(EXAMPLES / "nam_quickstart.py"))
    torch.manual_seed(0)
    data = make_additive_data(16, names=("linear",), generator=torch.Generator().manual_seed(0))
    model = NAM(schema=Schema.numeric(1), task=Regression(), hidden_sizes=(4,))
    before = [parameter.clone() for parameter in model.parameters()]
    script["train"](model, data, data, num_steps=1)
    assert not objects_are_equal(list(model.parameters()), before)

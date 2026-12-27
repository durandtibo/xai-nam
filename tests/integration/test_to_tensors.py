r"""Test that the tensors of ``to_tensors`` fit the models and the
preprocessing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from coola.equality import objects_are_equal
from coola.utils.imports import is_polars_available, module_available

from tests.conftest import polars_available, xaidata_available
from xainam.data import MinMaxScaler, to_tensors
from xainam.models import NATT

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

if is_polars_available():
    import polars as pl

if module_available("xaidata"):
    from xaidata.datasets import BaseDataset

################################
#     Tests for to_tensors     #
################################


@polars_available
def test_to_tensors_with_scaler_and_natt() -> None:
    frame = pl.DataFrame(
        {"age": [20.0, 30.0, 40.0], "sex": ["Male", "Female", None], "label": [0, 1, 1]},
        schema_overrides={"sex": pl.Enum(["Female", "Male"])},
    )
    data = to_tensors(frame, targets=("label",))
    scaler = MinMaxScaler(2, features=data.numerical_features).fit(data.features)
    model = NATT(num_features=2, categorical_features=data.categorical_features, embedding_dim=8)
    assert model(scaler(data.features)).prediction.shape == (3, 1)


@xaidata_available
def test_to_tensors_with_xaidata_dataset(tmp_path: Path) -> None:
    class LocalDataset(BaseDataset):
        name = "local"
        license = "CC0 1.0"
        target_names = ("y",)

        def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            del paths  # The dataset has no file.
            return pl.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})

    raw = LocalDataset(data_dir=tmp_path).fetch()
    data = to_tensors(raw.frame, targets=raw.target_names)
    assert objects_are_equal(data.features, torch.tensor([[1.0], [2.0]]))
    assert objects_are_equal(data.targets, torch.tensor([[0.0], [1.0]]))

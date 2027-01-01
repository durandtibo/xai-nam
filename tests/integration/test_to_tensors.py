r"""Test that the tensors of ``to_tensors`` fit the models and the
preprocessing."""

from __future__ import annotations

import torch
from coola.utils.imports import is_polars_available

from tests.conftest import polars_available
from xainam.data import Categorical, MinMaxScaler, Numeric, Schema, to_tensors
from xainam.models import NATT
from xainam.tasks import Regression

if is_polars_available():
    import polars as pl

################################
#     Tests for to_tensors     #
################################


@polars_available
def test_to_tensors_with_scaler_and_natt() -> None:
    frame = pl.DataFrame(
        {"age": [20.0, 30.0, 40.0], "sex": ["Male", "Female", None], "label": [0, 1, 1]},
        schema_overrides={"sex": pl.Enum(["Female", "Male"])},
    )
    data = to_tensors(frame, target=("label",))
    scaler = MinMaxScaler(2, features=data.numerical_features).fit(
        data.features, missing=data.missing
    )
    model = NATT(
        schema=Schema([Numeric("age", nullable=True), Categorical("sex", ("Female", "Male"))]),
        task=Regression(),
        embedding_dim=8,
        missing_values=True,
    )
    output = model(scaler(data.features), missing=data.missing)
    assert torch.isfinite(output.outputs).all()

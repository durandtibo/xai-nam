r"""Test that the tensors of ``to_tensors`` fit the models and the
preprocessing."""

from __future__ import annotations

from tests.conftest import polars_available
from xainam.data import MinMaxScaler
from xainam.datasets import to_tensors
from xainam.models import NATT
from xainam.utils.imports import is_polars_available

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
    data = to_tensors(frame, targets=("label",))
    scaler = MinMaxScaler(2, features=data.numerical_features).fit(data.features)
    model = NATT(num_features=2, categorical_features=data.categorical_features, embedding_dim=8)
    assert model(scaler(data.features)).prediction.shape == (3, 1)

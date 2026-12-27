from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from tests.conftest import polars_available
from xainam.datasets import CreditCardFraudDataset, fetch_credit_card_fraud
from xainam.datasets.credit import FILENAME
from xainam.utils.imports import is_polars_available

if TYPE_CHECKING:
    from pathlib import Path

if is_polars_available():
    import polars as pl

COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]

############################################
#     Tests for CreditCardFraudDataset     #
############################################


def test_credit_card_fraud_dataset_path(tmp_path: Path) -> None:
    assert CreditCardFraudDataset(data_dir=tmp_path).path == tmp_path / "credit_card_fraud"


@polars_available
def test_credit_card_fraud_dataset_read(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    header = ",".join(f'"{name}"' for name in COLUMNS)
    path.write_text(f'{header}\n{",".join(["0"] * 30)},"0"\n{",".join(["1.5"] * 30)},"1"\n')
    frame = CreditCardFraudDataset()._read({FILENAME: path})
    assert frame.columns == COLUMNS
    assert frame.rows() == [(*[0.0] * 30, 0), (*[1.5] * 30, 1)]
    assert frame.dtypes == [pl.Float64] * 30 + [pl.Int64]


#############################################
#     Tests for fetch_credit_card_fraud     #
#############################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_credit_card_fraud_arguments(tmp_path: Path, download: bool) -> None:
    with patch.object(CreditCardFraudDataset, "fetch", autospec=True) as fetch:
        fetch_credit_card_fraud(data_dir=tmp_path, download=download)
    assert fetch.call_args.args[0].path == tmp_path / "credit_card_fraud"
    assert fetch.call_args.kwargs == {"download": download}


@polars_available
def test_fetch_credit_card_fraud_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        fetch_credit_card_fraud(data_dir=tmp_path, download=False)

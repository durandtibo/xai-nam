from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import torch
from coola.utils.imports import MissingPackageError

from tests.conftest import polars_available
from xainam.datasets import BaseDataset, RawData, RemoteFile, TabularData, get_data_dir
from xainam.datasets.base import _read_env_file_value
from xainam.utils.imports import is_polars_available

if is_polars_available():
    import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

CONTENT = b"1,2\n"
FILE = RemoteFile(
    "data.csv",
    url="https://example.com/data.csv",
    sha256=hashlib.sha256(CONTENT).hexdigest(),
)


def make_data(**kwargs: Any) -> TabularData:
    arguments: dict[str, Any] = {
        "features": torch.zeros(3, 2),
        "targets": torch.zeros(3, 1),
        "feature_names": ("a", "b"),
        "target_names": ("y",),
    }
    return TabularData(**(arguments | kwargs))


class FakeDataset(BaseDataset):
    name = "fake"
    license = "CC0 1.0"
    target_names = ("y",)
    files = (FILE,)

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        return pl.DataFrame(
            {"files": [",".join(paths)], "y": ["b"]}, schema_overrides={"y": pl.Enum(["a", "b"])}
        )


@pytest.fixture
def dataset(tmp_path: Path) -> FakeDataset:
    return FakeDataset(data_dir=tmp_path)


@pytest.fixture
def downloaded(dataset: FakeDataset) -> FakeDataset:
    dataset.path.mkdir()
    dataset.path.joinpath("data.csv").write_bytes(CONTENT)
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
    return dataset


@pytest.fixture
def download() -> Iterator[Any]:
    def write(url: str, dst: str, **kwargs: Any) -> None:  # noqa: ARG001
        Path(dst).write_bytes(CONTENT)

    with patch("xainam.datasets.base.download_url_to_file", side_effect=write) as mock:
        yield mock


##################################
#     Tests for get_data_dir     #
##################################


def test_get_data_dir_argument(tmp_path: Path) -> None:
    assert get_data_dir(str(tmp_path)) == tmp_path


def test_get_data_dir_expands_user() -> None:
    assert get_data_dir("~/data") == Path.home().resolve() / "data"


def test_get_data_dir_relative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert get_data_dir("data") == tmp_path / "data"


def test_get_data_dir_file_uri_remote_host() -> None:
    with pytest.raises(ValueError, match=r"file URI with a host is not supported"):
        get_data_dir("file://server/data")


def test_get_data_dir_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAINAM_DATA_DIR", str(tmp_path))
    assert get_data_dir() == tmp_path


@pytest.mark.parametrize("value", [None, ""])
def test_get_data_dir_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAINAM_DATA_DIR", raising=False)
    if value is not None:
        monkeypatch.setenv("XAINAM_DATA_DIR", value)
    assert get_data_dir() == Path.home().joinpath(".cache", "xainam", "datasets").resolve()


@pytest.mark.parametrize("value", [None, ""])
def test_get_data_dir_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAINAM_DATA_DIR", raising=False)
    if value is not None:
        monkeypatch.setenv("XAINAM_DATA_DIR", value)
    tmp_path.joinpath(".env").write_text("XAINAM_DATA_DIR=~/from-file\n")
    assert get_data_dir() == Path.home().resolve() / "from-file"


def test_get_data_dir_env_var_before_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XAINAM_DATA_DIR", "from-env")
    tmp_path.joinpath(".env").write_text("XAINAM_DATA_DIR=from-file\n")
    assert get_data_dir() == tmp_path / "from-env"


def test_get_data_dir_argument_before_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    tmp_path.joinpath(".env").write_text("XAINAM_DATA_DIR=from-file\n")
    assert get_data_dir("argument") == tmp_path / "argument"


##########################################
#     Tests for _read_env_file_value     #
##########################################


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("NAME=/data", "/data"),
        ("  NAME = /data  ", "/data"),
        ("export NAME=/data", "/data"),
        ('NAME="/my data # 1"', "/my data # 1"),
        ("NAME='/data' # comment", "/data"),
        ("NAME=/data # comment", "/data"),
        ("NAME=/data#1", "/data#1"),
        ("NAME= # comment", ""),
        ("NAME=", ""),
        ('NAME="/data', '"/data'),
        ("\ufeffNAME=/data", "/data"),
        ("NAME=/first\nNAME=/last", "/last"),
        ("OTHER=1\nNAME=/data\n", "/data"),
        ("# NAME=/data", None),
        ("NAME_2=/data", None),
        ("NAME", None),
        ("", None),
    ],
)
def test_read_env_file_value(tmp_path: Path, content: str, expected: str | None) -> None:
    path = tmp_path / ".env"
    path.write_text(content, encoding="utf-8")
    assert _read_env_file_value(path, "NAME") == expected


def test_read_env_file_value_missing_file(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path / ".env", "NAME") is None


def test_read_env_file_value_directory(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path, "NAME") is None


#################################
#     Tests for TabularData     #
#################################


def test_tabular_data_class_names_default() -> None:
    assert make_data().class_names == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"features": torch.zeros(3)}, r"features.ndim"),
        ({"targets": torch.zeros(3)}, r"targets.ndim"),
        ({"targets": torch.zeros(2, 1)}, r"number of targets"),
        ({"feature_names": ("a",)}, r"number of feature names"),
        ({"target_names": ()}, r"number of target names"),
        ({"categories": {2: ("a",)}}, r"column of categories"),
        ({"categories": {-1: ("a",)}}, r"column of categories"),
    ],
)
def test_tabular_data_incorrect_shape(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_data(**kwargs)


def test_tabular_data_categories_default() -> None:
    assert make_data().categories == {}


def test_tabular_data_categorical_features_default() -> None:
    assert make_data().categorical_features == {}


def test_tabular_data_categorical_features() -> None:
    data = make_data(categories={1: ("a", "b", "c"), 0: ("d",)})
    assert list(data.categorical_features.items()) == [(0, 1), (1, 3)]


def test_tabular_data_numerical_features_default() -> None:
    assert make_data().numerical_features == (0, 1)


def test_tabular_data_numerical_features() -> None:
    assert make_data(categories={0: ("a",)}).numerical_features == (1,)


def test_tabular_data_summary() -> None:
    assert make_data(class_names=("n", "p")).summary() == (
        "TabularData(\n"
        "  (num_examples): 3\n"
        "  (num_features): 2\n"
        "  (num_outputs): 1\n"
        "  (target_names): ('y',)\n"
        "  (class_names): ('n', 'p')\n"
        "  (dtype): torch.float32\n"
        "  (device): cpu\n"
        ")"
    )


#############################
#     Tests for RawData     #
#############################


@polars_available
def test_raw_data_incorrect_target() -> None:
    with pytest.raises(ValueError, match=r"target"):
        RawData(frame=pl.DataFrame({"x": [1]}), target_names=("y",), license="CC0 1.0")


#################################
#     Tests for BaseDataset     #
#################################


def test_base_dataset_path(tmp_path: Path) -> None:
    assert FakeDataset(data_dir=tmp_path).path == tmp_path / "fake"


def test_base_dataset_repr(dataset: FakeDataset) -> None:
    assert repr(dataset) == f"FakeDataset(path={dataset.path})"


def test_base_dataset_cache_path(dataset: FakeDataset) -> None:
    assert dataset.cache_path == dataset.path / "data-v1.parquet"


def test_base_dataset_cache_filename(dataset: FakeDataset) -> None:
    assert dataset._cache_filename() == "data-v1.parquet"


def test_base_dataset_remote_files(dataset: FakeDataset) -> None:
    assert dataset._remote_files() == (FILE,)


@polars_available
def test_base_dataset_is_downloaded_true(downloaded: FakeDataset) -> None:
    assert downloaded.is_downloaded()


def test_base_dataset_is_downloaded_false(dataset: FakeDataset) -> None:
    assert not dataset.is_downloaded()


def test_base_dataset_is_valid_missing(dataset: FakeDataset) -> None:
    assert not dataset._is_valid(FILE)


@polars_available
def test_base_dataset_is_valid_corrupted(downloaded: FakeDataset) -> None:
    downloaded.path.joinpath("data.csv").write_bytes(b"corrupted")
    assert not downloaded._is_valid(FILE)


@polars_available
def test_base_dataset_download(dataset: FakeDataset, download: Any) -> None:
    dataset.download()
    download.assert_called_once_with(
        FILE.url, str(dataset.path / "data.csv"), hash_prefix=FILE.sha256, progress=False
    )


@polars_available
@pytest.mark.usefixtures("download")
def test_base_dataset_download_writes_the_frame(dataset: FakeDataset) -> None:
    dataset.download()
    assert pl.read_parquet(dataset.cache_path)["files"].to_list() == ["data.csv"]


@polars_available
@pytest.mark.usefixtures("download")
def test_base_dataset_download_leaves_no_temporary_file(dataset: FakeDataset) -> None:
    dataset.download()
    assert sorted(path.name for path in dataset.path.iterdir()) == ["data-v1.parquet", "data.csv"]


@polars_available
def test_base_dataset_download_available(downloaded: FakeDataset, download: Any) -> None:
    downloaded.path.joinpath("data.csv").unlink()
    downloaded.download()
    download.assert_not_called()


@polars_available
def test_base_dataset_download_valid_file(downloaded: FakeDataset, download: Any) -> None:
    downloaded.cache_path.unlink()
    downloaded.download()
    download.assert_not_called()


@polars_available
def test_base_dataset_download_force(downloaded: FakeDataset, download: Any) -> None:
    downloaded.download(force=True)
    download.assert_called_once()
    assert downloaded.load().frame["y"].to_list() == ["b"]


@polars_available
def test_base_dataset_download_corrupted_file(downloaded: FakeDataset, download: Any) -> None:
    downloaded.cache_path.unlink()
    downloaded.path.joinpath("data.csv").write_bytes(b"corrupted")
    downloaded.download()
    download.assert_called_once()


@polars_available
def test_base_dataset_download_error(dataset: FakeDataset) -> None:
    with (
        patch("xainam.datasets.base.download_url_to_file", side_effect=OSError("offline")),
        pytest.raises(OSError, match=r"offline"),
    ):
        dataset.download()
    assert not dataset.is_downloaded()


@polars_available
@pytest.mark.usefixtures("download")
def test_base_dataset_load(dataset: FakeDataset) -> None:
    dataset.download()
    raw = dataset.load()
    assert raw.frame.to_dicts() == [{"files": "data.csv", "y": "b"}]
    assert raw.frame.schema["y"] == pl.Enum(["a", "b"])
    assert raw.target_names == ("y",)
    assert raw.license == "CC0 1.0"


@polars_available
def test_base_dataset_load_not_downloaded(dataset: FakeDataset) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.load()


@polars_available
def test_base_dataset_fetch(dataset: FakeDataset, download: Any) -> None:
    assert dataset.fetch().frame.height == 1
    download.assert_called_once()


@polars_available
def test_base_dataset_fetch_no_download(dataset: FakeDataset, download: Any) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)
    download.assert_not_called()


@pytest.mark.parametrize("method", ["download", "load"])
def test_base_dataset_without_polars(dataset: FakeDataset, method: str) -> None:
    with (
        patch("xainam.utils.imports.is_polars_available", return_value=False),
        pytest.raises(MissingPackageError, match=r"'polars' package is required"),
    ):
        getattr(dataset, method)()

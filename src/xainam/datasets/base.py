r"""Contain the common interface of the datasets."""

from __future__ import annotations

__all__ = ["BaseDataset", "RemoteFile", "TabularData", "get_data_dir"]

import hashlib
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from coola.formatting.structure import str_indent, str_mapping
from coola.utils.path import sanitize_path
from coola.validation import validate_in
from torch.hub import download_url_to_file

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

DATA_DIR_ENV_VAR = "XAINAM_DATA_DIR"
ENV_FILE = ".env"


def _read_env_file_value(path: Path, name: str) -> str | None:
    r"""Read the value of a variable in a ``.env`` file.

    The lines are ``NAME=value``, optionally preceded by ``export``. The
    value can be quoted with ``'`` or ``"``. A ``#`` at the start of an
    unquoted value or after a space starts a comment. The variables in a
    value (for example ``$HOME``) are not expanded. The file is not
    loaded in the environment.

    Args:
        path: The path of the file.
        name: The name of the variable.

    Returns:
        The value of the last assignment of the variable, or ``None``
            if the file does not exist or does not assign it.
    """
    if not path.is_file():
        return None
    result = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().removeprefix("export ").partition("=")
        if not separator or key.strip() != name:
            continue
        value = value.strip()
        quoted = re.match(r"""(["'])(.*?)\1""", value)
        result = quoted[2] if quoted else re.split(r"(?:^|\s)#", value)[0].rstrip()
    return result


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    r"""Return the directory where the datasets are stored.

    Args:
        data_dir: The directory. ``None`` means the first value that
            is set and not empty among the environment variable
            ``XAINAM_DATA_DIR`` and ``XAINAM_DATA_DIR`` in the ``.env``
            file of the current working directory, otherwise
            ``~/.cache/xainam/datasets``.

    Returns:
        The absolute path of the directory, with ``~`` expanded and the
            symbolic links resolved. It is not created.

    Raises:
        ValueError: if the directory is a ``file://`` URI with a remote
            host, or if the home directory of ``~user`` cannot be found.

    Example:
        ```pycon
        >>> from xainam.datasets import get_data_dir
        >>> get_data_dir("/tmp/datasets").name
        'datasets'

        ```
    """
    if data_dir is None:
        data_dir = (
            os.environ.get(DATA_DIR_ENV_VAR)
            or _read_env_file_value(Path(ENV_FILE), DATA_DIR_ENV_VAR)
            or "~/.cache/xainam/datasets"
        )
    return sanitize_path(data_dir)


@dataclass(frozen=True)
class RemoteFile:
    r"""A file of a dataset that can be downloaded.

    Args:
        filename: The name of the file in the directory of the dataset.
        url: The URL of the file.
        sha256: The SHA-256 digest of the file, in hexadecimal.

    Example:
        ```pycon
        >>> from xainam.datasets import RemoteFile
        >>> file = RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64)
        >>> file.filename
        'data.csv'

        ```
    """

    filename: str
    url: str
    sha256: str


@dataclass(frozen=True)
class TabularData:
    r"""A tabular dataset loaded in memory.

    Args:
        features: The features, of shape
            ``(num_examples, num_features)``.
        targets: The targets, of shape ``(num_examples, num_outputs)``.
        feature_names: The name of each feature.
        target_names: The name of each output.
        class_names: The name of each class of a classification
            target, where the position is the value in ``targets``. It
            is empty for the other targets.
        categories: The labels of each categorical feature, indexed
            by the column of the feature. The values of the column
            are the positions in the labels, and NaN for a missing
            category.

    Raises:
        ValueError: if the shapes of the tensors and the number of names
            do not match, or if ``categories`` has a column out of
            range.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.datasets import TabularData
        >>> data = TabularData(
        ...     features=torch.zeros(4, 2),
        ...     targets=torch.zeros(4, 1),
        ...     feature_names=("age", "income"),
        ...     target_names=("default",),
        ...     class_names=("no", "yes"),
        ... )
        >>> data.features.shape
        torch.Size([4, 2])

        ```
    """

    features: torch.Tensor
    targets: torch.Tensor
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    class_names: tuple[str, ...] = ()
    categories: Mapping[int, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_in(self.features.ndim, (2,), name="features.ndim")
        validate_in(self.targets.ndim, (2,), name="targets.ndim")
        num_examples, num_features = self.features.shape
        validate_in(self.targets.shape[0], (num_examples,), name="number of targets")
        validate_in(len(self.feature_names), (num_features,), name="number of feature names")
        validate_in(len(self.target_names), (self.targets.shape[1],), name="number of target names")
        for index in self.categories:
            validate_in(index, range(num_features), name="column of categories")

    @property
    def categorical_features(self) -> dict[int, int]:
        r"""The number of categories of each categorical feature,
        indexed by the column, in the order of the columns. It is the
        ``categorical_features`` argument of ``NATT``.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.datasets import TabularData
            >>> data = TabularData(
            ...     features=torch.zeros(4, 2),
            ...     targets=torch.zeros(4, 1),
            ...     feature_names=("age", "sex"),
            ...     target_names=("default",),
            ...     categories={1: ("Female", "Male")},
            ... )
            >>> data.categorical_features
            {1: 2}
            >>> data.numerical_features
            (0,)

            ```
        """
        return {index: len(self.categories[index]) for index in sorted(self.categories)}

    @property
    def numerical_features(self) -> tuple[int, ...]:
        r"""The columns of the features that are not categorical, in
        order.

        It is the ``features`` argument of ``MinMaxScaler``.
        """
        return tuple(i for i in range(self.features.shape[1]) if i not in self.categories)

    def summary(self) -> str:
        r"""Return a string that summarizes the dataset.

        Returns:
            The number of examples, features and outputs, the names of
            the targets and classes, and the data type and device of
            the features.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.datasets import TabularData
            >>> data = TabularData(
            ...     features=torch.zeros(4, 2),
            ...     targets=torch.zeros(4, 1),
            ...     feature_names=("age", "income"),
            ...     target_names=("price",),
            ... )
            >>> print(data.summary())
            TabularData(
              (num_examples): 4
              (num_features): 2
              (num_outputs): 1
              (target_names): ('price',)
              (class_names): ()
              (dtype): torch.float32
              (device): cpu
            )

            ```
        """
        args = str_indent(
            str_mapping(
                {
                    "num_examples": self.features.shape[0],
                    "num_features": self.features.shape[1],
                    "num_outputs": self.targets.shape[1],
                    "target_names": self.target_names,
                    "class_names": self.class_names,
                    "dtype": self.features.dtype,
                    "device": self.features.device,
                }
            )
        )
        return f"{type(self).__qualname__}(\n  {args}\n)"


class BaseDataset(ABC):
    r"""Define the interface of a dataset that is downloaded once, then
    loaded from the disk.

    A child class sets the class attributes ``name``, the name of the
    directory of the dataset, and ``files``, the files to download, and
    implements ``_read``. The options specific to a dataset are
    arguments of its constructor.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            The files are stored in its ``name`` subdirectory.

    Example:
        ```pycon
        >>> from xainam.datasets import FicoHelocDataset
        >>> dataset = FicoHelocDataset(data_dir="/tmp/datasets")
        >>> dataset.path.name
        'fico_heloc'
        >>> data = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name: ClassVar[str]
    files: ClassVar[tuple[RemoteFile, ...]]

    def __init__(self, *, data_dir: Path | str | None = None) -> None:
        self.path = get_data_dir(data_dir) / self.name

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}(path={self.path})"

    def is_downloaded(self) -> bool:
        r"""Indicate if all the files are on the disk and have the
        expected content.

        Returns:
            ``True`` if all the files are present and valid.
        """
        return all(self._is_valid(file) for file in self.files)

    def download(self, *, force: bool = False) -> None:
        r"""Download the files that are missing or whose content is not
        the expected one.

        Args:
            force: If ``True``, all the files are downloaded again.

        Raises:
            OSError: if a file cannot be downloaded.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest. It is not saved.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        for file in self.files:
            if force or not self._is_valid(file):
                download_url_to_file(
                    file.url,
                    str(self.path / file.filename),
                    hash_prefix=file.sha256,
                    progress=False,
                )

    def load(self) -> TabularData:
        r"""Load the dataset from the disk, without downloading it.

        Returns:
            The dataset.

        Raises:
            RuntimeError: if a file is missing or does not have the
                expected content.
        """
        if not self.is_downloaded():
            msg = (
                f"The files of the dataset {self.name!r} are missing or corrupted in "
                f"{self.path}: call download first"
            )
            raise RuntimeError(msg)
        return self._read({file.filename: self.path / file.filename for file in self.files})

    def fetch(self, *, download: bool = True) -> TabularData:
        r"""Load the dataset, after downloading it if it is not
        available.

        Args:
            download: If ``False``, nothing is downloaded.

        Returns:
            The dataset.

        Raises:
            OSError: if a file cannot be downloaded.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest, or if ``download`` is
                ``False`` and the dataset is not available.
        """
        if download:
            self.download()
        return self.load()

    def _is_valid(self, file: RemoteFile) -> bool:
        r"""Indicate if a file is on the disk and has the expected
        content.

        Args:
            file: The file to check.

        Returns:
            ``True`` if the file exists and has the expected SHA-256
                digest.
        """
        path = self.path / file.filename
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == file.sha256

    @abstractmethod
    def _read(self, paths: Mapping[str, Path]) -> TabularData:
        r"""Read the downloaded files.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The dataset.
        """

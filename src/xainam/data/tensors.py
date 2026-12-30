r"""Contain the tensors of a tabular dataset and the conversion of a
``polars`` DataFrame to them."""

from __future__ import annotations

__all__ = ["TabularData", "to_tensors"]

import importlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from coola.formatting.structure import str_indent, str_mapping
from coola.utils.imports import check_polars
from coola.validation import validate_in, validate_not_empty

from xainam.utils.missing import validate_missing_mask

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import polars as pl

BOOLEAN_CATEGORIES = ("False", "True")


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
            category, which ``missing`` marks.
        contributions: The noiseless contribution of each feature to
            each output, of shape
            ``(num_examples, num_features, num_outputs)``, when the
            ground truth is known, as for the synthetic datasets.
            ``None`` otherwise.
        missing: The mask of the missing values, of the shape of
            ``features`` and type ``bool``, where ``True`` means
            missing. ``features`` is NaN exactly at these positions.
            ``None`` means that no value is missing.

    Raises:
        ValueError: if the shapes of the tensors and the number of names
            do not match, if ``categories`` has a column out of range,
            if ``missing`` does not have the shape of ``features`` or
            the type ``bool``, or if the NaN values of ``features`` are
            not exactly the ones marked by ``missing``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import TabularData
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
    contributions: torch.Tensor | None = None
    missing: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_in(self.features.ndim, (2,), name="features.ndim")
        validate_in(self.targets.ndim, (2,), name="targets.ndim")
        num_examples, num_features = self.features.shape
        validate_in(self.targets.shape[0], (num_examples,), name="number of targets")
        validate_in(len(self.feature_names), (num_features,), name="number of feature names")
        validate_in(len(self.target_names), (self.targets.shape[1],), name="number of target names")
        for index in self.categories:
            validate_in(index, range(num_features), name="column of categories")
        if self.contributions is not None:
            expected = (num_examples, num_features, self.targets.shape[1])
            validate_in(tuple(self.contributions.shape), (expected,), name="contributions.shape")
        validate_missing_mask(self.features, self.missing)

    @property
    def categorical_features(self) -> dict[int, int]:
        r"""The number of categories of each categorical feature,
        indexed by the column, in the order of the columns. It is the
        ``categorical_features`` argument of ``NATT``.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.data import TabularData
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
            >>> from xainam.data import TabularData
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


def to_tensors(
    frame: pl.DataFrame,
    *,
    targets: Sequence[str],
    features: Sequence[str] | None = None,
    categories: Mapping[str, Sequence[str]] | None = None,
) -> TabularData:
    r"""Convert the columns of a DataFrame to tensors of ``float32``.

    A numerical column keeps its values. A categorical column becomes
    the position of each value in its categories: the categories of a
    ``polars.Enum`` column, or ``False`` and ``True`` for a boolean
    column. A string or ``polars.Categorical`` column needs its
    categories, given by an enum type or by ``categories``, so that the
    codes do not depend on the values that are present. A null is NaN.

    Only a null is a missing value: a feature column with a float NaN is
    rejected, because a NaN is more likely the result of a bug than a
    value that was not recorded. Convert a frame that uses NaN for
    missing values, for example one converted from ``numpy`` or
    ``pandas``, with ``frame.fill_nan(None)`` first.

    Args:
        frame: The data.
        targets: The names of the target columns.
        features: The names of the feature columns. ``None`` means all
            the columns that are not targets, in the order of the frame.
        categories: The categories of some categorical columns,
            indexed by the name of the column. They replace the ones of
            an enum column.

    Returns:
        The tensors. ``categories`` has the labels of the categorical
            features. ``class_names`` has the labels of the targets if
            they are all categorical with the same categories, and is
            empty otherwise. ``missing`` marks the null values of the
            features, and is ``None`` if no feature has a null.

    Raises:
        MissingPackageError: if ``polars`` is not installed.
        ValueError: if ``targets`` or ``features`` is empty or has a
            name that is not a column, if a column is both a target and
            a feature, if ``categories`` has a name that is not a
            string, categorical or enum column among them, if a
            feature column has a NaN value, or if a column has another
            type than the ones above.
        polars.exceptions.InvalidOperationError: if a column has a value
            that is not in its categories of ``categories``.

    Example:
        ```pycon
        >>> from xainam.data import to_tensors
        >>> from coola.utils.imports import is_polars_available
        >>> if is_polars_available():
        ...     import polars as pl
        ...     frame = pl.DataFrame(
        ...         {"age": [20, 30], "sex": ["Male", "Female"], "label": [0, 1]},
        ...         schema_overrides={"sex": pl.Enum(["Female", "Male"])},
        ...     )
        ...     data = to_tensors(frame, targets=("label",))
        ...     print(data.features.tolist(), data.categories)
        ...
        [[20.0, 1.0], [30.0, 0.0]] {1: ('Female', 'Male')}

        ```
    """
    check_polars()
    columns = frame.columns
    targets = tuple(targets)
    validate_not_empty(targets, name="targets")
    for name in targets:
        validate_in(name, columns, name="target")
    if features is None:
        features = tuple(name for name in columns if name not in targets)
    features = tuple(features)
    validate_not_empty(features, name="features")
    remaining = tuple(name for name in columns if name not in targets)
    for name in features:
        validate_in(name, remaining, name="feature")
    categories = dict(categories or {})
    for name in categories:
        validate_in(name, features + targets, name="column of categories")

    for name in features:
        validate_in(_has_nan(frame[name]), (False,), name=f"column {name!r} has NaN values")

    feature_columns = [_encode_column(frame[name], categories.get(name)) for name in features]
    target_columns = [_encode_column(frame[name], categories.get(name)) for name in targets]
    target_labels = {labels for _, labels in target_columns}
    class_names = target_labels.pop() if len(target_labels) == 1 else None
    missing = torch.stack([_null_mask(frame[name]) for name in features], dim=1)
    return TabularData(
        features=torch.stack([values for values, _ in feature_columns], dim=1),
        targets=torch.stack([values for values, _ in target_columns], dim=1),
        feature_names=features,
        target_names=targets,
        class_names=class_names or (),
        categories={
            index: labels for index, (_, labels) in enumerate(feature_columns) if labels is not None
        },
        missing=missing if missing.any() else None,
    )


def _has_nan(series: pl.Series) -> bool:
    r"""Indicate if a column has a NaN value, which is not a null.

    Args:
        series: The column.

    Returns:
        ``True`` if the column is a float column with a NaN.
    """
    return series.dtype.is_float() and bool(series.is_nan().any())


def _null_mask(series: pl.Series) -> torch.Tensor:
    r"""Return the mask of the null values of a column.

    Args:
        series: The column.

    Returns:
        A tensor of shape ``(num_examples,)`` and type ``bool``, which is
            ``True`` where the value is null.
    """
    return torch.tensor(series.is_null().to_list(), dtype=torch.bool)


def _encode_column(
    series: pl.Series, categories: Sequence[str] | None = None
) -> tuple[torch.Tensor, tuple[str, ...] | None]:
    r"""Encode a column as a tensor.

    Args:
        series: The column.
        categories: The categories of a string, categorical or enum
            column. ``None`` means the ones of the type of the column.

    Returns:
        The values, of shape ``(num_examples,)`` and type ``float32``,
            and the labels of the categories, or ``None`` for a
            numerical column.

    Raises:
        ValueError: if ``categories`` is given for a column of another
            type, or if the type of the column is not supported.
        polars.exceptions.InvalidOperationError: if a value is not in
            ``categories``.
    """
    pl = importlib.import_module("polars")
    dtype = series.dtype
    textual = dtype in (pl.String, pl.Categorical, pl.Enum)
    if categories is not None:
        validate_in(textual, (True,), name=f"column {series.name!r} has categories, is textual")
        series = series.cast(pl.String).cast(pl.Enum(list(categories)))
        dtype = series.dtype
    labels = None
    if isinstance(dtype, pl.Enum):
        labels = tuple(dtype.categories.to_list())
        series = series.to_physical()
    elif dtype == pl.Boolean:
        labels = BOOLEAN_CATEGORIES
    else:
        supported = dtype.is_integer() or dtype.is_float() or dtype == pl.Null
        validate_in(
            supported,
            (True,),
            name=f"column {series.name!r} of type {dtype} is numerical (a string or "
            "categorical column needs an enum type or categories)",
        )
    values = series.cast(pl.Float32).fill_null(float("nan"))
    return torch.tensor(values.to_list(), dtype=torch.float32), labels

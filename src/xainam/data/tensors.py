r"""Contain the conversion of a ``polars`` DataFrame to the tensors of a
tabular dataset."""

from __future__ import annotations

__all__ = ["to_tensors"]

import importlib
from typing import TYPE_CHECKING

import torch
from coola.utils.imports import check_polars
from coola.validation import validate_in, validate_not_empty

from xainam.data.core import TabularData

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import polars as pl

BOOLEAN_CATEGORIES = ("False", "True")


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

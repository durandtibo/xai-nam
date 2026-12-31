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
    target: Sequence[str],
    features: Sequence[str] | None = None,
    categories: Mapping[str, Sequence[str]] | None = None,
    dtype: torch.dtype = torch.float32,
) -> TabularData:
    r"""Convert the columns of a DataFrame to tensors.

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

    A target cannot be missing: a target column with a null, a NaN or an
    infinite value is rejected.

    The tensors are ``float32`` by default, which rounds large values,
    such as integers above ``2**24`` or times in seconds. Use
    ``dtype=torch.float64`` to keep them: it keeps the doubles and the
    integers up to ``2**53``.

    Args:
        frame: The data.
        target: The names of the target columns.
        features: The names of the feature columns. ``None`` means all
            the columns that are not targets, in the order of the frame.
        categories: The categories of some categorical columns,
            indexed by the name of the column. They replace the ones of
            an enum column.
        dtype: The floating point dtype of the features and the target.

    Returns:
        The tensors. ``categories`` has the labels of the categorical
            features. ``class_names`` has the labels of the targets if
            they are all categorical with the same categories, and is
            empty otherwise. ``missing`` marks the null values of the
            features, and is ``None`` if no feature has a null.

    Raises:
        MissingPackageError: if ``polars`` is not installed.
        ValueError: if ``target`` or ``features`` is empty or has a
            name that is not a column, if a column is both a target and
            a feature, if ``categories`` has a name that is not a
            string, categorical or enum column among them, if a
            feature column has a NaN value, if a target column has a
            null, NaN or infinite value, if ``dtype`` is not a floating
            point dtype, or if a column has another type than the ones
            above.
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
        ...     data = to_tensors(frame, target=("label",))
        ...     print(data.features.tolist(), data.categories)
        ...
        [[20.0, 1.0], [30.0, 0.0]] {1: ('Female', 'Male')}

        ```
    """
    check_polars()
    validate_in(dtype.is_floating_point, (True,), name=f"dtype {dtype} is floating point")
    columns = frame.columns
    target = tuple(target)
    validate_not_empty(target, name="target")
    for name in target:
        validate_in(name, columns, name="target")
    if features is None:
        features = tuple(name for name in columns if name not in target)
    features = tuple(features)
    validate_not_empty(features, name="features")
    remaining = tuple(name for name in columns if name not in target)
    for name in features:
        validate_in(name, remaining, name="feature")
    categories = dict(categories or {})
    for name in categories:
        validate_in(name, features + target, name="column of categories")

    for name in features:
        validate_in(_has_nan(frame[name]), (False,), name=f"column {name!r} has NaN values")

    feature_columns = [
        _encode_column(frame[name], categories.get(name), dtype=dtype) for name in features
    ]
    target_columns = [
        _encode_column(frame[name], categories.get(name), dtype=dtype) for name in target
    ]
    for name, (values, _) in zip(target, target_columns, strict=True):
        validate_in(
            not values.isfinite().all(),
            (False,),
            name=f"target column {name!r} has a null, NaN or infinite value",
        )
    target_labels = {labels for _, labels in target_columns}
    class_names = target_labels.pop() if len(target_labels) == 1 else None
    missing = torch.stack([_null_mask(frame[name]) for name in features], dim=1)
    return TabularData(
        features=torch.stack([values for values, _ in feature_columns], dim=1),
        target=torch.stack([values for values, _ in target_columns], dim=1),
        feature_names=features,
        target_names=target,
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
    series: pl.Series,
    categories: Sequence[str] | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, tuple[str, ...] | None]:
    r"""Encode a column as a tensor.

    Args:
        series: The column.
        categories: The categories of a string, categorical or enum
            column. ``None`` means the ones of the type of the column.
        dtype: The floating point dtype of the values.

    Returns:
        The values, of shape ``(num_examples,)`` and type ``dtype``,
            and the labels of the categories, or ``None`` for a
            numerical column.

    Raises:
        ValueError: if ``categories`` is given for a column of another
            type, or if the type of the column is not supported.
        polars.exceptions.InvalidOperationError: if a value is not in
            ``categories``.
    """
    pl = importlib.import_module("polars")
    column_type = series.dtype
    textual = column_type in (pl.String, pl.Categorical, pl.Enum)
    if categories is not None:
        validate_in(textual, (True,), name=f"column {series.name!r} has categories, is textual")
        series = series.cast(pl.String).cast(pl.Enum(list(categories)))
        column_type = series.dtype
    labels = None
    if isinstance(column_type, pl.Enum):
        labels = tuple(column_type.categories.to_list())
        series = series.to_physical()
    elif column_type == pl.Boolean:
        labels = BOOLEAN_CATEGORIES
    else:
        supported = column_type.is_integer() or column_type.is_float() or column_type == pl.Null
        validate_in(
            supported,
            (True,),
            name=f"column {series.name!r} of type {column_type} is numerical (a string or "
            "categorical column needs an enum type or categories)",
        )
    values = series.cast(pl.Float64).fill_null(float("nan"))
    return torch.tensor(values.to_list(), dtype=dtype), labels

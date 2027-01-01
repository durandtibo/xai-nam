r"""Contain the tensors of a tabular dataset with its schema."""

from __future__ import annotations

__all__ = ["TableData"]

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from coola.utils.imports import check_polars
from coola.validation import validate_in, validate_isinstance, validate_not_empty

from xainam.data.schema import Categorical, Schema

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl


@dataclass(frozen=True, eq=False)
class TableData:
    r"""A tabular dataset in memory, with the description of its
    features.

    A missing value is NaN, and only a nullable feature can have one. A
    categorical feature holds the position of its category in the
    categories of the schema.

    Args:
        schema: The schema of the features.
        features: The features, of shape
            ``(num_examples, len(schema))``, floating point.
        target: The targets, of shape ``(num_examples, num_targets)``,
            or ``None``.
        weight: The weight of each example, of shape
            ``(num_examples,)``, or ``None``.

    Raises:
        TypeError: if ``schema`` is not a ``Schema``.
        ValueError: if the shapes do not match, if the features are not
            floating point, if a value is infinite, if a feature that is
            not nullable has a NaN, if a categorical value is not the
            code of a category, if a target or a weight is not finite, or
            if a weight is negative.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import Numeric, Schema, TableData
        >>> data = TableData(Schema([Numeric("age")]), torch.tensor([[20.0], [30.0]]))
        >>> len(data)
        2

        ```
    """

    schema: Schema
    features: torch.Tensor
    target: torch.Tensor | None = None
    weight: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_isinstance(self.schema, Schema, name="schema")
        _validate_features(self.schema, self.features)
        num_examples = self.features.shape[0]
        if self.target is not None:
            validate_in(self.target.ndim, (2,), name="target.ndim")
            validate_in(self.target.shape[0], (num_examples,), name="number of targets")
            validate_in(bool(torch.isfinite(self.target).all()), (True,), name="target is finite")
        if self.weight is not None:
            validate_in(tuple(self.weight.shape), ((num_examples,),), name="weight.shape")
            valid = torch.isfinite(self.weight) & (self.weight >= 0)
            validate_in(bool(valid.all()), (True,), name="weight is finite and not negative")

    def __len__(self) -> int:
        return self.features.shape[0]

    @classmethod
    def from_frame(
        cls,
        frame: pl.DataFrame,
        schema: Schema,
        *,
        target: str | Sequence[str] | None = None,
        weight: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> TableData:
        r"""Read the columns of a DataFrame, in the order of the schema.

        A null is a missing value. A category that is not in the schema
        is read as missing. Both raise for a feature that is not
        nullable, as a NaN does. The columns that are not used are
        ignored.

        A target column is numerical, boolean or an enum: a boolean or
        an enum value is the index of its class.

        Args:
            frame: The data.
            schema: The schema, usually that of a model or inferred on the
                training data with ``Schema.infer``.
            target: The names of the target columns, or one name.
            weight: The name of the column of the weights.
            dtype: The floating point dtype of the tensors. ``float32``
                rounds large values, such as times in seconds: use
                ``float64`` to keep them.

        Returns:
            The data.

        Raises:
            MissingPackageError: if ``polars`` is not installed.
            ValueError: if a column is missing, if a target or weight
                column is a feature or has a null, if a column has a type
                that does not match the schema, if ``dtype`` is not
                floating point, or if the values are not valid, see
                ``TableData``.

        Example:
            ```pycon
            >>> from xainam.data import Schema, TableData
            >>> from coola.utils.imports import is_polars_available
            >>> if is_polars_available():
            ...     import polars as pl
            ...     frame = pl.DataFrame({"city": ["b", "a"], "y": [0, 1]})
            ...     schema = Schema.infer(frame, features=["city"])
            ...     data = TableData.from_frame(frame, schema, target="y")
            ...     print(data.features.tolist(), data.target.tolist())
            ...
            [[1.0], [0.0]] [[0.0], [1.0]]

            ```
        """
        check_polars()
        validate_isinstance(schema, Schema, name="schema")
        validate_in(dtype.is_floating_point, (True,), name=f"dtype {dtype} is floating point")
        for name in schema.names:
            validate_in(name, frame.columns, name="feature")
        targets = [target] if isinstance(target, str) else list(target or ())
        if target is not None:
            validate_not_empty(targets, name="target")
        others = targets + ([] if weight is None else [weight])
        remaining = tuple(name for name in frame.columns if name not in schema.names)
        for name in others:
            validate_in(name, remaining, name="target or weight column")
        features = torch.stack(
            [_read_feature(frame[feature.name], feature, dtype) for feature in schema], dim=1
        )
        return cls(
            schema=schema,
            features=features,
            target=(
                torch.stack([_read_value(frame[name], dtype) for name in targets], dim=1)
                if targets
                else None
            ),
            weight=None if weight is None else _read_value(frame[weight], dtype),
        )

    def split(
        self, sizes: Sequence[int], *, generator: torch.Generator | None = None
    ) -> list[TableData]:
        r"""Split the data into parts.

        Args:
            sizes: The number of examples of each part. They must sum to
                ``len(self)``.
            generator: If given, the examples are shuffled with it first.
                Otherwise the parts are consecutive.

        Returns:
            The parts, in the order of ``sizes``.

        Raises:
            RuntimeError: if a size is negative or the sizes do not sum to
                the number of examples.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.data import Numeric, Schema, TableData
            >>> data = TableData(Schema([Numeric("age")]), torch.zeros(10, 1))
            >>> [len(part) for part in data.split([8, 2])]
            [8, 2]

            ```
        """
        sizes = list(sizes)
        data = self
        if generator is not None:
            order = torch.randperm(len(self), generator=generator, device=generator.device)
            data = self._take(order.to(self.features.device))
        columns = [data.features.split(sizes)]
        columns.extend(
            [None] * len(sizes) if values is None else values.split(sizes)
            for values in (data.target, data.weight)
        )
        return [
            replace(self, features=x, target=y, weight=w) for x, y, w in zip(*columns, strict=True)
        ]

    def _take(self, index: torch.Tensor) -> TableData:
        r"""Select rows.

        Args:
            index: The indices of the rows, on the device of the features.

        Returns:
            The data of these rows.
        """
        return replace(
            self,
            features=self.features[index],
            target=None if self.target is None else self.target[index.to(self.target.device)],
            weight=None if self.weight is None else self.weight[index.to(self.weight.device)],
        )


def _validate_features(schema: Schema, features: torch.Tensor) -> None:
    r"""Check the values of the features against their schema.

    Args:
        schema: The schema.
        features: The features.

    Raises:
        ValueError: if the shape does not match the schema, if the
            features are not floating point, if a value is infinite, if a
            feature that is not nullable has a NaN, or if a categorical
            value is not the code of a category.
    """
    validate_in(features.ndim, (2,), name="features.ndim")
    validate_in(features.shape[1], (len(schema),), name="number of features")
    validate_in(features.is_floating_point(), (True,), name="features are floating point")
    validate_in(bool(torch.isinf(features).any()), (False,), name="features have infinite values")
    missing = torch.isnan(features)
    for column, (feature, has_missing) in enumerate(
        zip(schema, missing.any(dim=0).tolist(), strict=True)
    ):
        if has_missing:
            validate_in(
                feature.nullable, (True,), name=f"feature {feature.name!r} with NaN is nullable"
            )
        if isinstance(feature, Categorical):
            values = features[~missing[:, column], column]
            valid = (values == values.floor()) & (values >= 0) & (values < len(feature.categories))
            validate_in(
                bool(valid.all()), (True,), name=f"values of {feature.name!r} are category codes"
            )


def _read_value(series: pl.Series, dtype: torch.dtype) -> torch.Tensor:
    r"""Read a target or weight column.

    Args:
        series: The column.
        dtype: The floating point dtype of the values.

    Returns:
        The values, of shape ``(num_examples,)``. A boolean or enum value
            is the index of its class.

    Raises:
        ValueError: if the column has a null or another type.
    """
    import polars as pl  # noqa: PLC0415

    validate_in(series.null_count(), (0,), name=f"number of nulls of column {series.name!r}")
    column_type = series.dtype
    if isinstance(column_type, pl.Enum):
        series = series.to_physical()
    else:
        supported = column_type.is_integer() or column_type.is_float() or column_type == pl.Boolean
        validate_in(
            supported,
            (True,),
            name=f"column {series.name!r} of type {column_type} is numerical, boolean or enum",
        )
    return torch.tensor(series.cast(pl.Float64).to_list(), dtype=dtype)


def _read_feature(series: pl.Series, feature: object, dtype: torch.dtype) -> torch.Tensor:
    r"""Read a feature column.

    Args:
        series: The column.
        feature: The description of the feature, ``Numeric`` or
            ``Categorical``.
        dtype: The floating point dtype of the values.

    Returns:
        The values, of shape ``(num_examples,)``, NaN where the value is
            null or a category that is not in the schema.

    Raises:
        ValueError: if the type of the column does not match the feature.
    """
    import polars as pl  # noqa: PLC0415

    column_type = series.dtype
    if isinstance(feature, Categorical):
        if column_type == pl.Boolean:
            series = series.cast(pl.Int8).replace_strict(
                {0: "False", 1: "True"}, return_dtype=pl.String
            )
        else:
            supported = column_type.is_integer() or column_type in (
                pl.String,
                pl.Categorical,
                pl.Enum,
                pl.Null,
            )
            validate_in(
                supported,
                (True,),
                name=f"column {series.name!r} of type {column_type} has categories",
            )
        codes = {category: code for code, category in enumerate(feature.categories)}
        series = series.cast(pl.String).replace_strict(codes, default=None, return_dtype=pl.Int64)
    else:
        supported = column_type.is_integer() or column_type.is_float() or column_type == pl.Null
        validate_in(
            supported,
            (True,),
            name=f"column {series.name!r} of type {column_type} is numerical",
        )
    values = series.cast(pl.Float64).fill_null(float("nan"))
    return torch.tensor(values.to_list(), dtype=dtype)

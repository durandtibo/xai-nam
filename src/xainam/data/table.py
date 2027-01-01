r"""Contain the tensors of a tabular dataset with its schema."""

from __future__ import annotations

__all__ = ["TableData", "validate_table_data"]

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from coola.utils.imports import check_polars, is_numpy_available
from coola.validation import validate_in, validate_isinstance, validate_not_empty

from xainam.data.schema import Categorical, Schema
from xainam.utils.validation import validate_condition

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
            ``(num_examples,)``, or ``None``. The tools that compare the
            model with the targets multiply the loss of a row by its
            weight.
        contributions: The noiseless contribution of each term to each
            output, of shape ``(num_examples, num_terms, num_outputs)``,
            when the ground truth is known, as for the synthetic
            datasets. ``None`` otherwise.

    Raises:
        TypeError: if ``schema`` is not a ``Schema``, or if the features
            are not floating point.
        ValueError: if the shapes do not match, if a value is infinite, if a feature that is
            not nullable has a NaN, if a categorical value is not the
            code of a category, if a target or a weight is not finite, if
            a weight is negative, or if ``contributions`` does not have
            one row per example and one value per target.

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
    contributions: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_isinstance(self.schema, Schema, name="schema")
        _validate_features(self.schema, self.features)
        num_examples = self.features.shape[0]
        if self.target is not None:
            validate_in(self.target.ndim, (2,), name="target.ndim")
            validate_in(self.target.shape[0], (num_examples,), name="number of targets")
            validate_condition(bool(torch.isfinite(self.target).all()), "Expected finite targets")
        if self.weight is not None:
            validate_in(tuple(self.weight.shape), ((num_examples,),), name="weight.shape")
            valid = torch.isfinite(self.weight) & (self.weight >= 0)
            validate_condition(bool(valid.all()), "Expected finite weights that are not negative")
        if self.contributions is not None:
            validate_in(self.contributions.ndim, (3,), name="contributions.ndim")
            validate_in(self.contributions.shape[0], (num_examples,), name="contributions rows")
            if self.target is not None:
                validate_in(
                    self.contributions.shape[2],
                    (self.target.shape[1],),
                    name="number of outputs of the contributions",
                )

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
        validate_condition(
            dtype.is_floating_point, f"Expected a floating point dtype but received {dtype}"
        )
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
            for values in (data.target, data.weight, data.contributions)
        )
        return [
            replace(self, features=x, target=y, weight=w, contributions=c)
            for x, y, w, c in zip(*columns, strict=True)
        ]

    def require_target(self, *, name: str = "data") -> torch.Tensor:
        r"""Return the targets, for a tool that needs them.

        Args:
            name: The name of the argument, for the message.

        Returns:
            The targets.

        Raises:
            ValueError: if the data have no target.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.data import Schema, TableData
            >>> data = TableData(Schema.numeric(1), torch.zeros(2, 1), torch.ones(2, 1))
            >>> data.require_target().shape
            torch.Size([2, 1])

            ```
        """
        if self.target is None:
            msg = f"Expected {name} with targets"
            raise ValueError(msg)
        return self.target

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
            contributions=(
                None
                if self.contributions is None
                else self.contributions[index.to(self.contributions.device)]
            ),
        )


def validate_table_data(
    data: TableData,
    schema: Schema,
    *,
    name: str = "data",
) -> None:
    r"""Check the data that a tool receives, at its entry.

    The schema of the data must be that of the model that reads them:
    the names, kinds, categories, nullability and order of the features,
    so a column is never read as another one and a category has one
    code. Read other data with ``TableData.from_frame(frame,
    model.schema)``.

    Args:
        data: The data.
        schema: The expected schema, usually ``model.schema``.
        name: The name of the argument, for the messages.

    Raises:
        TypeError: if ``data`` is not a ``TableData``.
        ValueError: if the data have another schema.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import Schema, TableData, validate_table_data
        >>> data = TableData(Schema.numeric(2), torch.zeros(3, 2))
        >>> validate_table_data(data, Schema.numeric(2))

        ```
    """
    validate_isinstance(data, TableData, name=name)
    validate_condition(
        data.schema == schema,
        f"Expected {name} with the schema {schema} but received {data.schema}. Read the data "
        "with the schema of the model",
    )


def _validate_features(schema: Schema, features: torch.Tensor) -> None:
    r"""Check the values of the features against their schema.

    Args:
        schema: The schema.
        features: The features.

    Raises:
        TypeError: if the features are not floating point.
        ValueError: if the shape does not match the schema, if a value is infinite, if a
            feature that is not nullable has a NaN, or if a categorical
            value is not the code of a category.
    """
    validate_in(features.ndim, (2,), name="features.ndim")
    validate_in(features.shape[1], (len(schema),), name="number of features")
    if not features.is_floating_point():
        msg = f"Expected floating point features but received {features.dtype}"
        raise TypeError(msg)
    validate_condition(
        not bool(torch.isinf(features).any()), "Expected features without infinite values"
    )
    missing = torch.isnan(features)
    for column, (feature, has_missing) in enumerate(
        zip(schema, missing.any(dim=0).tolist(), strict=True)
    ):
        if has_missing:
            validate_condition(
                feature.nullable,
                f"The feature {feature.name!r} has NaN but is not nullable",
            )
        if isinstance(feature, Categorical):
            values = features[~missing[:, column], column]
            valid = (values == values.floor()) & (values >= 0) & (values < len(feature.categories))
            validate_condition(
                bool(valid.all()),
                f"The values of {feature.name!r} must be category codes in "
                f"[0, {len(feature.categories)})",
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
        validate_condition(
            supported,
            f"The column {series.name!r} of type {column_type} is not numerical, boolean or enum",
        )
    return _to_tensor(series.cast(pl.Float64), dtype)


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
            validate_condition(
                supported,
                f"The column {series.name!r} of type {column_type} does not have categories",
            )
        codes = {category: code for code, category in enumerate(feature.categories)}
        series = series.cast(pl.String).replace_strict(codes, default=None, return_dtype=pl.Int64)
    else:
        supported = column_type.is_integer() or column_type.is_float() or column_type == pl.Null
        validate_condition(
            supported, f"The column {series.name!r} of type {column_type} is not numerical"
        )
    return _to_tensor(series.cast(pl.Float64).fill_null(float("nan")), dtype)


def _to_tensor(series: pl.Series, dtype: torch.dtype) -> torch.Tensor:
    r"""Convert a column without null to a tensor.

    ``polars`` converts a column through a NumPy array, which is much
    faster than a Python list. The list is used without NumPy.

    Args:
        series: The column, of type ``Float64`` and without null.
        dtype: The dtype of the tensor.

    Returns:
        The values, a copy of the column.
    """
    if is_numpy_available():
        return series.to_torch().to(dtype, copy=True)
    return torch.tensor(series.to_list(), dtype=dtype)

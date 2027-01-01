r"""Contain the description of the features of a tabular dataset."""

from __future__ import annotations

__all__ = ["Categorical", "Numeric", "Schema"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coola.utils.imports import check_polars
from coola.validation import validate_in, validate_isinstance, validate_not_empty

from xainam.utils.validation import validate_condition, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    import polars as pl


@dataclass(frozen=True)
class Numeric:
    r"""Describe a numerical feature.

    Args:
        name: The name of the feature.
        nullable: ``True`` if the feature can be missing, which is NaN.

    Raises:
        TypeError: if ``name`` is not a string or ``nullable`` is not a
            ``bool``.

    Example:
        ```pycon
        >>> from xainam.data import Numeric
        >>> Numeric("age")
        Numeric(name='age', nullable=False)

        ```
    """

    name: str
    nullable: bool = False

    def __post_init__(self) -> None:
        validate_isinstance(self.name, str, name="name")
        validate_isinstance(self.nullable, bool, name="nullable")


@dataclass(frozen=True)
class Categorical:
    r"""Describe a categorical feature.

    The value of the feature is the position of its category in
    ``categories``, and NaN if it is missing.

    Args:
        name: The name of the feature.
        categories: The labels of the categories, each one once.
        nullable: ``True`` if the feature can be missing, which is NaN.

    Raises:
        TypeError: if ``name`` or a category is not a string, or if
            ``nullable`` is not a ``bool``.
        ValueError: if ``categories`` is empty or has a duplicate.

    Example:
        ```pycon
        >>> from xainam.data import Categorical
        >>> Categorical("city", ["a", "b"])
        Categorical(name='city', categories=('a', 'b'), nullable=False)

        ```
    """

    name: str
    categories: Sequence[str]
    nullable: bool = False

    def __post_init__(self) -> None:
        validate_isinstance(self.name, str, name="name")
        validate_isinstance(self.nullable, bool, name="nullable")
        # A frozen dataclass can only be changed through ``object``.
        object.__setattr__(self, "categories", tuple(self.categories))
        validate_not_empty(self.categories, name="categories")
        for category in self.categories:
            validate_isinstance(category, str, name="category")
        validate_condition(
            len(set(self.categories)) == len(self.categories),
            f"The categories of {self.name!r} must be unique",
        )


@dataclass(frozen=True)
class Schema:
    r"""Describe the features of a tabular dataset: their names, kinds,
    categories and whether they can be missing.

    The position of a feature in the schema is its column in the tensor
    of the features.

    Args:
        features: The features, ``Numeric`` or ``Categorical``.

    Raises:
        TypeError: if a feature is not a ``Numeric`` or a
            ``Categorical``.
        ValueError: if there is no feature or two have the same name.

    Example:
        ```pycon
        >>> from xainam.data import Categorical, Numeric, Schema
        >>> schema = Schema([Numeric("age"), Categorical("city", ("a", "b"))])
        >>> schema.names
        ('age', 'city')
        >>> len(schema), schema.index("city")
        (2, 1)
        >>> schema["city"].categories
        ('a', 'b')

        ```
    """

    features: Sequence[Numeric | Categorical]

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", tuple(self.features))
        validate_not_empty(self.features, name="features")
        for feature in self.features:
            validate_isinstance(feature, (Numeric, Categorical), name="feature")
        validate_condition(
            len(set(self.names)) == len(self.names),
            f"The names of the features must be unique but received {self.names}",
        )

    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self) -> Iterator[Numeric | Categorical]:
        return iter(self.features)

    def __getitem__(self, key: int | str) -> Numeric | Categorical:
        return self.features[self.index(key) if isinstance(key, str) else key]

    @property
    def names(self) -> tuple[str, ...]:
        r"""The names of the features, in order."""
        return tuple(feature.name for feature in self.features)

    @property
    def numerical(self) -> tuple[int, ...]:
        r"""The columns of the numerical features, in order."""
        return tuple(i for i, feature in enumerate(self.features) if isinstance(feature, Numeric))

    @property
    def categorical(self) -> tuple[int, ...]:
        r"""The columns of the categorical features, in order."""
        return tuple(
            i for i, feature in enumerate(self.features) if isinstance(feature, Categorical)
        )

    @property
    def nullable(self) -> tuple[int, ...]:
        r"""The columns of the features that can be missing, in order."""
        return tuple(i for i, feature in enumerate(self.features) if feature.nullable)

    def index(self, name: str) -> int:
        r"""Return the column of a feature.

        Args:
            name: The name of the feature.

        Returns:
            The column.

        Raises:
            ValueError: if no feature has this name.

        Example:
            ```pycon
            >>> from xainam.data import Numeric, Schema
            >>> Schema([Numeric("age"), Numeric("income")]).index("income")
            1

            ```
        """
        validate_in(name, self.names, name="feature")
        return self.names.index(name)

    @classmethod
    def numeric(cls, num_features: int, *, nullable: bool = False) -> Schema:
        r"""Build the schema of numerical features named ``x0``, ``x1``,
        and so on, for data that have no names.

        Args:
            num_features: The number of features.
            nullable: ``True`` if the features can be missing.

        Returns:
            The schema.

        Raises:
            TypeError: if ``num_features`` is not an integer.
            ValueError: if ``num_features`` is lower than 1.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> Schema.numeric(2).names
            ('x0', 'x1')

            ```
        """
        validate_positive_int(num_features, name="num_features")
        return cls(tuple(Numeric(f"x{i}", nullable=nullable) for i in range(num_features)))

    @classmethod
    def infer(
        cls,
        frame: pl.DataFrame,
        *,
        features: Sequence[str] | None = None,
        categories: Mapping[str, Iterable[str]] | None = None,
    ) -> Schema:
        r"""Build the schema of some columns of a DataFrame.

        A numerical column is a ``Numeric`` feature. A string,
        ``polars.Categorical``, ``polars.Enum`` or boolean column is a
        ``Categorical`` feature. Its categories are those of an enum,
        ``False`` and ``True`` for a boolean column, and otherwise its
        distinct values, sorted. A feature is nullable if its column has
        a null.

        Build the schema on the training data, then use it, or that of
        the model, to read the other data, so that the codes are the same.

        Args:
            frame: The data.
            features: The names of the feature columns. ``None`` means all
                of them.
            categories: The categories of some columns, which replace the
                inferred ones and make the column categorical.

        Returns:
            The schema.

        Raises:
            MissingPackageError: if ``polars`` is not installed.
            ValueError: if a name is not a column, if a column of
                ``categories`` is not a feature, if a float column has a
                NaN, or if a column has another type than the ones above.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from coola.utils.imports import is_polars_available
            >>> if is_polars_available():
            ...     import polars as pl
            ...     frame = pl.DataFrame({"age": [20, None], "city": ["b", "a"]})
            ...     Schema.infer(frame).features
            ...
            (Numeric(name='age', nullable=True), Categorical(name='city', categories=('a', 'b'), nullable=False))

            ```
        """
        check_polars()
        names = tuple(frame.columns if features is None else features)
        for name in names:
            validate_in(name, frame.columns, name="feature")
        categories = dict(categories or {})
        for name in categories:
            validate_in(name, names, name="column of categories")
        return cls(tuple(_infer_feature(frame[name], categories.get(name)) for name in names))


def _infer_feature(
    series: pl.Series, categories: Iterable[str] | None = None
) -> Numeric | Categorical:
    r"""Describe a column of a DataFrame.

    Args:
        series: The column.
        categories: The categories of the feature, or ``None`` to infer
            them.

    Returns:
        The feature.

    Raises:
        ValueError: if the column is a float column with a NaN, or has a
            type that is not supported.
    """
    import polars as pl  # noqa: PLC0415

    column_type = series.dtype
    nullable = series.null_count() > 0
    if column_type.is_float():
        validate_condition(
            not series.is_nan().any(),
            f"The column {series.name!r} has NaN values (use fill_nan(None) for missing values)",
        )
    if categories is not None:
        return Categorical(series.name, tuple(categories), nullable=nullable)
    if isinstance(column_type, pl.Enum):
        labels = tuple(column_type.categories.to_list())
    elif column_type == pl.Boolean:
        labels = ("False", "True")
    elif column_type in (pl.String, pl.Categorical):
        labels = tuple(sorted(series.drop_nulls().cast(pl.String).unique().to_list()))
    else:
        supported = column_type.is_integer() or column_type.is_float() or column_type == pl.Null
        validate_condition(
            supported, f"The column {series.name!r} of type {column_type} is not supported"
        )
        return Numeric(series.name, nullable=nullable)
    return Categorical(series.name, labels, nullable=nullable)

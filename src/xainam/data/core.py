r"""Contain the tensors of a tabular dataset and its split into parts.

The other modules of ``xainam.data`` import from this one, which imports
none of them.
"""

from __future__ import annotations

__all__ = ["TabularData", "split_data"]

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from coola.formatting.structure import str_indent, str_mapping
from coola.validation import validate_in

from xainam.utils.missing import validate_features

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch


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
        validate_features(self.features, self.missing)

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


def split_data(data: TabularData, sizes: Sequence[int]) -> list[TabularData]:
    r"""Split a dataset into consecutive parts.

    The samples are not shuffled.

    Args:
        data: The dataset to split.
        sizes: The number of samples of each part. They must sum to the
            number of samples of ``data``.

    Returns:
        The parts, in the order of ``sizes``. Their tensors are views of
            the tensors of ``data``.

    Raises:
        RuntimeError: If a size is negative or the sizes do not sum to
            the number of samples.

    Example:
        ```pycon
        >>> from xainam.data import split_data
        >>> from xainam.data.synthetic import make_additive_data
        >>> train, val, test = split_data(make_additive_data(10), [8, 1, 1])
        >>> train.features.shape
        torch.Size([8, 5])

        ```
    """
    sizes = list(sizes)
    features = data.features.split(sizes)
    targets = data.targets.split(sizes)
    contributions = (
        [None] * len(sizes) if data.contributions is None else data.contributions.split(sizes)
    )
    missing = [None] * len(sizes) if data.missing is None else data.missing.split(sizes)
    return [
        replace(data, features=x, targets=y, contributions=c, missing=m)
        for x, y, c, m in zip(features, targets, contributions, missing, strict=True)
    ]

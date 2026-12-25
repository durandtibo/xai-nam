r"""Contain functions to handle pairs of features."""

from __future__ import annotations

__all__ = ["resolve_pairs"]

from itertools import combinations
from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_in, validate_int, validate_lt

if TYPE_CHECKING:
    from collections.abc import Sequence


def resolve_pairs(
    num_features: int, pairs: str | Sequence[Sequence[int]] | None = "all"
) -> tuple[tuple[int, int], ...]:
    r"""Return the pairs of features of a model with pairwise
    interactions.

    Args:
        num_features: The number of features.
        pairs: The pairs of feature indices. ``'all'`` (or ``None``)
            means all the pairs ``(i, j)`` with ``i < j``, and an empty
            sequence means no pair.

    Returns:
        The pairs as tuples, in the given order.

    Raises:
        TypeError: if a feature index is not an integer.
        ValueError: if ``pairs`` is another string, if a pair does not have two different features, if
            an index is out of range, or if a pair appears twice.

    Example:
        ```pycon
        >>> from xainam.utils.pairs import resolve_pairs
        >>> resolve_pairs(3)
        ((0, 1), (0, 2), (1, 2))
        >>> resolve_pairs(3, [[2, 0]])
        ((2, 0),)

        ```
    """
    if isinstance(pairs, str):
        validate_in(pairs, ("all",), name="pairs")
    if pairs is None or isinstance(pairs, str):
        return tuple(combinations(range(num_features), 2))
    result = []
    seen = set()
    for pair in pairs:
        features = tuple(pair)
        for index in features:
            validate_int(index, name="feature index")
            validate_ge(index, 0, name="feature index")
            validate_lt(index, num_features, name="feature index")
        if len(features) != 2 or features[0] == features[1]:
            msg = f"A pair needs two different features but received {features}"
            raise ValueError(msg)
        if frozenset(features) in seen:
            msg = f"The pair {features} appears more than once"
            raise ValueError(msg)
        seen.add(frozenset(features))
        result.append((features[0], features[1]))
    return tuple(result)

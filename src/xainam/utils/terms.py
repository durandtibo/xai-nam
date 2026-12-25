r"""Contain functions to build the terms of an additive model."""

from __future__ import annotations

__all__ = ["main_effect_terms"]

from xainam.utils.validation import validate_positive_int


def main_effect_terms(num_features: int) -> tuple[tuple[int, ...], ...]:
    r"""Return the terms of the main effects, one per feature.

    Args:
        num_features: The number of features.

    Returns:
        The terms, in the order of the features.

    Raises:
        TypeError: if ``num_features`` is not an integer.
        ValueError: if ``num_features`` is lower than 1.

    Example:
        ```pycon
        >>> from xainam.utils.terms import main_effect_terms
        >>> main_effect_terms(3)
        ((0,), (1,), (2,))

        ```
    """
    validate_positive_int(num_features, name="num_features")
    return tuple((i,) for i in range(num_features))

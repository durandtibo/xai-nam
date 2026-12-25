r"""Contain the selection of pairwise interactions under heredity
constraints."""

from __future__ import annotations

__all__ = ["satisfies_heredity", "select_pairs"]

from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_in, validate_int

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import torch

_HEREDITY = ("none", "weak", "strong")


def satisfies_heredity(
    pair: Sequence[int], main_effects: Collection[int], *, heredity: str
) -> bool:
    r"""Indicate if a pair can be selected under a heredity constraint.

    Args:
        pair: The two feature indices of the pair.
        main_effects: The features whose main effect is in the model.
        heredity: ``'strong'`` requires the main effects of both
            features, ``'weak'`` of at least one, and ``'none'`` of
            none.

    Returns:
        ``True`` if the pair satisfies the constraint.

    Raises:
        ValueError: if ``heredity`` is not ``'none'``, ``'weak'`` or
            ``'strong'``.

    Example:
        ```pycon
        >>> from xainam.interactions import satisfies_heredity
        >>> satisfies_heredity((0, 1), {0}, heredity="weak")
        True
        >>> satisfies_heredity((0, 1), {0}, heredity="strong")
        False

        ```
    """
    validate_in(heredity, _HEREDITY, name="heredity")
    if heredity == "none":
        return True
    parents = [index in main_effects for index in pair]
    return all(parents) if heredity == "strong" else any(parents)


def select_pairs(
    pairs: Sequence[Sequence[int]],
    strengths: torch.Tensor,
    *,
    num_pairs: int,
    main_effects: Collection[int] = (),
    heredity: str = "none",
) -> tuple[tuple[int, ...], ...]:
    r"""Select the strongest pairs that satisfy a heredity constraint.

    Args:
        pairs: The candidate pairs of feature indices.
        strengths: The strength of each candidate, of shape
            ``(len(pairs),)``, for example from
            ``interaction_strength``.
        num_pairs: The maximum number of pairs to select.
        main_effects: The features whose main effect is in the model.
            Only used by the heredity constraint.
        heredity: ``'none'``, ``'weak'`` (at least one main effect of
            the pair is in the model) or ``'strong'`` (both are).

    Returns:
        The selected pairs, from the strongest to the weakest. Pairs
            with the same strength keep the order of ``pairs``.

    Raises:
        TypeError: if ``num_pairs`` is not an integer.
        ValueError: if ``num_pairs`` is negative, if ``heredity`` is
            unknown, or if ``strengths`` does not have one value per
            pair.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.interactions import select_pairs
        >>> pairs = [(0, 1), (0, 2), (1, 2)]
        >>> strengths = torch.tensor([1.0, 3.0, 2.0])
        >>> select_pairs(pairs, strengths, num_pairs=2)
        ((0, 2), (1, 2))
        >>> select_pairs(pairs, strengths, num_pairs=2, main_effects={0}, heredity="weak")
        ((0, 2), (0, 1))

        ```
    """
    validate_int(num_pairs, name="num_pairs")
    validate_ge(num_pairs, 0, name="num_pairs")
    validate_in(heredity, _HEREDITY, name="heredity")
    if strengths.ndim != 1 or len(strengths) != len(pairs):
        msg = f"Expected strengths of shape ({len(pairs)},) but received {tuple(strengths.shape)}"
        raise ValueError(msg)
    order = strengths.argsort(descending=True, stable=True).tolist()
    allowed = [
        tuple(pairs[i])
        for i in order
        if satisfies_heredity(pairs[i], main_effects, heredity=heredity)
    ]
    return tuple(allowed[:num_pairs])

r"""Contain the ``rich`` tables of the results of additive models.

The names are given to ``rich`` as ``Text`` and not as markup, so a name
with square brackets is shown as it is.
"""

from __future__ import annotations

__all__ = ["importance_table", "missing_table", "model_table", "pattern_table"]

from typing import TYPE_CHECKING

from coola.validation import validate_isinstance
from rich.table import Table
from rich.text import Text

from xainam.models import AdditiveModel
from xainam.utils.validation import validate_feature_names

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from xainam.explain import PatternGAM, ShapeCurve


def model_table(model: AdditiveModel, *, feature_names: Sequence[str] | None = None) -> Table:
    r"""Describe the terms of a model.

    Args:
        model: The model.
        feature_names: The names of the features. ``None`` shows their
            indices.

    Returns:
        A table with a row per term: its features, its order and whether
            it is active. The caption gives the number of parameters.

    Raises:
        TypeError: if the model is not an additive model.
        ValueError: if the number of ``feature_names`` is not the number
            of features of the model.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> from xainam.models import NAM
        >>> from xainam.report import model_table
        >>> from xainam.tasks import Regression
        >>> table = model_table(NAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 1)]))
        >>> table.row_count
        4

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_feature_names(feature_names, model.num_features)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    table = Table(title=Text(type(model).__qualname__), caption=f"{num_parameters:,} parameters")
    table.add_column("term")
    table.add_column("order", justify="right")
    table.add_column("active")
    active = set(model.active_terms)
    for index, term in enumerate(model.terms):
        table.add_row(
            _format_term(term, feature_names), str(len(term)), "yes" if index in active else "no"
        )
    return table


def importance_table(
    importances: torch.Tensor,
    terms: Sequence[Sequence[int]],
    *,
    feature_names: Sequence[str] | None = None,
) -> Table:
    r"""Rank terms, or groups of features, by their importance.

    Args:
        importances: The importances, of shape ``(num_terms,)`` or
            ``(num_terms, num_outputs)``, for example from
            ``feature_importance`` or ``group_importance``.
        terms: The terms of the model, or the groups, as sequences of
            feature indices, in the order of ``importances``.
        feature_names: The names of the features. ``None`` shows their
            indices.

    Returns:
        A table with a row per term, from the largest importance to the
            smallest, averaged over the outputs.

    Raises:
        ValueError: if ``importances`` does not have one row per term, or
            if a feature of a term has no name in ``feature_names``.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import feature_importance
        >>> from xainam.models import NAM
        >>> from xainam.report import importance_table
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(3), task=Regression())
        >>> x = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> data = TableData(model.schema, x)
        >>> table = importance_table(feature_importance(model, data), model.terms)
        >>> table.row_count
        3

        ```
    """
    if importances.ndim not in (1, 2) or len(importances) != len(terms):
        msg = (
            f"Expected importances of shape ({len(terms)},) or ({len(terms)}, num_outputs) "
            f"but received {tuple(importances.shape)}"
        )
        raise ValueError(msg)
    _validate_names(terms, feature_names)
    values = importances.detach().cpu().reshape(len(terms), -1 if len(terms) else 1)
    table = Table(title="importance")
    table.add_column("term")
    num_outputs = values.shape[1]
    for output in range(num_outputs):
        table.add_column("importance" if num_outputs == 1 else f"output {output}", justify="right")
    order = values.float().mean(dim=1).argsort(descending=True, stable=True)
    for index in order.tolist():
        table.add_row(
            _format_term(terms[index], feature_names),
            *[f"{value:.4g}" for value in values[index].tolist()],
        )
    return table


def pattern_table(
    pattern: PatternGAM,
    terms: Sequence[Sequence[int]],
    *,
    feature_names: Sequence[str] | None = None,
) -> Table:
    r"""Show the PatternGAM explanation of each term.

    Args:
        pattern: The explanation, from ``pattern_gam``.
        terms: The terms of the explained model.
        feature_names: The names of the features. ``None`` shows their
            indices.

    Returns:
        A table with a row per term, in the order of ``terms``, with the
            attributes of ``pattern`` and its importance.

    Raises:
        ValueError: if ``pattern`` does not have one value per term, or
            if a feature of a term has no name in ``feature_names``.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import pattern_gam
        >>> from xainam.models import NAM
        >>> from xainam.report import pattern_table
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(3), task=Regression())
        >>> x = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> data = TableData(model.schema, x, x[:, :1])
        >>> pattern_table(pattern_gam(model, data), model.terms).row_count
        3

        ```
    """
    if len(pattern.pattern) != len(terms):
        msg = f"Expected an explanation of {len(terms)} terms but it has {len(pattern.pattern)}"
        raise ValueError(msg)
    _validate_names(terms, feature_names)
    fields = ("pattern", "slope", "intercept", "model_std", "pattern_std", "importance")
    table = Table(title="PatternGAM")
    table.add_column("term")
    for field in fields:
        table.add_column(field, justify="right")
    values = [getattr(pattern, field).detach().cpu().tolist() for field in fields]
    for term, *row in zip(terms, *values, strict=True):
        table.add_row(_format_term(term, feature_names), *[f"{value:.4g}" for value in row])
    return table


def _validate_names(terms: Sequence[Sequence[int]], feature_names: Sequence[str] | None) -> None:
    r"""Check that each feature of the terms has a name.

    Args:
        terms: The terms.
        feature_names: The names of the features, or ``None``.

    Raises:
        ValueError: if a feature of a term has no name.
    """
    if feature_names is None:
        return
    largest = max((index for term in terms for index in term), default=-1)
    if largest >= len(feature_names):
        msg = f"Expected at least {largest + 1} feature names but received {len(feature_names)}"
        raise ValueError(msg)


def missing_table(
    curves: Sequence[ShapeCurve], *, feature_names: Sequence[str] | None = None
) -> Table:
    r"""Show the effect of a missing value of each feature.

    Args:
        curves: The curves, from ``shape_curves``.
        feature_names: The names of the features. ``None`` shows their
            indices.

    Returns:
        A table with a row per curve: its feature and the centered
            contribution of a missing value for each output, or ``-`` if
            the model does not handle it.

    Raises:
        ValueError: if a feature of a curve has no name in
            ``feature_names``.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import shape_curves
        >>> from xainam.models import NAM
        >>> from xainam.report import missing_table
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(3, nullable=True), task=Regression())
        >>> x = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> missing_table(shape_curves(model, TableData(model.schema, x))).row_count
        3

        ```
    """
    _validate_names([(curve.feature,) for curve in curves], feature_names)
    num_outputs = curves[0].y.shape[1] if curves else 1
    table = Table(title="effect of a missing value")
    table.add_column("feature")
    for output in range(num_outputs):
        table.add_column("missing" if num_outputs == 1 else f"output {output}", justify="right")
    for curve in curves:
        values = (
            ["-"] * num_outputs
            if curve.missing_effect is None
            else [f"{value:.4g}" for value in curve.missing_effect.tolist()]
        )
        table.add_row(_format_term((curve.feature,), feature_names), *values)
    return table


def _format_term(term: Sequence[int], feature_names: Sequence[str] | None) -> Text:
    r"""Format a term as the names of its features.

    Args:
        term: The feature indices of the term.
        feature_names: The names of the features, or ``None``.

    Returns:
        The names, or the indices, separated by ``x``.
    """
    names = [str(i) if feature_names is None else feature_names[i] for i in term]
    return Text(" x ".join(names))

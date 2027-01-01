r"""Contain the logging of the report tables.

The package never calls ``print`` and never configures the handlers of
``logging``: it is up to the application.
"""

from __future__ import annotations

__all__ = ["log_table"]

import io
import logging
from typing import TYPE_CHECKING

from rich.console import Console

if TYPE_CHECKING:
    from rich.table import Table

# Wide enough that no table is wrapped: a table does not grow beyond its content.
_WIDTH = 1000


def log_table(
    table: Table, *, logger: logging.Logger | None = None, level: int = logging.INFO
) -> None:
    r"""Render a table as text and log it as one record.

    The text has no colour codes, so it stays readable in a log file.
    ``logging`` does not show ``INFO`` records without a configured
    handler: configure one in the application, for example with
    ``logging.basicConfig(level=logging.INFO)``.

    Args:
        table: The table, for example from ``importance_table``.
        logger: The logger. ``None`` uses the logger ``xainam.report``.
        level: The level of the record.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.report import log_table, model_table
        >>> from xainam.tasks import Regression
        >>> log_table(model_table(NAM(schema=Schema.numeric(2), task=Regression())))

        ```
    """
    if logger is None:
        logger = logging.getLogger("xainam.report")
    if logger.isEnabledFor(level):
        logger.log(level, "\n%s", _render(table))


def _render(table: Table) -> str:
    r"""Render a table as plain text.

    Args:
        table: The table.

    Returns:
        The text, without colour codes nor trailing newline.
    """
    buffer = io.StringIO()
    console = Console(
        file=buffer, width=_WIDTH, color_system=None, force_terminal=False, force_jupyter=False
    )
    console.print(table)
    return buffer.getvalue().rstrip()

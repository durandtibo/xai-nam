r"""Contain the reports of the results of additive models, as ``rich``
tables sent through ``logging``."""

from __future__ import annotations

__all__ = ["importance_table", "log_table", "missing_table", "model_table", "pattern_table"]

from xainam.report.log import log_table
from xainam.report.tables import importance_table, missing_table, model_table, pattern_table

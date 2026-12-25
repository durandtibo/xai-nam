from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.table import Table
from rich.text import Text

from xainam.report import log_table
from xainam.report.log import _render

if TYPE_CHECKING:
    import pytest


def _table(name: str = "age") -> Table:
    table = Table()
    table.add_column("term")
    table.add_row(Text(name))
    return table


###############################
#     Tests for log_table     #
###############################


def test_log_table_one_record_of_the_default_logger(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        log_table(_table())
    assert [record.name for record in caplog.records] == ["xainam.report"]
    assert caplog.records[0].levelno == logging.INFO
    assert caplog.records[0].getMessage() == f"\n{_render(_table())}"


def test_log_table_with_a_logger_and_a_level(caplog: pytest.LogCaptureFixture) -> None:
    log_table(_table(), logger=logging.getLogger("tests.report"), level=logging.WARNING)
    assert [record.name for record in caplog.records] == ["tests.report"]
    assert caplog.records[0].levelno == logging.WARNING


def test_log_table_disabled_level(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="xainam.report"):
        log_table(_table())
    assert caplog.records == []


def test_log_table_does_not_print(capsys: pytest.CaptureFixture[str]) -> None:
    log_table(_table(), level=logging.DEBUG)
    assert capsys.readouterr().out == ""


#############################
#     Tests for _render     #
#############################


def test_render_shows_the_names_as_they_are() -> None:
    assert "[x1] x x2" in _render(_table("[x1] x x2"))


def test_render_has_no_colour_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    table = _table()
    table.title = "[bold red]title"
    assert "\x1b" not in _render(table)


def test_render_does_not_wrap_long_names() -> None:
    assert "a" * 300 in _render(_table("a" * 300))


def test_render_has_no_trailing_newline() -> None:
    assert not _render(_table()).endswith("\n")

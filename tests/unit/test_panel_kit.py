# SPDX-License-Identifier: MIT-0
"""What the panel sends to ThemeForge's parts (``gui/tabs/kit.py``)."""

from __future__ import annotations

from studioforge.gui import state as st
from studioforge.gui.tabs.download import _download_row
from studioforge.gui.tabs.kit import new_lines


def test_only_new_log_lines_are_sent() -> None:
    assert new_lines([], ["a", "b"]) == (["a", "b"], True)
    assert new_lines(["a", "b"], ["a", "b"]) == ([], False)
    assert new_lines(["a", "b"], ["a", "b", "c"]) == (["c"], False)
    assert new_lines(["a", "b", "c"], ["b", "c", "d"]) == (["d"], False), "the tail moved on"
    assert new_lines(["a", "b"], ["x", "y"]) == (["x", "y"], True), "more came than the tail holds"
    assert new_lines(["a", "a"], ["a", "a", "a"]) == (["a"], False)


def _group(status: str, error: str | None = None) -> st.DownloadGroupRow:
    return st.DownloadGroupRow("g1", "Model", status, 42, 100, 0.0, None, error, 1)


def test_a_download_keeps_its_buttons_and_reasons() -> None:
    paused = _download_row(_group("paused"))
    assert paused["state"] == "running", "still to come: the kit would call any other state over"
    assert paused["detail"].startswith("paused · ")
    assert [name for name, _ in paused["actions"]] == ["resume", "cancel"]
    failed = _download_row(_group("failed", "no route"), note="Resume continues from 42 B")
    assert failed["state"] == "failed"
    assert failed["detail"].splitlines()[1:] == ["Resume continues from 42 B", "no route"]
    assert _download_row(_group("completed"))["actions"] == []

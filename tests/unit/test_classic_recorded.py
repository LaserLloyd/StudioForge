# SPDX-License-Identifier: MIT-0
"""A classic lease client gets the recorded answers, whatever mode the broker is in.

The recording was made with the broker off, on the build before enforcement. It is compared
exactly: status, the headers kept, and the body's text. See ``tests/fixtures/classic_script.py``
for what is asked, what is normalised and how to record again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.classic_script import ANSWERS, POLICY, SCENARIOS, make_app, record

RECORDED: list[dict[str, Any]] = json.loads(ANSWERS.read_text("utf-8"))


def readable(row: dict[str, Any]) -> str:
    """One answer with its body laid out, members in the order they were sent."""
    try:
        body = json.dumps(json.loads(row["body"]), indent=1, ensure_ascii=False)
    except ValueError:
        body = row["body"]
    head = {key: value for key, value in row.items() if key != "body"}
    return f"{json.dumps(head, indent=1, ensure_ascii=False)}\n{body}"


def test_the_recording_covers_the_script() -> None:
    assert list(dict.fromkeys(row["scenario"] for row in RECORDED)) == list(SCENARIOS)


@pytest.mark.parametrize("mode", ["off", "observe", "enforce", "enforce without a policy"])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_a_classic_client_sees_what_was_recorded(tmp_path: Path, scenario: str, mode: str) -> None:
    policy = POLICY if mode in ("observe", "enforce") else None
    mode = mode.split()[0]
    got = record(lambda name: make_app(tmp_path / name, mode, policy), [scenario])
    want = [row for row in RECORDED if row["scenario"] == scenario]
    for number, (now, then) in enumerate(zip(got, want, strict=False), start=1):
        where = f"answer {number} of {scenario} ({then['request']})"
        assert readable(now) == readable(then), where
        assert now["body"] == then["body"], f"{where}: same content, different bytes"
    assert len(got) == len(want)

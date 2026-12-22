"""Run by the PRE-upgrade interpreter on a data directory the new code has used.

``python rollback_check.py <root>`` prints one JSON line: what the old server
answers there. With ``tokens`` as a second argument it only reports whether each
throwaway token in ``SF_ROLLBACK_TOKENS`` (a JSON object) is still accepted.
Used by ``tests/unit/test_upgrade_from_2_4_0.py``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_tokens(root: Path, scenario: object) -> None:
    tokens = json.loads(os.environ["SF_ROLLBACK_TOKENS"])
    with scenario.server(root) as (_app, http):  # type: ignore[attr-defined]
        accepted = {
            name: http.get("/api/status", headers={"Authorization": f"Bearer {token}"}).status_code
            for name, token in tokens.items()
        }
    print(json.dumps({"tokens": accepted}))


def main(root: Path, mode: str = "conversation") -> None:
    sys.path.insert(0, str(HERE))
    import scenario

    import studioforge
    from studioforge.db import SCHEMA_VERSION

    if mode == "tokens":
        check_tokens(root, scenario)
        return
    checkout = Path(studioforge.__file__).resolve().parents[2]
    ids = scenario.load_fixture()["ids"]
    companion = checkout / "packages" / "studioforge-companion" / "src"
    answers = scenario.converse(root, ids, companion)
    print(json.dumps({"schema_known_to_old_code": SCHEMA_VERSION, "answers": answers}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])

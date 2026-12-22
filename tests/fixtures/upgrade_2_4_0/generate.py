"""Make ``fixture.json`` with the PRE-upgrade code (commit c8f62ba).

Run it with that checkout's own environment; it refuses any other code::

    git worktree add --detach <dir> c8f62ba
    uv venv <dir>/.venv && uv pip install --python <dir>/.venv -e <dir> pytest
    <dir>/.venv/python tests/fixtures/upgrade_2_4_0/generate.py <dir> <scratch dir>

The scratch directory must be empty. Everything is synthetic: tiny GGUF headers,
text files standing in for engine binaries, and three fixed throwaway keys.
"""

from __future__ import annotations

import base64
import json
import re
import socket
import sqlite3
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixture.json"
OLD_SCHEMA = 16


def main(old_checkout: Path, root: Path) -> None:
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(old_checkout))
    companion = old_checkout / "packages" / "studioforge-companion" / "src"
    import scenario

    import studioforge
    from studioforge.db import SCHEMA_VERSION

    source = Path(studioforge.__file__).resolve()
    if old_checkout.resolve() not in source.parents or SCHEMA_VERSION != OLD_SCHEMA:
        raise SystemExit(
            f"run this with the pre-upgrade code, not {source} (schema {SCHEMA_VERSION})"
        )
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} is not empty")
    root = root.resolve()

    build = root / "build"
    ids = _make_data_dir(build, scenario)
    fixture: dict[str, Any] = {
        "made_with": "c8f62ba",
        "schema_version": OLD_SCHEMA,
        "ids": ids,
        **_dump(build, scenario),
    }
    check = root / "record"
    scenario.materialize(fixture, check)
    fixture["recorded"] = scenario.converse(check, ids, companion)

    text = json.dumps(scenario.wrap(fixture), indent=1, sort_keys=True) + "\n"
    private = (str(root), root.as_posix(), json.dumps(str(root))[1:-1], Path.home().name)
    for form in (*private, socket.gethostname()):
        if form.lower() in text.lower():
            at = text.lower().index(form.lower())
            raise SystemExit(
                f"the fixture would contain {form!r}: {text[max(0, at - 160) : at + 80]!r}"
            )
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(text)} bytes, models {ids}")


def _make_data_dir(root: Path, scenario: Any) -> dict[str, str]:
    """config.yaml, engines, models, registry, keys and settings, via the old code."""
    from tests.unit.test_gguf import llm_kv, write_gguf

    from studioforge.config import Config
    from studioforge.core import accounts

    data, models = root / "data", root / "models"
    wanted = {
        "chat": ("chat-7b", "llama", {}),
        "judge": ("judge-8b", "llama", {}),
        "translate": ("translate-2b", "llama", {}),
        "embed": ("embed-small", "bert", {"pooling_type": 1}),
        "doomed": ("doomed-1b", "llama", {}),
        "doomed_cli": ("doomed-cli-1b", "llama", {}),
    }
    for name, arch, extra in wanted.values():
        path = models / "acme" / f"{name}-GGUF" / f"{name}-Q4_K_M.gguf"
        path.parent.mkdir(parents=True)
        write_gguf(path, llm_kv(arch, **extra), [("token_embd.weight", (8, 4), 0)])

    for order, tag in enumerate(("b10100", "b10200", "b10300"), start=1):
        engine = data / "engines" / tag
        engine.mkdir(parents=True)
        for binary in ("llama-server", "llama-server.exe"):
            (engine / binary).write_bytes(f"fake engine {tag}\n".encode())
        meta = {
            "installed_at": 1_700_000_000 + order,
            "variant": "cuda",
            "backend": "cuda",
            "smoke_tested": True,
            "smoke_result": "passed",
            "version_string": f"version: {tag[1:]} (fake)",
        }
        (engine / "engine.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    # Deliberately not the newest install: an upgrade must not move to b10300.
    (data / "engines" / "active.json").write_text(
        json.dumps({"tag": "b10200", "updated_at": 1_700_000_100}), encoding="utf-8"
    )

    config = Config(
        data_dir=data,
        server={"port": 11234},
        # The stub children really listen: stay clear of a live server's default range.
        gateway={"child_port_start": 39100, "child_port_end": 39200},
        models={"dir": str(models)},
        engine={"pinned_tag": "b10200"},
        mcp={"pin": "246810"},
    )
    config.ensure_dirs()
    config.save(data / "config.yaml")

    # Keys first, with fixed tokens: a request needs one as soon as any exists.
    real = accounts.generate_token
    accounts.generate_token = scenario.throwaway_token
    try:
        with scenario.server(root) as (app, _http):
            store = accounts.AccountStore(app.state.db, data)
            for scope, name in (("admin", "ops"), ("inference", "general"), ("models", "bench")):
                store.create_key(name, scope, created_by="cli")
    finally:
        accounts.generate_token = real

    with scenario.server(root) as (_app, http):
        listing = json.loads(scenario.call(http, "admin", "GET", "/v1/models")["body"])
        found = sorted(row["id"] for row in listing["data"])
        ids = {}
        for role, (name, _arch, _extra) in wanted.items():
            matches = [i for i in found if i.split("/")[-1].lower().startswith(name + "-")]
            matches = matches or [i for i in found if name in i.lower()]
            ids[role] = min(matches, key=len)

        def put(method: str, path: str, body: dict[str, Any]) -> None:
            reply = scenario.call(http, "admin", method, path, json=body)
            if reply["status"] >= 300:
                raise SystemExit(f"{method} {path}: {reply['status']} {reply['body']}")

        put(
            "PUT",
            f"/api/models/{ids['chat']}/settings",
            {"ctx_size": 2048, "parallel": 2, "kv_cache_type": "q8_0", "ttl_s": 900},
        )
        put(
            "PUT",
            f"/api/models/{ids['translate']}/settings",
            {"ctx_size": 1024, "engine_tag": "b10100", "allowed_devices": [1]},
        )
        put("PUT", f"/api/models/{ids['embed']}/settings", {"parallel": 1})
        put(
            "POST",
            "/api/virtual-models",
            {"id": "judge-alias", "base_model_id": ids["judge"], "system_prompt": "Judge."},
        )
        ids["alias"] = "judge-alias"
    return ids


def _dump(root: Path, scenario: Any) -> dict[str, Any]:
    """The data directory as text, with its own location replaced by ``{ROOT}``."""
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if not path.is_file() or not (
            relative.startswith("models/") or relative.startswith("data/engines/")
        ):
            continue
        files[relative] = base64.b64encode(path.read_bytes()).decode("ascii")

    config_yaml = (root / "data" / "config.yaml").read_text(encoding="utf-8")
    yaml.safe_load(config_yaml)  # must be readable before we rewrite its paths
    for form in (str(root), root.as_posix()):
        config_yaml = config_yaml.replace(form, scenario.ROOT_TOKEN)
    config_yaml = re.sub(r"\{ROOT\}[^\s'\"]*", lambda m: m.group(0).replace("\\", "/"), config_yaml)

    connection = sqlite3.connect(root / scenario.DB_NAME)
    try:
        schema = [
            row[0]
            for row in connection.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                "AND name NOT LIKE 'sqlite_%' ORDER BY type != 'table', rowid"
            )
        ]
        rows = {}
        for (table,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall():
            cursor = connection.execute(f'SELECT * FROM "{table}"')
            columns = [c[0] for c in cursor.description]
            values = [[_encode_cell(v, root, scenario) for v in row] for row in cursor]
            if values:
                rows[table] = {"columns": columns, "values": values}
    finally:
        connection.close()
    return {
        "config_yaml": config_yaml,
        "files": files,
        "database": {"schema": schema, "rows": rows},
    }


def _encode_cell(value: Any, root: Path, scenario: Any) -> Any:
    if isinstance(value, bytes):
        return {"$blob": base64.b64encode(value).decode("ascii")}
    if not isinstance(value, str):
        return value
    if value[:1] in "[{":
        try:
            parsed = json.loads(value)
        except ValueError:
            pass
        else:
            portable = scenario.walk(parsed, lambda s: scenario.to_portable(s, root))
            return value if portable == parsed else {"$json": portable}
    return scenario.to_portable(value, root)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))

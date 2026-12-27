"""The pre-upgrade data directory, and one fixed conversation with a server over it.

Imported by ``generate.py`` (run with the pre-upgrade code) and by
``tests/unit/test_upgrade_from_2_4_0.py`` (run with the current code), so both are
asked exactly the same things. It therefore uses only what exists in both: the
public routes, the CLI, ``load_config``/``build_state``/``create_app`` and, for
the priority hold, ``ModelManager._priority_holds``.

Nothing here needs a GPU or an engine: the GPU probe is the built-in fake, and a
launch of a fake ``engines/<tag>/llama-server`` is recorded and then served by the
stdlib stub.

Recorded bodies are normalised in exactly three ways, see :func:`normalise`:
lease ids, request-independent timestamps and ages, and the data directory's own
path (both runs live in different temporary folders). Ports of child processes
are normalised in launch commands only.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT_TOKEN = "{ROOT}"
FIXED_MTIME = 1_700_000_000
DB_NAME = "data/registry.sqlite3"
SCOPES = ("admin", "inference", "models")
BASE_URL = "http://127.0.0.1:11234"
GIB = 1024**3

FAKE_GPUS = [
    {"index": i, "name": "Fake GPU", "total_bytes": 24 * GIB, "compute_capability": [8, 6]}
    for i in (0, 1)
]

#: Numeric or string fields that carry a clock reading or an age.
TIME_KEYS = (
    "created_at",
    "renewed_at",
    "renew_time",
    "acquire_time",
    "last_activity_at",
    "expires_at",
    "expires_in_s",
    "idle_s",
    "idle_for_s",
    "age_s",
    "at",
    "ts",
    "since",
    "created",
    "last_used_at",
    "uptime_s",
)


def throwaway_token(scope: str) -> str:
    """The fixture's keys. Fixed strings that have never protected anything."""
    letter = {"admin": "a", "inference": "i", "models": "m"}[scope]
    return "sf-" + letter + "-" + f"upgradefixture{scope}".ljust(43, "0")


#: Longest string written to ``fixture.json``; longer ones are split so that line-based
#: tools (diffs, the repository's secret scan) stay usable on it.
WRAP = 120


def wrap(value: Any) -> Any:
    if isinstance(value, str) and len(value) > WRAP:
        return {"$long": [value[i : i + WRAP] for i in range(0, len(value), WRAP)]}
    if isinstance(value, dict):
        return {k: wrap(v) for k, v in value.items()}
    return [wrap(v) for v in value] if isinstance(value, list) else value


def unwrap(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$long"}:
            return "".join(value["$long"])
        return {k: unwrap(v) for k, v in value.items()}
    return [unwrap(v) for v in value] if isinstance(value, list) else value


def load_fixture() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "fixture.json"
    return unwrap(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def to_portable(value: str, root: Path) -> str:
    """``<root>/a/b`` as ``{ROOT}/a/b``; anything else unchanged."""
    for form in (str(root), root.as_posix()):
        if value == form:
            return ROOT_TOKEN
        if value.startswith(form) and value[len(form)] in "\\/":
            return ROOT_TOKEN + "/" + value[len(form) + 1 :].replace("\\", "/")
    return value


def from_portable(value: str, root: Path) -> str:
    if value == ROOT_TOKEN:
        return str(root)
    if value.startswith(ROOT_TOKEN + "/"):
        return str(root.joinpath(*value[len(ROOT_TOKEN) + 1 :].split("/")))
    return value


def walk(value: Any, transform: Any) -> Any:
    if isinstance(value, dict):
        return {walk(k, transform): walk(v, transform) for k, v in value.items()}
    if isinstance(value, list):
        return [walk(v, transform) for v in value]
    return transform(value) if isinstance(value, str) else value


# ---------------------------------------------------------------------------
# The data directory
# ---------------------------------------------------------------------------


def materialize(fixture: dict[str, Any], root: Path) -> None:
    """Lay the recorded pre-upgrade data directory out under ``root``."""
    for relative, blob in fixture["files"].items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(blob))
        os.utime(target, (FIXED_MTIME, FIXED_MTIME))
    config = root / "data" / "config.yaml"
    config.write_text(fixture["config_yaml"].replace(ROOT_TOKEN, root.as_posix()), encoding="utf-8")
    database = fixture["database"]
    connection = sqlite3.connect(root / DB_NAME)
    try:
        for statement in database["schema"]:
            connection.execute(statement)
        for table, content in database["rows"].items():
            columns = ", ".join(f'"{c}"' for c in content["columns"])
            marks = ", ".join("?" for _ in content["columns"])
            for row in content["values"]:
                values = [_decode_cell(cell, root) for cell in row]
                connection.execute(f'INSERT INTO "{table}" ({columns}) VALUES ({marks})', values)
        connection.commit()
    finally:
        connection.close()


def _decode_cell(cell: Any, root: Path) -> Any:
    if isinstance(cell, dict) and "$json" in cell:
        return json.dumps(walk(cell["$json"], lambda s: from_portable(s, root)))
    if isinstance(cell, dict) and "$blob" in cell:
        return base64.b64decode(cell["$blob"])
    return from_portable(cell, root) if isinstance(cell, str) else cell


# ---------------------------------------------------------------------------
# A server over it
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _environment(values: dict[str, str], drop: tuple[str, ...]) -> Iterator[None]:
    before = dict(os.environ)
    for name in drop:
        os.environ.pop(name, None)
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


@contextlib.contextmanager
def _recorded_launches(root: Path, launches: list[dict[str, Any]]) -> Iterator[None]:
    """Record every launch of a fixture engine and run the stdlib stub in its place."""
    from studioforge.testing import stub_llama_server

    stub = str(Path(stub_llama_server.__file__).resolve())
    real = asyncio.create_subprocess_exec

    async def launch(program: Any, *args: Any, **kwargs: Any) -> Any:
        path = Path(str(program))
        if path.name.startswith("llama-server") and root in path.parents:
            argv = [str(a) for a in args]
            launches.append(
                {
                    "model": argv[argv.index("--alias") + 1] if "--alias" in argv else "",
                    "build": path.parent.name,
                    "argv": [
                        "<port>" if i and argv[i - 1] == "--port" else to_portable(a, root)
                        for i, a in enumerate(argv)
                    ],
                }
            )
            return await real(sys.executable, "-u", stub, *args, **kwargs)
        return await real(program, *args, **kwargs)

    asyncio.create_subprocess_exec = launch  # type: ignore[assignment]
    try:
        yield
    finally:
        asyncio.create_subprocess_exec = real  # type: ignore[assignment]


@contextlib.contextmanager
def _no_other_processes() -> Iterator[None]:
    """The server reports llama-servers it did not start; this machine may be running
    real ones, which must neither change a result nor end up in the recording."""
    import psutil

    real = psutil.process_iter
    psutil.process_iter = lambda *args, **kwargs: iter(())  # type: ignore[assignment]
    try:
        yield
    finally:
        psutil.process_iter = real


@contextlib.contextmanager
def server(root: Path, launches: list[dict[str, Any]] | None = None) -> Iterator[tuple[Any, Any]]:
    """The application over ``root/data``, booted: ``(app, TestClient)``."""
    from fastapi.testclient import TestClient

    from studioforge.api.app import build_state, create_app
    from studioforge.config import load_config
    from studioforge.core.gpu import reset_probe
    from studioforge.logging import configure_logging

    environment = {
        "SF_DATA_DIR": str(root / "data"),
        "SF_GPU_PROBE": "fake",
        "SF_FAKE_GPUS": json.dumps(FAKE_GPUS),
        "SF_SECRETS_BACKEND": "file",
        "SF_NO_INSTALL_DISCOVERY": "1",
        # Linux starts engines through a small wrapper; the launches are recorded without it.
        "SF_NO_PDEATHSIG": "1",
    }
    drop = ("SF_CONFIG", "SF_API_KEY", "SF_MODELS_DIR", "SF_PORT", "SF_HOST", "HF_TOKEN")
    reset_probe()
    with (
        _environment(environment, drop),
        _no_other_processes(),
        _recorded_launches(root, [] if launches is None else launches),
    ):
        config = load_config(root / "data" / "config.yaml")
        app = create_app(config, state=build_state(config), start_background=False)
        try:
            with TestClient(
                app, base_url=BASE_URL, client=("127.0.0.1", 50000), raise_server_exceptions=False
            ) as http:
                deadline = time.monotonic() + 60
                while not app.state.boot.scanned.is_set() or app.state.boot.phase != "ready":
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"boot stuck in {app.state.boot.phase!r}")
                    time.sleep(0.05)
                yield app, http
        finally:
            app.state.db.close()
            reset_probe()
            configure_logging("INFO")


def call(
    http: Any, who: str | None, method: str, path: str, *, client: str = "", **kwargs: Any
) -> dict[str, Any]:
    """One request as the key of scope ``who`` (``None`` = no key at all)."""
    headers = {}
    if who is not None:
        token = throwaway_token(who) if who in SCOPES else "sf-i-" + "nosuchkey".ljust(43, "0")
        headers["Authorization"] = f"Bearer {token}"
    if client:
        headers["X-SF-Client"] = client
    response = http.request(method, path, headers=headers, **kwargs)
    kept = ("content-type", "retry-after", "deprecation", "link", "www-authenticate")
    return {
        "status": response.status_code,
        "headers": {k: v for k, v in response.headers.items() if k in kept},
        "body": response.content.decode("utf-8"),
    }


def portable_paths(text: str, root: Path) -> str:
    """The data directory's own path, in whatever form it appears, as ``{ROOT}``."""
    for form in (json.dumps(str(root))[1:-1], str(root), root.as_posix()):
        text = text.replace(form, ROOT_TOKEN)
    return re.sub(
        r'\{ROOT\}[^"\s]*', lambda m: m.group(0).replace("\\\\", "/").replace("\\", "/"), text
    )


def normalise(text: str, root: Path, lease_ids: list[str]) -> str:
    """For byte comparison: lease ids, clocks and ages, and the data directory.

    A clock stays its own kind of value (``0.0``, ``0`` or ``"<time>"``), so a
    field that changes type still shows up.
    """
    for number, lease_id in enumerate(lease_ids):
        text = text.replace(lease_id, f"<lease-{number}>")
    keys = "|".join(TIME_KEYS)

    def clock(match: re.Match[str]) -> str:
        value = match.group(2)
        if value.startswith('"'):
            return match.group(1) + '"<time>"'
        return match.group(1) + ("0.0" if "." in value or "e" in value else "0")

    text = re.sub(
        rf'("(?:{keys})":\s*)(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?|"\d{{4}}-\d\d-\d\dT[^"]*")',
        clock,
        text,
    )
    return portable_paths(text, root)


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------


def converse(root: Path, ids: dict[str, str], companion_src: Path) -> dict[str, Any]:
    """Everything recorded about a server over ``root``, in a fixed order.

    ``ids`` maps roles (chat, judge, alias, translate, embed, doomed, doomed_cli)
    to model ids. ``companion_src`` is the ``sfctl`` source directory.
    """
    launches: list[dict[str, Any]] = []
    out: dict[str, Any] = {}
    lease_ids: list[str] = []

    with server(root, launches) as (app, http):
        _reads(http, out, ids)
        out["keys"] = _keys(app)
        out["leases"] = _leases(http, ids, lease_ids)
        out["priority_hold"] = _priority_hold(app, http, ids)
        out["loads"] = _loads(http, ids, launches)
        out["status_loaded"] = call(http, "admin", "GET", "/api/status")
        out["sfctl_status"] = _sfctl(http, companion_src, ["status", "--json"])["output"]
        call(http, "admin", "POST", "/api/models/unload-all")
        out["delete"] = _delete(http, root, ids)
        out["sfctl_delete"] = _sfctl(
            http,
            companion_src,
            ["models", "delete", ids["doomed_cli"], "--files", "--yes", "--json"],
        )
        out["files_after_delete"] = sorted(
            p.relative_to(root).as_posix() for p in (root / "models").rglob("*.gguf")
        )

    # A server of its own, so the lockout a wrong key earns cannot touch the rest.
    with server(root) as (_app, http):
        out["scopes"] = _scope_matrix(http)

    out["launches"] = launches
    for group in ("leases", "priority_hold", "delete"):
        for entry in out[group].values():
            entry["body"] = normalise(entry["body"], root, lease_ids)
    # Shape comparisons: only the data directory needs rewriting.
    for name in ("health", "status", "status_loaded"):
        out[name]["body"] = portable_paths(out[name]["body"], root)
    out["sfctl_status"] = portable_paths(out["sfctl_status"], root)
    out["sfctl_delete"]["output"] = normalise(out["sfctl_delete"]["output"], root, lease_ids)
    out["settings"] = walk(out["settings"], lambda s: to_portable(s, root))
    return out


def _reads(http: Any, out: dict[str, Any], ids: dict[str, str]) -> None:
    out["health"] = call(http, "admin", "GET", "/health")
    out["status"] = call(http, "admin", "GET", "/api/status")
    listing = json.loads(call(http, "inference", "GET", "/v1/models")["body"])
    out["model_ids"] = sorted(row["id"] for row in listing["data"])
    out["settings"] = {
        model_id: json.loads(call(http, "admin", "GET", f"/api/models/{model_id}/settings")["body"])
        for model_id in out["model_ids"]
    }


def _keys(app: Any) -> list[dict[str, Any]]:
    from studioforge.core.accounts import AccountStore

    store = AccountStore(app.state.db, app.state.config.data_dir)
    keys = [record.public() for record in store.list_keys()]
    for key in keys:
        key.pop("last_used_at", None)
    return sorted(keys, key=lambda k: str(k["name"]))


def _scope_matrix(http: Any) -> dict[str, dict[str, int]]:
    """Status codes only: who may reach what. Nothing here changes anything."""
    probes = {
        "status": ("GET", "/api/status", {}),
        "v1_models": ("GET", "/v1/models", {}),
        "keys": ("GET", "/api/keys", {}),
        "config": ("GET", "/api/config", {}),
        "lease_bad_body": ("POST", "/api/leases", {"json": {"devices": "x"}}),
        "settings_unknown": ("PUT", "/api/models/no-such/settings", {"json": {}}),
        "delete_unknown": ("DELETE", "/api/models/no-such?delete_files=true&confirm=true", {}),
        "download_empty": ("POST", "/api/downloads", {"json": {}}),
        "engine_activate_unknown": ("POST", "/api/engine/activate", {"json": {"tag": "nope"}}),
    }
    matrix: dict[str, dict[str, int]] = {}
    for who in (*SCOPES, None):
        matrix[str(who)] = {
            name: call(http, who, method, path, **kwargs)["status"]
            for name, (method, path, kwargs) in probes.items()
        }
    matrix["wrong"] = {"status": call(http, "wrong", "GET", "/api/status")["status"]}
    return matrix


def _leases(http: Any, ids: dict[str, str], lease_ids: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def take(name: str, holder: str, body: dict[str, Any]) -> str:
        out[name] = call(
            http, "inference", "POST", "/api/leases", client=holder, json={**body, "holder": holder}
        )
        parsed = json.loads(out[name]["body"])
        lease_id = str(parsed.get("lease_id") or "")
        if lease_id:
            lease_ids.append(lease_id)
        return lease_id

    first = take(
        "acquire", "bench-a", {"devices": [1], "reason": "upgrade-test", "idle_ttl_s": 3600}
    )
    take("refused", "bench-b", {"devices": [1], "reason": "upgrade-test"})
    out["renew"] = call(
        http,
        "inference",
        "PATCH",
        f"/api/leases/{first}",
        client="bench-a",
        json={"renew_time": "now"},
    )
    out["touch"] = call(http, "inference", "POST", f"/api/leases/{first}/touch", client="bench-a")
    out["release"] = call(http, "inference", "DELETE", f"/api/leases/{first}", client="bench-a")
    with_model = take("acquire_models", "bench-a", {"devices": [0], "model_ids": [ids["chat"]]})
    out["release_models"] = call(
        http, "inference", "DELETE", f"/api/leases/{with_model}", client="bench-a"
    )
    return out


def _priority_hold(app: Any, http: Any, ids: dict[str, str]) -> dict[str, Any]:
    """While a tier-1 load of the judge holds the queue, lower tiers get the 503."""
    holds = app.state.manager._priority_holds
    holds[ids["judge"]] = 1
    try:
        chat = {"model": ids["chat"], "messages": [{"role": "user", "content": "hi"}]}
        return {
            "load": call(http, "inference", "POST", f"/api/models/{ids['chat']}/load", json={}),
            "chat": call(http, "inference", "POST", "/v1/chat/completions", json=chat),
            "chat_stream": call(
                http, "inference", "POST", "/v1/chat/completions", json={**chat, "stream": True}
            ),
            "embeddings": call(
                http,
                "inference",
                "POST",
                "/v1/embeddings",
                json={"model": ids["embed"], "input": "x"},
            ),
        }
    finally:
        holds.clear()


def _loads(http: Any, ids: dict[str, str], launches: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in ("chat", "judge", "alias", "translate", "embed"):
        reply = call(http, "admin", "POST", f"/api/models/{ids[role]}/load", json={})
        out[role] = {"status": reply["status"]}
    completion = call(
        http,
        "inference",
        "POST",
        "/v1/chat/completions",
        json={"model": ids["chat"], "messages": [{"role": "user", "content": "hi"}]},
    )
    out["completion"] = {"status": completion["status"]}
    return out


def _delete(http: Any, root: Path, ids: dict[str, str]) -> dict[str, Any]:
    path = f"/api/models/{ids['doomed']}?delete_files=true&confirm=true"
    unconfirmed = f"/api/models/{ids['doomed']}?delete_files=true"
    return {
        "as_inference": call(http, "inference", "DELETE", path),
        "as_models": call(http, "models", "DELETE", path),
        "unconfirmed": call(http, "admin", "DELETE", unconfirmed),
        "as_admin": call(http, "admin", "DELETE", path),
        "again": call(http, "admin", "DELETE", path),
    }


def _sfctl(http: Any, companion_src: Path, args: list[str]) -> dict[str, Any]:
    """Run ``sfctl`` against this server; returns its output and what it sent."""
    import httpx
    from typer.testing import CliRunner

    if str(companion_src) not in sys.path:
        sys.path.insert(0, str(companion_src))
    from studioforge_companion import cli
    from studioforge_companion.client import StudioForgeClient

    sent: list[str] = []

    def forward(request: httpx.Request) -> httpx.Response:
        target = request.url.raw_path.decode()
        if request.method != "GET":
            sent.append(f"{request.method} {target}")
        response = http.request(
            request.method, target, headers=dict(request.headers), content=request.read()
        )
        return httpx.Response(
            response.status_code,
            headers={"content-type": response.headers.get("content-type", "")},
            content=response.content,
        )

    original = StudioForgeClient._build
    StudioForgeClient._build = lambda self: httpx.AsyncClient(  # type: ignore[method-assign]
        headers=self.profile.auth_headers(), transport=httpx.MockTransport(forward)
    )
    try:
        result = CliRunner().invoke(
            cli.app, ["--url", BASE_URL, "--api-key", throwaway_token("admin"), *args]
        )
    finally:
        StudioForgeClient._build = original  # type: ignore[method-assign]
    return {"exit": result.exit_code, "output": result.stdout, "sent": sent}

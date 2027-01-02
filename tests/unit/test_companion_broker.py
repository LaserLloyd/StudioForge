"""``sfctl`` against a server with a broker, and against one without.

The broker side is the fake broker of ``packages/studioforge-tenant`` (real HTTP on loopback). A
checkout whose tenant package has no ``testing`` module yet may name another copy with
``SF_TENANT_SRC``; without either, only the tests against a server WITHOUT a broker run.

A small front server answers what the fake does not have (``/health``, ``/api/status``,
``/api/models``) from a fixed document and passes the rest on, so ``sfctl status`` runs whole.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPANION_SRC = REPO_ROOT / "packages" / "studioforge-companion" / "src"
TENANT_SRC = Path(
    os.environ.get("SF_TENANT_SRC") or REPO_ROOT / "packages" / "studioforge-tenant" / "src"
)
for source in (COMPANION_SRC, TENANT_SRC):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from studioforge_companion import cli  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

GOLDEN = Path(__file__).parent / "data" / "sfctl_status_vt1.txt"
STATUS = json.loads((Path(__file__).parent / "data" / "sfctl_status_vt1.json").read_text("utf-8"))
MODELS = {"models": [{"id": "example/chat", "ttl_remaining_s": 600}]}

GENERAL, ADMIN, OTHER = "test-general", "test-admin", "test-other"


class QuietServer(ThreadingHTTPServer):
    """A client that gave up breaks the pipe; the message about it must not land in another test."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass


class Front:
    """Fixed status documents, everything else passed on to ``behind`` (or 404)."""

    def __init__(self, behind: str | None = None, features: list[str] | None = None) -> None:
        self.behind = behind
        self.features = features
        self.seen: list[str] = []
        front = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _any(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                code, data = front.answer(self.command, self.path, body, dict(self.headers.items()))
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = do_DELETE = do_PUT = _any

        self.server = QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(
        self, method: str, path: str, body: bytes, headers: dict[str, str]
    ) -> tuple[int, bytes]:
        self.seen.append(f"{method} {path}")
        fixed: dict[str, Any] = {
            "/health": {"status": "ok", "version": cli.__version__},
            "/api/status": STATUS,
            "/api/models": MODELS,
        }
        if path in fixed:
            return 200, json.dumps(fixed[path]).encode()
        if path == "/api/capabilities" and self.features is not None:
            return 200, json.dumps({"implemented": {"features": self.features}}).encode()
        if self.behind is None:
            return 404, b'{"detail": "Not Found"}'
        request = urllib.request.Request(self.behind + path, data=body or None, method=method)
        for name, value in headers.items():
            if name.lower() in ("authorization", "content-type", "idempotency-key", "x-sf-client"):
                request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:  # noqa: S310 - loopback
                return reply.status, reply.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(autouse=True)
def wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("SF_API_KEY", raising=False)
    # The golden status shows ages: fix the clock the CLI computes them from.
    monkeypatch.setattr(cli.time, "time", lambda: 1_797_950_000.0)


def borders(text: str) -> str:
    """Table borders as one plain set: rich draws lighter ones on a Windows console."""
    plain = []
    for ch in text:
        if "\u2500" <= ch <= "\u257f":
            ch = "-" if ch in "\u2500\u2501\u2550" else "|" if ch in "\u2502\u2503\u2551" else "+"
        plain.append(ch)
    return "".join(plain)


def sfctl(url: str, *args: str, key: str = GENERAL) -> Any:
    command = ["--no-color", "--url", url, "--api-key", key, *args]
    result = CliRunner().invoke(cli.app, command)
    assert key not in result.output
    return result


# -- a server without the broker: nothing changes ------------------------------------------


@pytest.fixture(params=[None, ["lease_vacate", "lease_persistence"]], ids=["no-doc", "vt1"])
def old(request: pytest.FixtureRequest) -> Iterator[Front]:
    front = Front(features=request.param)
    yield front
    front.close()


def test_status_without_a_broker_is_what_it_was(old: Front) -> None:
    result = sfctl(old.url, "status")
    assert result.exit_code == 0, result.output
    assert borders(result.output) == borders(GOLDEN.read_text("utf-8"))
    assert not [call for call in old.seen if "/broker/" in call]


def test_status_json_is_the_servers_document_and_asks_nothing_new(old: Front) -> None:
    result = sfctl(old.url, "status", "--json")
    assert json.loads(result.output) == STATUS
    assert old.seen == ["GET /health", "GET /api/status", "GET /api/models"]


@pytest.mark.parametrize(
    "args",
    [
        ("queue",),
        ("queue", "cancel", "rq_1", "--yes"),
        ("queue", "bump", "rq_1", "-p", "2"),
        ("reservations",),
        ("reservations", "set", "0,1", "--for", "2h"),
        ("reservations", "pause", "bench", "--for", "2h"),
        ("reservations", "clear", "--ref", "x"),
        ("reservations", "extend", "ov_1", "--for", "1h"),
        ("priorities", "set", "bench", "--ceiling", "2"),
        ("whoami",),
        ("audit",),
        ("queue", "why"),
        ("queue", "rehearse"),
        ("queue", "mode"),
        ("queue", "mode", "observe"),
        ("queue", "mode", "enforce", "--yes"),
    ],
    ids=lambda a: "-".join(a[:2]),
)
def test_new_commands_say_so_and_send_nothing(old: Front, args: tuple[str, ...]) -> None:
    result = sfctl(old.url, *args, "--json")
    assert result.exit_code == 1
    doc = json.loads(result.output)
    assert (doc["ok"], doc["code"]) == (False, "broker_unavailable")
    assert all(call.startswith("GET") and "/broker/" not in call for call in old.seen)


# -- a server with the broker ----------------------------------------------------------------


@pytest.fixture
def rig() -> Iterator[tuple[Any, Front]]:
    testing = pytest.importorskip("studioforge_tenant.testing")
    keys = {
        GENERAL: testing.FakeKey(id="k-general", scope="inference", tenants=("bench",)),
        OTHER: testing.FakeKey(id="k-other", scope="inference"),
        ADMIN: testing.FakeKey(id="k-admin", scope="admin"),
    }
    with testing.FakeBroker(keys=keys) as fake:
        front = Front(fake.url)
        yield fake, front
        front.close()
        assert fake.errors == []


def _post(fake: Any, body: dict[str, Any], key: str = GENERAL, tenant: str = "bench") -> Any:
    request = urllib.request.Request(
        fake.url + "/api/leases",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "X-SF-Client": tenant,
            "Prefer": "respond-async",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as reply:  # noqa: S310 - loopback
        return json.loads(reply.read())


def _ticket(fake: Any, **fields: Any) -> str:
    fake.hold([2])
    doc = _post(fake, {"devices": [2], "job_id": "j1", **fields})
    return str(doc["name"].split("/")[1])


def test_queue_shows_ticket_place_class_tenant_and_reason(rig: Any) -> None:
    fake, front = rig
    ident = _ticket(fake)
    text = sfctl(front.url, "queue").output
    row = next(line for line in text.splitlines() if ident in line)
    assert "(yours)" in row and "bench" in row and "3 background" in row
    assert re.search(r"GPU 2: held by ", row)
    assert json.loads(sfctl(front.url, "queue", "--json").output)["requests"][0]["id"] == ident


def test_status_gains_the_queue_and_keeps_its_json(rig: Any) -> None:
    fake, front = rig
    ident = _ticket(fake)
    text = sfctl(front.url, "status").output
    assert ident in text and "GPU queue" in text and "models in registry" in text
    assert json.loads(sfctl(front.url, "status", "--json").output) == STATUS


def test_somebody_elses_ticket_needs_a_flag_and_a_yes(rig: Any) -> None:
    """An admin key may change every ticket; a slip must not be able to cut a running job."""
    fake, front = rig
    fake.hold([2])
    doc = _post(fake, {"devices": [2], "job_id": "v1"}, key=OTHER, tenant="video-pipeline")
    ident = str(doc["name"].split("/")[1])

    def ticket_class() -> int:
        state = json.loads(sfctl(front.url, "queue", "--json", key=ADMIN).output)
        return int(state["requests"][0]["priority"])

    before = ticket_class()
    for verb in (("bump", ident, "-p", "1"), ("cancel", ident)):
        plain = sfctl(front.url, "queue", *verb, "--yes", "--json", key=ADMIN)
        assert plain.exit_code == 1 and json.loads(plain.output)["code"] == "other_tenant"
        assert "belongs to video-pipeline" in json.loads(plain.output)["error"]
        asked = sfctl(front.url, "queue", *verb, "--other-tenant", key=ADMIN)
        assert asked.exit_code == 3 and "of video-pipeline, class" in asked.output
    assert ticket_class() == before
    assert not [c for c in front.seen if c.startswith(("PATCH", "DELETE"))]
    args = ("queue", "bump", ident, "-p", "1", "--other-tenant", "--yes")
    assert sfctl(front.url, *args, key=ADMIN).exit_code == 0 and ticket_class() == 1


@pytest.mark.parametrize(
    "args",
    [
        ("reservations", "set", "0,1", "--to", "nobody", "--for", "1h", "--preempt"),
        ("reservations", "pause", "bench", "--for", "1h", "--preempt"),
        ("priorities", "set", "bench", "--ceiling", "1"),
    ],
    ids=["reserve", "pause", "priorities"],
)
def test_what_can_move_others_asks_first(rig: Any, args: tuple[str, ...]) -> None:
    _, front = rig
    asked = sfctl(front.url, *args, key=ADMIN)
    assert asked.exit_code == 3 and "requires confirmation" in asked.output
    assert not [c for c in front.seen if c.startswith(("POST", "PATCH"))]
    if args[0] == "priorities":
        assert "change bench: best 2 to 1" in asked.output
    assert sfctl(front.url, *args, "--yes", key=ADMIN).exit_code == 0


def test_server_text_is_never_read_as_markup(rig: Any) -> None:
    fake, front = rig
    _post(fake, {"devices": [0]}, tenant="[red]x")
    assert "[red]x" in sfctl(front.url, "queue", key=ADMIN).output


def test_whoami_drops_what_the_contract_does_not_know(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, front = rig
    answer = front.answer

    def hint(method: str, path: str, *rest: Any) -> tuple[int, bytes]:
        code, data = answer(method, path, *rest)
        if path.endswith("/whoami"):
            doc = json.loads(data)
            doc["principal"]["key_hint"] = "...abcd"
            data = json.dumps(doc).encode()
        return code, data

    monkeypatch.setattr(front, "answer", hint)
    assert "abcd" not in sfctl(front.url, "whoami", "--json").output


def test_memory_outside_the_queue_is_named_as_such(rig: Any) -> None:
    fake, front = rig
    fake.set_occupied(1, gib=6.5)
    assert "6.5 GiB in use by a program outside the queue" in sfctl(front.url, "queue").output


def test_an_unmapped_label_is_shown_to_admins(rig: Any) -> None:
    fake, front = rig
    _post(fake, {"devices": [0]}, tenant="old-tool")
    line = "labels that belong to no tenant: old-tool"
    assert line in sfctl(front.url, "queue", key=ADMIN).output
    assert line not in sfctl(front.url, "queue").output


def test_broken_readings_are_said_first(rig: Any) -> None:
    fake, front = rig
    fake.set_probe_healthy(False)
    assert "gives out nothing now: the GPU readings are broken" in sfctl(front.url, "queue").output


def test_a_notice_to_leave_is_shown(rig: Any) -> None:
    fake, front = rig
    lease = _post(fake, {"devices": [3], "client_capabilities": ["preempt_notice"]})
    fake.preempt(lease["id"])
    text = sfctl(front.url, "queue").output
    assert f"notice: lease {lease['id']} of bench: GPU 3 wanted back, ends in" in text


def test_cancel_and_bump_are_for_the_owner_of_the_ticket(rig: Any) -> None:
    fake, front = rig
    ident = _ticket(fake)
    refused = sfctl(front.url, "queue", "cancel", ident, "--yes", "--json", key=OTHER)
    assert refused.exit_code == 1 and json.loads(refused.output)["code"] == "other_tenant"
    args = ("queue", "cancel", ident, "--other-tenant", "--yes", "--json")
    assert json.loads(sfctl(front.url, *args, key=OTHER).output)["code"] == "not_your_lease"
    assert "class 2" in sfctl(front.url, "queue", "bump", ident, "-p", "2").output
    # The ceiling of the tenant is 2: the server lowers it and sfctl says so.
    assert "lowered: tenant ceiling" in sfctl(front.url, "queue", "bump", ident, "-p", "1").output
    assert sfctl(front.url, "queue", "cancel", ident).exit_code == 3  # asks; nobody to ask
    assert "cancelled" in sfctl(front.url, "queue", "cancel", ident, "--yes").output
    assert "nobody is waiting" in sfctl(front.url, "queue").output


@pytest.mark.parametrize(
    "args",
    [
        ("reservations", "set", "2,3", "--for", "2h"),
        ("reservations", "pause", "video-pipeline", "--for", "2h"),
        ("priorities", "set", "bench", "--default", "2", "--yes"),
    ],
    ids=lambda a: "-".join(a[:2]),
)
def test_a_weak_key_is_told_which_scope_it_needs(rig: Any, args: tuple[str, ...]) -> None:
    _, front = rig
    result = sfctl(front.url, *args, "--json")
    assert result.exit_code == 5
    doc = json.loads(result.output)
    assert doc["code"] == "needs_scope"
    assert doc["details"] == {"needed": "admin", "has": "inference"}
    assert "it needs scope 'admin' and has 'inference'" in doc["error"]


def test_a_wrong_key_is_not_called_weak(rig: Any) -> None:
    _, front = rig
    result = sfctl(front.url, "queue", "--json", key="unknown-key")
    assert result.exit_code == 5 and json.loads(result.output).get("code") != "needs_scope"


def _set(front: Front, *args: str) -> dict[str, Any]:
    result = sfctl(front.url, "reservations", *args, "--json", key=ADMIN)
    assert result.exit_code == 0, result.output
    return dict(json.loads(result.output))


def test_reserve_uses_the_servers_clock_and_can_be_repeated(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, front = rig
    # The CLI's clock stands still in the past (see `wide`); the end is still two hours away.
    args = ("set", "2,3", "--for", "2h", "--ref", "lend-3090")
    first = _set(front, *args)
    assert 7190 <= first["until_in_s"] <= 7200 and first["tenant"] == "owner"
    again = _set(front, *args)
    assert again["id"] == first["id"] and again["already"] is True
    assert "GPU 2,3 kept for owner" in sfctl(front.url, "reservations").output
    assert _set(front, "clear", "--ref", "lend-3090")["cleared"] == [first["id"]]
    assert _set(front, "clear", first["id"]) == {"cleared": [], "already_gone": [first["id"]]}


def test_the_lanes_own_key_keeps_them_off_one_pair_and_extends_it_in_place(rig: Any) -> None:
    fake, front = rig

    def general(*args: str) -> dict[str, Any]:
        result = sfctl(front.url, "reservations", *args, "--json")
        assert result.exit_code == 0, result.output
        return dict(json.loads(result.output))

    made = general("pause", "bench", "--gpus", "2,3", "--for", "2h", "--ref", "lend")
    assert made["devices"] == [2, 3] and made["enforced"] is True
    with pytest.raises(urllib.error.HTTPError):
        request = urllib.request.Request(
            fake.url + "/api/leases",
            data=b'{"devices": [2]}',
            headers={"Authorization": f"Bearer {GENERAL}", "X-SF-Client": "bench"},
        )
        urllib.request.urlopen(request, timeout=10)  # noqa: S310 - loopback
    assert _post(fake, {"devices": [3]}, key=OTHER, tenant="video-pipeline")["devices"] == [3]
    longer = general("extend", made["id"], "--for", "4h")
    assert longer["id"] == made["id"] and longer["until_in_s"] > 14000
    assert general("extend", made["id"], "--for", "10m")["until_in_s"] <= 600
    assert general("clear", "--ref", "lend")["cleared"] == [made["id"]]


def test_a_broker_that_only_watches_is_said_so() -> None:
    testing = pytest.importorskip("studioforge_tenant.testing")
    keys = {ADMIN: testing.FakeKey(id="k-admin", scope="admin")}
    with testing.FakeBroker(keys=keys, mode="observe") as fake:
        front = Front(fake.url)
        text = sfctl(front.url, "reservations", "pause", "bench", "--for", "1h", key=ADMIN).output
        front.close()
    assert "only watches for now; this has no effect yet" in text


def test_a_lost_reply_does_not_reserve_twice(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from studioforge_companion.client import ServerUnreachable, StudioForgeClient

    _, front = rig
    real: Callable[..., Any] = StudioForgeClient.request
    lost: list[int] = []

    async def lossy(self: Any, method: str, path: str, **kwargs: Any) -> Any:
        reply = await real(self, method, path, **kwargs)
        if method == "POST" and not lost:
            lost.append(1)
            raise ServerUnreachable("the reply was lost")
        return reply

    monkeypatch.setattr(StudioForgeClient, "request", lossy)
    _set(front, "pause", "bench", "--for", "1h")
    rows = json.loads(sfctl(front.url, "reservations", "--json").output)["overrides"]
    assert lost and len(rows) == 1


def test_a_retry_waits_for_the_first_answer(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from studioforge_companion.client import ApiError, ServerUnreachable, StudioForgeClient

    _, front = rig
    real: Callable[..., Any] = StudioForgeClient.request
    keys: list[str] = []

    async def slow(self: Any, method: str, path: str, **kwargs: Any) -> Any:
        if method != "POST":
            return await real(self, method, path, **kwargs)
        keys.append(kwargs["headers"]["Idempotency-Key"])
        if len(keys) == 1:
            await real(self, method, path, **kwargs)
            raise ServerUnreachable("timed out")
        if len(keys) == 2:
            raise ApiError("still being answered", code="idempotency_in_progress", status_code=409)
        return await real(self, method, path, **kwargs)

    monkeypatch.setattr(StudioForgeClient, "request", slow)
    assert _set(front, "pause", "bench", "--for", "1h")["id"].startswith("ov_")
    assert len(keys) == 3 and len(set(keys)) == 1


def test_status_does_not_wait_for_a_queue_that_hangs(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge_companion import broker

    _, front = rig
    answer = front.answer

    def hang(method: str, path: str, *rest: Any) -> tuple[int, bytes]:
        if path.endswith("/broker/v1/state"):
            threading.Event().wait(3)
        return answer(method, path, *rest)

    monkeypatch.setattr(front, "answer", hang)
    monkeypatch.setattr(broker, "STATUS_WAIT_S", 0.3)
    result = sfctl(front.url, "status")
    assert result.exit_code == 0
    assert borders(result.output) == borders(GOLDEN.read_text("utf-8"))


def test_a_pause_for_some_cards_is_never_widened_to_all(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that ignores the list of cards would pause the tenant everywhere."""
    _, front = rig
    answer = front.answer

    def deaf(method: str, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        if method == "POST":
            body = json.dumps(
                {k: v for k, v in json.loads(body).items() if k != "devices"}
            ).encode()
        return answer(method, path, body, headers)

    monkeypatch.setattr(front, "answer", deaf)
    args = ("reservations", "pause", "bench", "--gpus", "0,1", "--for", "1h", "--json")
    result = sfctl(front.url, *args, key=ADMIN)
    assert result.exit_code == 1
    assert json.loads(result.output)["code"] == "unsupported_by_server"
    assert "nothing is reserved" in sfctl(front.url, "reservations").output


def test_priorities_whoami_and_audit(rig: Any) -> None:
    _, front = rig
    assert "only if its program agreed" in sfctl(front.url, "priorities").output
    done = sfctl(front.url, "priorities", "set", "bench", "--default", "2", "-y", key=ADMIN)
    assert "bench: default 2 requested" in done.output
    typo = sfctl(front.url, "priorities", "set", "bnech", "--default", "2", "--json", key=ADMIN)
    assert json.loads(typo.output)["code"] == "tenant_not_found"
    assert "no: needs scope admin" in sfctl(front.url, "whoami").output
    assert "policy changed" in sfctl(front.url, "audit", key=ADMIN).output
    mine = sfctl(front.url, "audit", "--json")  # an inference key reads its own tenants' lines
    assert mine.exit_code == 0 and all(
        row.get("tenant") == "bench" and "actor" not in row
        for row in json.loads(mine.output)["entries"]
    )


@pytest.mark.parametrize(
    "args",
    [
        ("reservations", "set", "0,x", "--for", "2h"),
        ("reservations", "set", "0", "--for", "soon"),
        ("reservations", "set", "0", "--for", "0"),
        ("reservations", "set", "0", "--for", "2h", "--ref", "two words"),
        ("reservations", "clear"),
        ("reservations", "extend", "x", "--for", "1h"),
        ("reservations", "pause", "a b", "--for", "1h"),
        ("queue", "cancel", "../leases/x", "--yes"),
        ("priorities", "set", "a/b", "--default", "1"),
        ("priorities", "set", "bench"),
        ("queue", "mode", "off"),
    ],
)
def test_bad_arguments_are_refused_before_anything_is_sent(rig: Any, args: tuple[str, ...]) -> None:
    _, front = rig
    result = sfctl(front.url, *args, "--json", key=ADMIN)
    assert result.exit_code == 2 and json.loads(result.output)["code"] == "usage"
    assert front.seen == []


# -- sfctl queue why, rehearse, mode ---------------------------------------------------------

SCHEMAS = REPO_ROOT / "docs" / "contracts" / "broker" / "schemas"
COUNTERS = {
    "grants": 3,
    "queued": 1,
    "refusals": {"lease_outranked": 2},
    "notices": 1,
    "withdrawn": 0,
    "preemptions": {"higher_priority": 1},
    "drains": 0,
    "undrains": 0,
    "unloads": 0,
    "restores": 0,
    "expired": 0,
    "wait_s": {
        "interactive": {"longest": 0},
        "requested": {"le_10s": 1, "longest": 5},
        "background": {"le_300s": 2, "longest": 125},
    },
}
MODEL = {"what": "model", "tenant": "bench", "priority": 3, "devices": [0]}
#: Newest first, as the server sends them; each with what sfctl must say about it.
DECISIONS = [
    (
        {"kind": "grant", "rule": "turn", "tenant": "bench", "priority": 3,
         "devices": [2, 3], "waited_s": 120},
        "Background bench was given GPU 2,3 after waiting 2m00s (its turn).",
    ),
    (
        {"kind": "notice", "rule": "higher_priority", "tenant": "chat", "priority": 1,
         "by_priority": 1, "forced": True, "deadline_in_s": 90,
         "displaced": [{**MODEL, "what": "lease"}]},
        "Background lease of bench on GPU 0 told to leave within 1m30s: "
        "needed by interactive work.",
    ),
    (
        {"kind": "unload", "rule": "idle", "displaced": [MODEL], "comes_back": True},
        "Background model of bench on GPU 0 unloaded: it was idle and something needs the "
        "card; it comes back later.",
    ),
    (
        {"kind": "wait", "rule": "held", "tenant": "chat", "priority": 1,
         "codes": ["held", "host_memory"]},
        "Interactive chat waits: another holder has the card; the machine is short of memory.",
    ),
    (
        {"kind": "refuse", "rule": "lease_outranked", "tenant": "other", "priority": 2,
         "devices": [1]},
        "Another tenant's requested work was refused on GPU 1: "
        "the cards are held by higher-priority work.",
    ),
    (
        {"kind": "end", "rule": "preempted", "tenant": "bench", "devices": [0],
         "held_s": 3600, "because": "host_memory"},
        "Bench made way on GPU 0 after 1h00m: host memory is running low.",
    ),
    ({"kind": "switch", "rule": "enforce"}, "The broker started deciding."),
    (
        {"kind": "brand_new", "rule": "who_knows", "tenant": "bench"},
        "Brand_new (who_knows): bench.",
    ),
]  # fmt: skip


def _error(status: int, code: str) -> tuple[int, bytes]:
    error = {"message": code, "type": "error", "code": code}
    return status, json.dumps({"error": error}).encode()


class Switch(Front):
    """A server with the broker's explaining documents and its setting; the fake has neither."""

    def __init__(self, **state: Any) -> None:
        self.mode: str = state.get("mode", "observe")
        self.held_back: str | None = state.get("held_back")
        self.runs: bool = state.get("runs", True)  # False: broker.mode is off, or it stopped
        self.page: dict[str, Any] = {}
        self.evictions: list[dict[str, Any]] = []
        self.patches: list[dict[str, Any]] = []
        super().__init__()

    def answer(
        self, method: str, path: str, body: bytes, headers: dict[str, str]
    ) -> tuple[int, bytes]:
        self.seen.append(f"{method} {path}")
        headers = {name.lower(): value for name, value in headers.items()}
        admin = headers.get("authorization") == f"Bearer {ADMIN}"
        path = path.partition("?")[0]
        doc: dict[str, Any]
        if path == "/health":
            doc = {"status": "ok", "version": cli.__version__}
        elif path == "/api/capabilities":
            names = ["lease_vacate"]
            if self.runs:
                names += ["broker_v1"]
                names += ["lease_queue", "lease_preempt"] if self.mode == "enforce" else []
            doc = {"implemented": {"features": names}}
        elif path == "/api/config" and method == "GET":
            doc = {"config": {"broker": {"mode": self.mode if self.runs else "off"}}}
        elif path == "/api/config":
            if not admin:
                return _error(403, "permission_denied")
            self.patches.append(json.loads(body))
            if self.runs:
                self.mode, self.held_back = self.patches[-1]["broker.mode"], None
            doc = {
                "updated": ["broker.mode"],
                "restart_required": [] if self.runs else ["broker.mode"],
            }
        elif path == "/api/evictions":
            doc = {"evictions": self.evictions, "count": len(self.evictions)}
        elif path == "/api/broker/v1/decisions" and self.runs:
            doc = {
                "mode": self.mode,
                "held_back": self.held_back,
                "counters": COUNTERS,
                "decisions": [],
                "count": 0,
                "next_before": None,
                **self.page,
            }
        elif path == "/api/broker/v1/rehearsal" and self.runs:
            if not admin:
                return _error(403, "permission_denied")
            doc = {
                "mode": self.mode,
                "held_back": self.held_back,
                "would_decide": [DECISIONS[0][0]],
                "would_do": {"GrantLease": 1, "SomethingNew": 2},
                "protected_models": 1,
                "host_memory": {"level": "low", "commit_free_gib": 20.4, "available_gib": 30},
                "waiting": 2,
            }
        else:
            return 404, b'{"detail": "Not Found"}'
        return 200, json.dumps(doc).encode()


@pytest.fixture
def switch() -> Iterator[Switch]:
    server = Switch()
    yield server
    server.close()


def test_why_says_one_sentence_per_decision_newest_first(switch: Switch) -> None:
    rows = [
        {**line, "id": 100 - n, "at": 1_797_940_000.0 - n} for n, (line, _) in enumerate(DECISIONS)
    ]
    switch.page = {"decisions": rows, "count": len(rows)}
    result = sfctl(switch.url, "queue", "why", "--limit", "8")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    said = [line.split("  ", 1)[1] for line in lines if re.match(r"\d{4}-\d\d-\d\d ", line)]
    assert said == [sentence for _, sentence in DECISIONS]
    assert "since the server started: 3 grants, 1 preemption, 0 restores, 2 refusals" in lines[-1]
    assert "longest wait: interactive 0s, requested 5s, background 2m05s" in lines[-1]
    assert "WARNING" not in result.output
    assert "GET /api/broker/v1/decisions?limit=8" in switch.seen
    doc = json.loads(sfctl(switch.url, "queue", "why", "--json").output)
    assert doc["decisions"] == rows and doc["counters"] == COUNTERS


def test_why_warns_first_when_the_broker_is_held_back(switch: Switch) -> None:
    switch.held_back = "unclean_stop"
    output = sfctl(switch.url, "queue", "why").output
    assert output.startswith("WARNING: the broker is set to enforce and only watches: ")
    assert "did not end in good order" in output.splitlines()[0]
    assert "no decision to show" in output


def test_an_empty_page_below_admin_does_not_claim_there_is_nothing(switch: Switch) -> None:
    switch.page = {"next_before": 40}
    output = sfctl(switch.url, "queue", "why").output
    assert "none of the last 20 decisions is about your tenants" in output


def _evicted(model: str, ts: float, reason: str, **more: Any) -> dict[str, Any]:
    return {"ts": ts, "evicted": model, "evicted_by": None, "reason": reason, **more}


def test_why_model_joins_each_eviction_to_its_decision(switch: Switch) -> None:
    switch.evictions = [
        _evicted("example/chat-7b", 1_797_940_300.0, "broker", decision="dc_2"),
        _evicted("example/other", 1_797_940_200.0, "ttl"),
        _evicted("example/chat-7b", 1_797_940_100.0, "lease_preempted", decision="dc_1"),
        _evicted("example/chat-7b", 1_797_940_000.0, "plan", evicted_by="example/big"),
        _evicted("example/chat-7b", 1_797_939_000.0, "broker", decision="dc_gone"),
    ]
    unload = {"kind": "unload", "rule": "higher_priority", "ref": "dc_2", "forced": True}
    unload |= {"tenant": "chat", "priority": 1, "by_priority": 1}
    end = {"kind": "end", "rule": "preempted", "ref": "dc_1", "because": "host_memory"}
    end |= {"tenant": "bench", "priority": 3}
    switch.page = {"decisions": [unload, end], "saved": True}
    result = sfctl(switch.url, "queue", "why", "CHAT-7")
    assert result.exit_code == 0, result.output
    assert [line.split("  ", 1)[1] for line in result.output.splitlines()] == [
        "example/chat-7b was unloaded for interactive chat: needed by interactive work "
        "(rule higher_priority), forced.",
        "example/chat-7b was unloaded as the lease of background bench ended "
        "(rule preempted: host memory is running low), not forced.",
        "example/chat-7b was unloaded: another model's load needed the room (by example/big).",
        "example/chat-7b was unloaded: the broker unloaded it, and this key sees no decision "
        "about it.",
    ]
    assert "GET /api/broker/v1/decisions?limit=1000" in switch.seen
    doc = json.loads(sfctl(switch.url, "queue", "why", "chat-7b", "-n", "1", "--json").output)
    assert doc["model"] == "example/chat-7b"
    assert doc["evictions"] == [{**switch.evictions[0], "why": unload}]


def test_why_model_says_when_nothing_is_found_or_the_name_is_not_unique(switch: Switch) -> None:
    switch.evictions = [_evicted("example/a", 1.0, "ttl"), _evicted("example/ab", 2.0, "ttl")]
    none = sfctl(switch.url, "queue", "why", "missing")
    assert none.exit_code == 0, none.output
    assert "no eviction of missing found" in none.output
    several = sfctl(switch.url, "queue", "why", "example/", "--json")
    assert several.exit_code == 2
    assert "example/a, example/ab" in json.loads(several.output)["error"]
    exact = sfctl(switch.url, "queue", "why", "example/a")
    assert exact.output.count("was unloaded") == 1


def test_why_warns_when_the_state_is_not_saved(switch: Switch) -> None:
    switch.page = {"saved": False}
    for args in ((), ("some",)):
        output = sfctl(switch.url, "queue", "why", *args).output
        assert output.startswith("WARNING: the broker's state is not saved to disk")
    switch.page = {"saved": True}
    assert "WARNING" not in sfctl(switch.url, "queue", "why").output


def test_an_unused_stand_in_is_not_called_somebody_who_stopped_waiting() -> None:
    from studioforge_companion import broker

    line = {"kind": "expired", "rule": "stand_in_unused", "tenant": "bench"}
    said = "The place kept for a program was not used and is free again."
    assert broker.decision_sentence(line) == said


def test_rehearse_says_what_would_happen(switch: Switch) -> None:
    result = sfctl(switch.url, "queue", "rehearse", key=ADMIN)
    assert result.exit_code == 0, result.output
    assert "it would: give out a lease x 1, SomethingNew x 2" in result.output
    assert "would decide: Background bench was given GPU 2,3" in result.output
    assert "requests waiting: 2; models it would protect: 1" in result.output
    assert "host memory: low, 20 GiB of commit free; new background work" in result.output
    weak = sfctl(switch.url, "queue", "rehearse", "--json")
    assert weak.exit_code == 5 and json.loads(weak.output)["code"] == "needs_scope"
    assert not switch.patches


def test_mode_is_shown_with_the_brokers_features(switch: Switch) -> None:
    switch.mode = "enforce"
    doc = json.loads(sfctl(switch.url, "queue", "mode", "--json").output)
    assert doc == {
        "mode": "enforce",
        "held_back": None,
        "features": ["broker_v1", "lease_queue", "lease_preempt"],
    }
    switch.mode, switch.held_back = "observe", "rounds_failed"
    output = sfctl(switch.url, "queue", "mode").output
    assert "mode: observe (only watches" in output and "features: broker_v1" in output
    assert "WARNING" in output and "several times in a row" in output
    assert not switch.patches


def test_enforce_asks_first_and_observe_never_does(switch: Switch) -> None:
    asked = sfctl(switch.url, "queue", "mode", "enforce", key=ADMIN)
    assert asked.exit_code == 3 and "requires confirmation" in asked.output
    assert not switch.patches
    done = sfctl(switch.url, "queue", "mode", "enforce", "--yes", key=ADMIN)
    assert done.exit_code == 0, done.output
    assert "mode: enforce" in done.output and "no restart needed" in done.output
    stopped = sfctl(switch.url, "queue", "mode", "observe", "--json", key=ADMIN)
    assert stopped.exit_code == 0, stopped.output
    doc = json.loads(stopped.output)
    assert (doc["saved"], doc["mode"], doc["restart_required"]) == ("observe", "observe", False)
    assert switch.patches == [{"broker.mode": "enforce"}, {"broker.mode": "observe"}]


def test_a_broker_that_does_not_run_can_still_be_set(switch: Switch) -> None:
    """Off, or stopped after failing: it is in no feature list, but the setting can be saved."""
    switch.runs = False
    result = sfctl(switch.url, "queue", "mode", "observe", key=ADMIN)
    assert result.exit_code == 0, result.output
    assert "mode: unknown, the broker does not answer now" in result.output
    assert "restart needed" in result.output
    assert switch.patches == [{"broker.mode": "observe"}]


def test_changing_the_mode_needs_admin(switch: Switch) -> None:
    result = sfctl(switch.url, "queue", "mode", "observe", "--json")
    assert result.exit_code == 5
    assert json.loads(result.output)["code"] == "needs_scope"
    assert not switch.patches


@pytest.mark.parametrize("args", [("why",), ("rehearse",), ("mode",)], ids="-".join)
def test_an_older_broker_is_said_to_be_older(rig: Any, args: tuple[str, ...]) -> None:
    """The fake has the broker but none of these documents."""
    _, front = rig
    result = sfctl(front.url, "queue", *args, "--json", key=ADMIN)
    assert result.exit_code == 1, result.output
    assert json.loads(result.output)["code"] == "broker_unavailable"


def test_every_word_of_the_contract_and_the_panel_has_words_here() -> None:
    from studioforge_companion import broker

    from studioforge.gui import broker_view

    schema = json.loads((SCHEMAS / "decisions.schema.json").read_text("utf-8"))
    for kind in schema["$defs"]["line"]["properties"]["kind"]["enum"]:
        line = {"kind": kind, "rule": "x", "tenant": "bench"}
        assert not broker.decision_sentence(line).startswith(f"{kind.capitalize()} (x)"), kind
    assert set(broker_view.REFUSALS) <= set(broker._WHY) | set(broker._REFUSED)
    assert set(broker_view.REASONS) == set(broker._REASONS)
    assert set(broker_view.REQUEST_ENDS) == set(broker._REQUEST_ENDS)
    assert set(broker_view.ACTIONS) == set(broker._ACTIONS)
    assert set(broker_view._HELD_BACK) == set(broker._HELD_BACK)


# -- the plan (D116) ---------------------------------------------------------------------------


def _card(index: int, **more: Any) -> dict[str, Any]:
    quiet = {"class_key": "sm_120-32g", "status": "free", "free_gib": 31.0, "now": None}
    return {"index": index, **quiet, "outside": None, "bookings": [], "kept_off": [], **more}


PLAN = {
    "mode": "observe",
    "cards": [
        _card(0, bookings=[{"tenant": "video", "from_in_s": 3600, "until": 1, "until_in_s": 7200}]),
        _card(
            1,
            now={
                "tenant": "images",
                "holder": None,
                "priority": 2,
                "until_in_s": -60,
                "asked_to_leave": True,
                "move_to": [0],
            },
        ),
        _card(2, now={"tenant": "other", "priority": 3, "until_in_s": None}),
        _card(3, outside={"gib": 9.5}),
    ],
    "waiting": [],
    "host_memory": {
        "commit_free_gib": 90.0,
        "promised": [{"tenant": "video", "host_memory_gib": 85}],
    },
    "system_disk": {"free_gib": 12.0, "level": "low"},
    "model_disk": {"free_gib": None, "level": "unknown"},
}


class PlanFront(Front):
    def answer(self, method: str, path: str, body: bytes, headers: Any) -> tuple[int, bytes]:
        if path == "/api/broker/v1/plan":
            return 200, json.dumps(PLAN).encode()
        return super().answer(method, path, body, headers)


def test_the_plan_in_words() -> None:
    front = PlanFront(features=["broker_v1", "gpu_plan"])
    try:
        result = sfctl(front.url, "plan")
        document = json.loads(sfctl(front.url, "plan", "--json").output)
    finally:
        front.close()
    assert result.exit_code == 0, result.output
    zero, one, two, three = (
        x for x in borders(result.output).splitlines() if re.match(r"\| \d", x)
    )
    assert "booked for video from" in zero and "(1h00m)" in zero
    assert "images (class 2); asked to leave, may move to GPU 0" in one and "overdue by 1m" in one
    assert "not said" in two
    assert "9.5 GiB used by a program without a lease" in three
    assert "video uses up to 85 GiB" in result.output
    assert "server disk: 12.0 GiB free (low)" in result.output
    assert "model disk: unknown free" in result.output
    assert document == PLAN


def test_a_server_from_before_the_plan_is_told_apart() -> None:
    front = Front(features=["broker_v1"])
    try:
        result = sfctl(front.url, "plan")
    finally:
        front.close()
    assert result.exit_code == 1
    assert "no plan yet" in result.output


def test_a_repeat_with_other_wishes_is_another_booking(rig: Any) -> None:
    _, front = rig
    common = ("--count", "1", "--to", "bench", "--for", "2h", "--ref", "ep1")

    def book(*more: str) -> Any:
        command = ("reservations", "set", *common, *more, "--json")
        return json.loads(sfctl(front.url, *command, key=ADMIN).output)

    small = book("--class", "sm_86-24g")
    assert small["devices"] == [2]
    assert book("--class", "sm_86-24g")["already"] is True
    big = book("--class", "sm_120-32g")
    assert big["id"] != small["id"] and big["devices"] == [0]
    roomy = book("--min-free", "30", "--memory", "85")
    assert roomy["id"] not in (small["id"], big["id"]) and roomy["devices"] == [1]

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
    ],
)
def test_bad_arguments_are_refused_before_anything_is_sent(rig: Any, args: tuple[str, ...]) -> None:
    _, front = rig
    result = sfctl(front.url, *args, "--json", key=ADMIN)
    assert result.exit_code == 2 and json.loads(result.output)["code"] == "usage"
    assert front.seen == []

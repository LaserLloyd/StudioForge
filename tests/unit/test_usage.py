"""Per-key usage metering (D102): what is counted, what is left unknown, who may read it.

The rule under test throughout: tokens come from the engine or are marked
unknown, and metering never changes a response or fails a request.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from studioforge.core import usage as usage_module
from studioforge.core.usage import UpstreamCall, UsageRecorder
from studioforge.db import Database
from tests.unit.native_stub import StubChild, build_app, instance, record, sse

pytestmark = pytest.mark.usefixtures("restore_logging")

CHAT = "vendor/chat-Q4_K_M"
EMBED = "vendor/embed-Q8_0"
LOOPBACK = ("127.0.0.1", 50000)
LAN = ("192.168.1.50", 50000)

USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
TIMINGS = {"cache_n": 4, "prompt_n": 7, "predicted_n": 7}
MESSAGES = [{"role": "user", "content": "a very private sentence"}]


def reply(**extra: Any) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant"}}],
            **extra,
        },
    )


def frame(**body: Any) -> bytes:
    return f"data: {json.dumps(body)}\n\n".encode()


DELTA = frame(choices=[{"index": 0, "delta": {"content": "secret answer"}}])
FINAL_TIMED = frame(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], timings=TIMINGS)
USAGE_FRAME = frame(choices=[], usage=USAGE)
DONE = b"data: [DONE]\n\n"


@pytest.fixture()
def child(monkeypatch: pytest.MonkeyPatch) -> StubChild:
    return StubChild().install(monkeypatch)


@pytest.fixture()
def app(tmp_path: Path, child: StubChild) -> Any:
    records = [record(CHAT), record(EMBED, kind="embedding")]
    return build_app(tmp_path, records, [instance(CHAT), instance(EMBED)], child)


def chat_child(child: StubChild, make: Any) -> None:
    child.routes[("POST", "/v1/chat/completions")] = lambda _request: make()


def totals(client: TestClient, **params: Any) -> dict[str, Any]:
    response = client.get("/api/usage", params=params)
    assert response.status_code == 200, response.text
    return response.json()["totals"]


def client_for(app: Any, peer: tuple[str, int] = LOOPBACK) -> TestClient:
    return TestClient(app, client=peer)


def ask(client: TestClient, path: str = "/v1/chat/completions", **extra: Any) -> httpx.Response:
    body: dict[str, Any] = {"model": CHAT, "messages": MESSAGES, **extra}
    if path == "/v1/messages":
        body["max_tokens"] = 16
    if path == "/v1/responses":
        body = {"model": CHAT, "input": "a very private sentence", **extra}
    return client.post(path, json=body)


def expect(client: TestClient, **wanted: int) -> None:
    got = totals(client)
    assert {key: got[key] for key in wanted} == wanted


# --- what is counted ---------------------------------------------------------


@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/api/v0/chat/completions", "/v1/messages", "/v1/responses"]
)
def test_a_reply_with_usage_is_counted_on_every_chat_surface(
    app: Any, child: StubChild, path: str
) -> None:
    chat_child(child, lambda: reply(usage=USAGE))
    with client_for(app) as client:
        assert ask(client, path).status_code == 200
        expect(client, requests=1, prompt_tokens=11, completion_tokens=7, errors=0)
        expect(client, unknown_usage_requests=0, total_tokens=18)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
def test_a_streamed_reply_is_counted_on_every_chat_surface(
    app: Any, child: StubChild, path: str
) -> None:
    chat_child(child, lambda: sse(DELTA, FINAL_TIMED, USAGE_FRAME, DONE))
    with client_for(app) as client:
        assert ask(client, path, stream=True).status_code == 200
        expect(client, requests=1, prompt_tokens=11, completion_tokens=7)
        expect(client, unknown_usage_requests=0)


def test_a_stream_without_include_usage_is_counted_from_the_final_timings(
    app: Any, child: StubChild
) -> None:
    # The client did not ask for usage, so the engine sends none; its closing
    # frame still says what it processed (cached + fresh prompt tokens).
    chat_child(child, lambda: sse(DELTA, FINAL_TIMED, DONE))
    with client_for(app) as client:
        ask(client, stream=True)
        expect(client, prompt_tokens=11, completion_tokens=7, unknown_usage_requests=0)


def test_the_streamed_bytes_are_exactly_the_engines(app: Any, child: StubChild) -> None:
    chunks = (DELTA, DELTA[:10], DELTA[10:], FINAL_TIMED, DONE)
    chat_child(child, lambda: sse(*chunks))
    with client_for(app) as client:
        response = ask(client, stream=True)
    assert response.content == b"".join(chunks)


def test_a_usage_frame_split_across_chunks_is_still_read(app: Any, child: StubChild) -> None:
    whole = DELTA + USAGE_FRAME + DONE
    chat_child(child, lambda: sse(*(whole[i : i + 7] for i in range(0, len(whole), 7))))
    with client_for(app) as client:
        ask(client, stream=True)
        expect(client, prompt_tokens=11, completion_tokens=7)


def test_a_stream_that_ends_early_is_unknown_not_guessed(app: Any, child: StubChild) -> None:
    half = frame(choices=[{"index": 0, "delta": {"content": "x"}}], timings=TIMINGS)
    chat_child(child, lambda: sse(half, DONE))  # timings on a token, never a closing frame
    with client_for(app) as client:
        ask(client, stream=True)
        expect(client, requests=1, prompt_tokens=0, completion_tokens=0)
        expect(client, unknown_usage_requests=1, errors=0)


def test_a_reply_without_usage_is_unknown(app: Any, child: StubChild) -> None:
    chat_child(child, reply)
    with client_for(app) as client:
        ask(client)
        expect(client, requests=1, unknown_usage_requests=1, total_tokens=0)


def test_timings_without_the_cached_count_leave_the_prompt_unknown(
    app: Any, child: StubChild
) -> None:
    chat_child(child, lambda: reply(timings={"prompt_n": 7, "predicted_n": 5}))
    with client_for(app) as client:
        ask(client)
        expect(client, prompt_tokens=0, completion_tokens=5, unknown_usage_requests=1)


def test_embeddings_report_no_completion_tokens_and_are_not_unknown(
    app: Any, child: StubChild
) -> None:
    child.routes[("POST", "/v1/embeddings")] = lambda _r: httpx.Response(
        200, json={"data": [], "usage": {"prompt_tokens": 9, "total_tokens": 9}}
    )
    with client_for(app) as client:
        client.post("/v1/embeddings", json={"model": EMBED, "input": "x"})
        expect(client, prompt_tokens=9, completion_tokens=0, unknown_usage_requests=0)


@pytest.mark.parametrize("stream", [False, True])
def test_the_native_completion_route_is_counted(app: Any, child: StubChild, stream: bool) -> None:
    final = {"content": "", "stop": True, "tokens_evaluated": 5, "tokens_predicted": 3}
    child.routes[("POST", "/completion")] = lambda _r: (
        sse(frame(content="a", stop=False), frame(**final))
        if stream
        else httpx.Response(200, json=final)
    )
    with client_for(app) as client:
        response = client.post("/completion", json={"model": CHAT, "prompt": "p", "stream": stream})
        assert response.status_code == 200
        expect(client, requests=1, prompt_tokens=5, completion_tokens=3)


# --- errors --------------------------------------------------------------------


def test_refused_and_failed_requests_count_as_errors(app: Any, child: StubChild) -> None:
    chat_child(child, lambda: httpx.Response(500, json={"error": {"message": "boom"}}))
    with client_for(app) as client:
        assert ask(client).status_code >= 500
        assert client.post("/v1/chat/completions", json={"model": "nope"}).status_code == 404
        data = client.get("/api/usage", params={"group_by": "model"}).json()
    by_model = {row["model"]: row for row in data["rows"]}
    assert by_model[CHAT]["errors"] == 1 and by_model[CHAT]["unknown_usage_requests"] == 1
    # Never reached the engine: no tokens, and nothing unknown about that. The
    # name the client typed is not stored.
    assert by_model[""]["errors"] == 1 and by_model[""]["unknown_usage_requests"] == 0


def test_an_error_frame_inside_a_200_stream_is_an_error(app: Any, child: StubChild) -> None:
    chat_child(child, lambda: httpx.Response(500, json={"error": {"message": "boom"}}))
    with client_for(app) as client:
        assert ask(client, stream=True).status_code == 200
        expect(client, requests=1, errors=1)


def test_tokenizing_is_not_usage(app: Any) -> None:
    with client_for(app) as client:
        client.post("/tokenize", json={"model": CHAT, "content": "x"})
        expect(client, requests=0)


def test_a_database_that_cannot_be_written_does_not_reach_the_request(
    app: Any, child: StubChild, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_child(child, lambda: reply(usage=USAGE))

    def broken() -> Any:
        raise sqlite3.OperationalError("database is locked")

    with client_for(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(app.state.db, "transaction", broken)
            assert ask(client).status_code == 200
            expect(client, requests=0)  # the flush failed; the totals wait
        expect(client, requests=1, prompt_tokens=11)


def test_a_recorder_that_raises_does_not_fail_the_request(
    app: Any, child: StubChild, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_child(child, lambda: reply(usage=USAGE))

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("metering bug")

    monkeypatch.setattr(app.state.usage, "finish", boom)
    with client_for(app) as client:
        assert ask(client).status_code == 200


def test_turning_it_off_records_nothing(app: Any, child: StubChild) -> None:
    chat_child(child, lambda: reply(usage=USAGE))
    with client_for(app) as client:
        app.state.config.usage.enabled = False
        ask(client)
        expect(client, requests=0)


# --- keys, privacy and access ------------------------------------------------


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_usage_is_per_key_admin_only_and_holds_no_text_or_secret(
    app: Any, child: StubChild
) -> None:
    chat_child(child, lambda: reply(usage=USAGE))
    accounts = app.state.accounts
    key, token = accounts.create_key("laptop", "inference")
    admin = accounts.create_key("boss", "admin")[1]
    read = accounts.create_key("viewer", "read")[1]
    body = {"model": CHAT, "messages": MESSAGES}
    with client_for(app, LAN) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 401
        assert client.post("/v1/chat/completions", json=body, headers=bearer(token)).is_success
        for weak in (token, read):
            assert client.get("/api/usage", headers=bearer(weak)).status_code == 403
        data = client.get("/api/usage", headers=bearer(admin)).json()
        metrics = client.get("/metrics", headers=bearer(admin)).text
    assert [(r["key_id"], r["key_name"], r["requests"]) for r in data["rows"]] == [
        (f"key:{key.id}", "laptop", 1)
    ]
    assert f'studioforge_key_prompt_tokens_total{{key="key:{key.id}",name="laptop"}} 11' in metrics
    raw = sqlite3.connect(app.state.config.db_path)
    try:
        dumped = "\n".join(str(row) for row in raw.execute("SELECT * FROM usage_daily"))
    finally:
        raw.close()
    assert "private" not in dumped and token not in dumped and token not in metrics


def test_another_machine_cannot_read_usage_on_an_open_install(app: Any) -> None:
    with client_for(app, LAN) as client:
        response = client.get("/api/usage")
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "remote_admin_requires_credential"


# --- the query and retention ---------------------------------------------------


def make_recorder(tmp_path: Path, days: list[float], retention: int = 400) -> UsageRecorder:
    database = Database(tmp_path / "u.sqlite3")
    database.migrate()
    now = [days[0]]

    class Cfg:
        class usage:  # noqa: N801 - mirrors Config.usage
            enabled = True
            retention_days = retention

    recorder = UsageRecorder(database, Cfg, clock=lambda: now[0])
    for stamp in days:
        now[0] = stamp
        recorder.add("key:a", "a", "m", prompt=1, completion=2, error=False, unknown=False)
    recorder.flush()
    return recorder


DAY = 86400.0
NOON = 1_800_000_000.0 - (1_800_000_000.0 % DAY) + DAY / 2


def test_filters_and_grouping(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, [NOON - DAY, NOON])
    recorder.add("key:b", "b", "n", prompt=10, completion=0, error=True, unknown=False)
    recorder.flush()
    query = usage_module.query_usage
    database = recorder._db
    assert query(database, group_by="")["totals"]["requests"] == 3
    assert [r["key_name"] for r in query(database, group_by="key")["rows"]] == ["a", "b"]
    for key in ("a", "key:a"):
        assert query(database, key=key)["totals"]["requests"] == 2
    assert query(database, model="n")["totals"]["errors"] == 1
    rows = query(database, group_by="day")["rows"]
    assert len(rows) == 2 and rows[0]["day"] > rows[1]["day"]
    assert query(database, since=rows[0]["day"])["totals"]["requests"] == 2
    assert query(database, until=rows[1]["day"])["totals"]["requests"] == 1
    assert query(database, group_by="key", limit=1)["truncated"] is True


@pytest.mark.parametrize(
    "bad", [{"since": "yesterday"}, {"until": "2026-13-01"}, {"group_by": "key,secret"}]
)
def test_a_bad_filter_is_a_plain_400(app: Any, bad: dict[str, str]) -> None:
    names = {"since": "from", "until": "to"}
    with client_for(app) as client:
        response = client.get("/api/usage", params={names.get(k, k): v for k, v in bad.items()})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == names.get(next(iter(bad)), "group_by")


def test_old_days_are_deleted(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, [NOON - 9 * DAY, NOON - DAY, NOON], retention=2)
    assert len(usage_module.query_usage(recorder._db, group_by="day")["rows"]) == 2


def test_totals_survive_a_restart(tmp_path: Path) -> None:
    make_recorder(tmp_path, [NOON]).flush()
    recorder = make_recorder(tmp_path, [NOON])
    assert usage_module.query_usage(recorder._db)["totals"]["requests"] == 2


def test_shutdown_writes_what_was_pending(app: Any, child: StubChild) -> None:
    chat_child(child, lambda: reply(usage=USAGE))
    with client_for(app) as client:
        ask(client)
    reopened = Database(app.state.config.db_path)
    try:
        assert usage_module.query_usage(reopened)["totals"]["requests"] == 1
    finally:
        reopened.close()


def test_the_stream_tail_is_bounded() -> None:
    call = UpstreamCall()
    for _ in range(4000):
        call.chunk(b"data: " + b"x" * 1024 + b"\n\n")
    call.chunk(USAGE_FRAME)
    assert call._size <= usage_module.TAIL_BYTES + 2048
    assert call.tokens() == (11, 7)


class _Stalls(httpx.AsyncByteStream):
    """A child that sends one token and then thinks for a long time."""

    async def __aiter__(self) -> Any:
        yield DELTA
        await asyncio.sleep(30)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_a_client_that_hangs_up_mid_stream_is_counted_as_unknown(
    app: Any, child: StubChild, spec_version: str
) -> None:
    # Both ways an ASGI server reports it: an http.disconnect message (2.3) and
    # a send() that raises (2.4).
    chat_child(
        child,
        lambda: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Stalls()
        ),
    )
    body = json.dumps({"model": CHAT, "messages": MESSAGES, "stream": True}).encode()

    async def hang_up() -> None:
        first_chunk = asyncio.Event()
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive() -> dict[str, Any]:
            if messages:
                return messages.pop(0)
            await first_chunk.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk.set()
                if spec_version == "2.4":
                    raise OSError("connection lost")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"127.0.0.1:1234"), (b"content-type", b"application/json")],
            "client": LOOPBACK,
            "server": ("127.0.0.1", 1234),
            "state": {},
        }
        async with app.router.lifespan_context(app):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(hang_up())
    reopened = Database(app.state.config.db_path)
    try:
        got = usage_module.query_usage(reopened)["totals"]
    finally:
        reopened.close()
    assert (got["requests"], got["unknown_usage_requests"], got["errors"]) == (1, 1, 0)
    assert got["total_tokens"] == 0


def test_the_panel_table_names_keys_and_totals_them(app: Any, child: StubChild) -> None:
    from studioforge.gui.tabs.usage_panel import usage_table

    chat_child(child, lambda: reply(usage=USAGE))
    with client_for(app) as client:
        ask(client)
        data = usage_table(SimpleNamespace(api_state=app.state), "Today", "By key and model")
    assert [c["label"] for c in data["columns"]][:3] == ["Key", "Model", "Requests"]
    assert data["rows"][0]["key"] == "unauthenticated" and data["rows"][0]["model"] == CHAT
    assert data["summary"].startswith("1 requests, 0 errors, 11 prompt and 7 completion tokens")

"""What a client is told when a stream, or the client itself, goes wrong half-way.

Almost every test here failed before the fix it belongs to. The engine is a scripted
``httpx`` transport behind the real app, so the bytes and the moment they arrive
are exactly the ones named.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from studioforge.api import anthropic_routes, openai_routes, responses_routes
from studioforge.api.anthropic_routes import anthropic_stream, chat_to_anthropic, stop_reason
from studioforge.api.compat_stream import chat_events
from studioforge.api.responses_routes import chat_to_response, response_stream
from tests.unit.native_stub import StubChild, build_app, instance, record

pytestmark = pytest.mark.usefixtures("restore_logging")

CHAT = "vendor/chat-Q4_K_M"
MESSAGES = [{"role": "user", "content": "hi"}]
BODIES: dict[str, dict[str, Any]] = {
    "/v1/chat/completions": {"model": CHAT, "messages": MESSAGES},
    "/v1/completions": {"model": CHAT, "prompt": "hi"},
    "/v1/messages": {"model": CHAT, "messages": MESSAGES, "max_tokens": 16},
    "/v1/responses": {"model": CHAT, "input": "hi"},
    "/completion": {"model": CHAT, "prompt": "hi"},
}


def data(body: Any) -> bytes:
    return f"data: {json.dumps(body)}\n\n".encode()


def delta(finish: str | None = None, **fields: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


def call(index: int = 0, **function: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"index": index}
    if "id" in function:
        entry["id"] = function.pop("id")
    return delta(tool_calls=[{**entry, "function": function}])


HELLO = data(delta(content="Hello "))
WORLD = data(delta(content="world"))
STOP = data(delta("stop"))
DONE = b"data: [DONE]\n\n"

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


class Script(httpx.AsyncByteStream):
    """The body: chunks in order; an exception in the list is the engine dying there."""

    def __init__(self, *steps: bytes | Exception) -> None:
        self.steps = steps

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for step in self.steps:
            if isinstance(step, Exception):
                raise step
            yield step
            await asyncio.sleep(0)


def sse_reply(*steps: bytes | Exception) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Script(*steps))


DIED = httpx.RemoteProtocolError("peer closed connection")


@pytest.fixture()
def app(tmp_path: Path) -> Any:
    return build_app(
        tmp_path,
        [record(CHAT)],
        [instance(CHAT)],
        StubChild(),
        gateway={"stream_keepalive_interval_s": 0.05},
    )


async def exchange(
    app: Any,
    path: str,
    handler: Handler,
    *,
    leave: asyncio.Event | None = None,
    **body: Any,
) -> tuple[int, str]:
    """One request through the whole app; the client hangs up when ``leave`` is set."""
    sent: list[dict[str, Any]] = []
    finished = asyncio.Event()
    inbox = [
        {
            "type": "http.request",
            "body": json.dumps({**BODIES[path], **body}).encode(),
            "more_body": False,
        }
    ]

    async def receive() -> dict[str, Any]:
        if inbox:
            return inbox.pop(0)
        await (leave or finished).wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"127.0.0.1:1234"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 1234),
        "state": {},
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        app.state.client = client
        await asyncio.wait_for(app(scope, receive, send), timeout=10)
        await asyncio.sleep(0)
    finished.set()
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), 0)
    text = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, text.decode()


def events(text: str) -> list[dict[str, Any]]:
    """Every ``data:`` event, parsed the strict way an SDK parses it."""
    blocks = text.replace("\r\n", "\n").split("\n\n")
    lines = [line for block in blocks for line in block.split("\n") if line.startswith("data:")]
    return [json.loads(line[5:]) for line in lines if line != "data: [DONE]"]


def answers(*steps: bytes | Exception) -> Handler:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return sse_reply(*steps)

    return handler


# --- the client leaves -------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "stream"),
    [*((path, False) for path in BODIES), ("/completion", True)],
)
async def test_a_hang_up_stops_the_engine_before_it_has_answered(
    app: Any, path: str, stream: bool
) -> None:
    """The slot used to stay busy until the whole answer was generated for nobody."""
    leave, stopped = asyncio.Event(), asyncio.Event()
    busy: list[int] = []

    async def handler(_request: httpx.Request) -> httpx.Response:
        busy.append(app.state.supervisor.get(CHAT).active_requests)
        leave.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.set()
            raise
        return httpx.Response(200, json={})

    await exchange(app, path, handler, leave=leave, stream=stream)
    assert stopped.is_set()
    assert busy == [1], "a model that is asked for something must not read as idle"
    assert app.state.supervisor.get(CHAT).active_requests == 0
    row = next(iter(app.state.usage._totals.values()))
    assert row[:2] == [1, 0], "a client that leaves is not an error of the server"


async def test_a_reply_is_unchanged_for_a_client_that_stays(app: Any) -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    status, text = await exchange(app, "/v1/chat/completions", handler)
    assert status == 200
    assert json.loads(text) == {"choices": [{"message": {"content": "hi"}}]}


async def test_a_cancelled_stream_yields_nothing_more(app: Any) -> None:
    """It yielded ``[DONE]`` into the cancellation: one 'ignored GeneratorExit' per hang-up."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        app.state.client = client
        app.state.config.gateway.stream_keepalive_interval_s = 30.0
        stream = openai_routes._stream_upstream(app.state, record(CHAT), "http://x/v1", {}, 0.0)
        reading = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0.05)
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reading
        await stream.aclose()
    assert app.state.supervisor.get(CHAT).active_requests == 0


# --- the engine is slow, or goes wrong ---------------------------------------


async def test_keepalives_cover_the_wait_for_a_free_slot(app: Any) -> None:
    """llama-server sends its headers only once the request has a slot."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.3)
        return sse_reply(HELLO, STOP, DONE)

    _, text = await exchange(app, "/v1/chat/completions", handler, stream=True)
    assert text.startswith(": prefilling ")
    assert text.endswith(DONE.decode())


@pytest.mark.parametrize("ending", [(HELLO[:30], DIED), (HELLO[:30],), (DIED,), ()])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
async def test_a_cut_answer_is_an_error_and_never_a_complete_one(
    app: Any, path: str, ending: tuple[bytes | Exception, ...]
) -> None:
    """An engine that died inside a line left half a JSON object glued to our error
    frame: the openai SDK raised JSONDecodeError, and the two translated APIs said the
    answer was complete."""
    _, text = await exchange(app, path, answers(HELLO, *ending), stream=True)
    got = events(text)
    last = got[-1]
    if path == "/v1/chat/completions":
        assert last["error"]["code"] == "upstream_error"
        assert text.endswith(DONE.decode())
    elif path == "/v1/messages":
        assert last["type"] == "error"
        assert "message_stop" not in {e["type"] for e in got}
    else:
        assert [e["type"] for e in got[-2:]] == ["response.failed", "error"]
        assert got[-2]["response"]["status"] == "failed"
        assert got[-2]["response"]["error"]["message"] == last["message"]


async def test_the_native_stream_says_when_it_was_cut(app: Any) -> None:
    _, text = await exchange(app, "/completion", answers(HELLO, HELLO[:30], DIED), stream=True)
    got = events(text)
    assert got[0] == json.loads(HELLO[5:])
    assert "failed" in got[1]["error"]["message"]
    assert "[DONE]" not in text


async def test_native_bytes_that_are_not_events_pass_through(app: Any) -> None:
    _, text = await exchange(app, "/completion", answers(b'{"content"', b':"x"}'), stream=True)
    assert text == '{"content":"x"}'


async def test_an_answer_that_mentions_the_sentinel_is_not_cut_short(app: Any) -> None:
    said = data(delta(content="end with data: [DONE]"))
    whole = said + WORLD + STOP + DONE
    _, text = await exchange(
        app, "/v1/chat/completions", answers(said, WORLD, STOP, DONE), stream=True
    )
    assert text.encode() == whole


@pytest.mark.parametrize("size", [1, 7])
async def test_the_stream_is_the_engines_however_it_is_split(app: Any, size: int) -> None:
    whole = HELLO + data(delta(content="\u20ac")).replace(b"\n", b"\r\n") + STOP + DONE
    pieces = [whole[i : i + size] for i in range(0, len(whole), size)]
    _, text = await exchange(app, "/v1/chat/completions", answers(*pieces), stream=True)
    assert text.encode() == whole


async def test_a_last_event_without_its_newline_is_kept(app: Any) -> None:
    _, text = await exchange(
        app, "/v1/chat/completions", answers(HELLO, STOP.rstrip()), stream=True
    )
    assert text.encode() == HELLO + STOP + DONE


async def test_an_error_the_engine_streams_is_counted_as_one(app: Any) -> None:
    failed = data({"error": {"code": 500, "message": "boom", "type": "server_error"}})
    for path in ("/v1/chat/completions", "/completion"):
        await exchange(app, path, answers(HELLO, failed), stream=True)
    row = next(iter(app.state.usage._totals.values()))
    assert row[:2] == [2, 2]


async def test_a_truthy_stream_flag_reaches_the_engine_as_true(app: Any) -> None:
    """The engine reads ``"stream": 1`` as false and answers with one JSON object."""
    asked: list[Any] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["stream"])
        return sse_reply(HELLO, STOP, DONE)

    await exchange(app, "/v1/chat/completions", handler, stream=1)
    assert asked == [True]


# --- translation -------------------------------------------------------------


async def translate(*frames: Any, thinking: bool = False) -> tuple[list[Any], list[Any], list[str]]:
    """``(anthropic events, responses events, raw frames of both)`` for one stream."""

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield data(frame)
        yield DONE

    context = {"thinking": thinking}
    first = [f async for f in anthropic_stream(chat_events(upstream()), model="m", context=context)]
    second = [f async for f in response_stream(chat_events(upstream()), {}, model="m")]
    raw = [f.decode() for f in first + second]
    return events(b"".join(first).decode()), events(b"".join(second).decode()), raw


def tool_blocks(got: list[Any]) -> list[tuple[str, str]]:
    blocks: dict[int, list[str]] = {}
    for event in got:
        if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use":
            blocks[event["index"]] = [event["content_block"]["name"], ""]
        elif event.get("delta", {}).get("type") == "input_json_delta":
            blocks[event["index"]][1] += event["delta"]["partial_json"]
    return [(name, args) for name, args in blocks.values()]


def call_items(got: list[Any]) -> list[tuple[str, str, str]]:
    return [
        (item["name"], item["arguments"], item["status"])
        for item in got[-1]["response"]["output"]
        if item["type"] == "function_call"
    ]


async def test_a_tool_call_cut_by_the_token_limit_is_not_handed_over_to_run() -> None:
    """It ended with ``tool_use``, and the SDK's parsed input was ``{}``."""
    cut = '{"path": "/tm'
    anthropic, responses, _ = await translate(
        call(id="c1", name="remove", arguments=cut), delta("length")
    )
    assert anthropic[-2]["delta"]["stop_reason"] == "max_tokens"
    assert responses[-1]["type"] == "response.incomplete"
    assert call_items(responses) == [("remove", cut, "incomplete")]

    assert stop_reason("length", has_tool=True) == ("max_tokens", None)
    whole = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "tool_calls": [{"id": "c1", "function": {"name": "remove", "arguments": cut}}]
                },
            }
        ]
    }
    assert chat_to_anthropic(whole, model="m", context={})["stop_reason"] == "max_tokens"
    assert chat_to_response(whole, {}, model="m")["output"][0]["status"] == "incomplete"


async def test_a_tool_call_cut_by_a_failure_is_never_reported_finished() -> None:
    anthropic, responses, _ = await translate(
        call(id="c1", name="remove", arguments='{"path": "/tm'),
        {"error": {"message": "boom", "code": 500}},
    )
    assert "content_block_stop" not in {e["type"] for e in anthropic}
    assert "response.output_item.done" not in {e["type"] for e in responses}


async def test_a_tool_name_that_comes_after_its_id_is_kept() -> None:
    anthropic, responses, _ = await translate(
        call(id="c1", arguments='{"a"'), call(name="f", arguments=":"), call(arguments="1}"),
        delta("tool_calls"),
    )  # fmt: skip
    assert tool_blocks(anthropic) == [("f", '{"a":1}')]
    assert call_items(responses) == [("f", '{"a":1}', "completed")]
    assert responses[-1]["response"]["output"][0]["call_id"] == "c1"


async def test_text_inside_a_tool_call_does_not_lose_the_rest_of_it() -> None:
    anthropic, responses, _ = await translate(
        call(id="c1", name="f", arguments='{"a"'), delta(content="\n"), call(arguments=":1}"),
        delta("tool_calls"),
    )  # fmt: skip
    assert tool_blocks(anthropic) == [("f", '{"a":1}')]
    assert call_items(responses) == [("f", '{"a":1}', "completed")]
    texts = [
        e["delta"]["text"] for e in anthropic if e.get("delta", {}).get("type") == "text_delta"
    ]
    assert texts == ["\n"]


async def test_text_after_a_whole_tool_call_still_streams_at_once() -> None:
    async def upstream() -> AsyncIterator[bytes]:
        yield data(call(id="c1", name="f", arguments="{}"))
        yield data(delta(content="next"))
        await asyncio.sleep(30)

    stream = chat_events(upstream())
    kinds = [(await asyncio.wait_for(anext(stream), 5)).kind for _ in range(3)]
    await stream.aclose()  # type: ignore[attr-defined]
    assert kinds == ["tool_start", "tool_args", "text"]


async def test_an_error_that_is_only_a_string_is_still_an_error() -> None:
    anthropic, responses, _ = await translate(delta(content="a"), {"error": "boom"})
    assert (anthropic[-1]["type"], anthropic[-1]["error"]["message"]) == ("error", "boom")
    assert (responses[-1]["type"], responses[-1]["message"]) == ("error", "boom")


async def test_thinking_that_is_not_shown_still_keeps_the_connection_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(anthropic_routes, "PING_INTERVAL_S", 0.0)
    monkeypatch.setattr(responses_routes, "PING_INTERVAL_S", 0.0)
    _, _, raw = await translate(delta(reasoning_content="hm"), delta(content="ok"), delta("stop"))
    assert 'event: ping\ndata: {"type":"ping"}\n\n' in raw
    assert ": keep-alive\n\n" in raw


def test_reasoning_is_not_merged_into_a_reply_that_calls_a_tool() -> None:
    message: dict[str, Any] = {
        "content": None,
        "reasoning_content": "I should look it up",
        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}],
    }
    openai_routes._merge_reasoning({"choices": [{"message": message}]}, "m")
    assert message["content"] is None


def test_merged_reasoning_is_not_said_twice() -> None:
    reply = {"choices": [{"message": {"content": "", "reasoning_content": "hm"}}]}
    openai_routes._merge_reasoning(reply, "m")
    shown = chat_to_anthropic(reply, model="m", context={"thinking": True})
    assert [b["type"] for b in shown["content"]] == ["thinking"]
    hidden = chat_to_anthropic(reply, model="m", context={})
    assert hidden["content"] == [{"type": "text", "text": "hm"}]

"""The panel's "GPU queue" section: its words, its reads off the loop and its switch.

The documents come from a real broker core behind its real routes, on the pretend machine
of ``tests/unit/broker/core_server.py``. No GPU, no port, no browser.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nicegui import Client, ui
from nicegui.page import page

from studioforge.broker.api import BrokerApi, Call
from studioforge.broker.model import Caller, Clock
from studioforge.broker.policy import PolicyBook
from studioforge.broker.service import BrokerService
from studioforge.broker.store import BrokerStore
from studioforge.config import Config
from studioforge.gui import broker_view as bv
from studioforge.gui import tabs
from studioforge.gui.tabs import broker_panel
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.settings_form import restart_pending
from tests.unit.broker.core_server import World

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "contracts" / "broker" / "schemas"
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "bench", "labels": ["bench-*"], "priority_ceiling": 2},
        {"name": "chat-app", "labels": ["chat-*"], "priority_ceiling": 1},
    ],
}


def schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMAS / f"{name}.schema.json").read_text("utf-8"))


class Runtime:
    """What the panel uses of ``BrokerRuntime``, around a real broker."""

    def __init__(self, mode: str = "enforce") -> None:
        self.seconds = 1000.0
        self.world = World()
        store = BrokerStore(sqlite3.connect(":memory:", check_same_thread=False))
        store.create()
        wall = time.time() - 700

        def clock(at: float) -> Clock:
            return Clock(lambda: self.seconds, lambda: wall + self.seconds - 1000, start=at)

        self.service = BrokerService(PolicyBook(POLICY), clock, self.world, store)
        self.api = BrokerApi(self.service, mode=mode, rehearse=self.rehearse)
        self.mode = mode
        self.held_back: str | None = None
        self.stopped_because: str | None = None
        self.switched: list[str] = []
        self.tick()

    @property
    def deciding(self) -> bool:
        return self.mode == "enforce"

    def tick(self, later: float = 0.0) -> None:
        self.seconds += later
        self.service.tick(self.world.reading())

    async def switch(self, mode: str, *, sure: bool = True) -> None:
        self.switched.append(mode)
        self.mode, self.held_back = mode, None

    def rehearse(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "held_back": None,
            "would_decide": [{"kind": "restore", "rule": "card_free", "devices": [1]}],
            "would_do": {"RestoreResident": 1},
            "protected_models": 2,
            "host_memory": {"level": "ok", "commit_free_gib": 100.0, "available_gib": 80.0},
            "waiting": 0,
        }

    def ask_for(self, label: str, devices: list[int], priority: int) -> None:
        body = {
            "devices": devices,
            "holder": label,
            "priority": priority,
            "queue": True,
            "client_capabilities": ["preempt_notice"],
        }
        caller = Caller("key:k1", "inference", label=label)
        reply = self.api.handle(Call("POST", "/api/leases", caller, body=body))
        assert reply.status < 300, reply.body


@pytest.fixture
def busy() -> Runtime:
    """A background run on all four cards, and a person asking for one of them."""
    runtime = Runtime()
    runtime.ask_for("bench-secret-run", [0, 1, 2, 3], 3)
    runtime.tick(600)
    runtime.ask_for("chat-window", [0], 1)
    runtime.tick(1)
    return runtime


# -- the words ---------------------------------------------------------------------------------


def test_every_blocked_by_code_of_the_contract_has_words() -> None:
    codes = schema("common")["$defs"]["blocked_by"]["properties"]["code"]["enum"]
    assert set(codes) == set(bv.BLOCKED_BY)
    for code in codes:
        said = bv.blocked_by_text({"code": code})
        assert said == bv.BLOCKED_BY[code] and "_" not in said


def test_every_reason_and_action_has_words() -> None:
    assert set(schema("common")["$defs"]["reason_code"]["enum"]) <= set(bv.REASONS)
    from typing import get_args

    from studioforge.broker.model import Effect

    assert {effect.__name__ for effect in get_args(Effect)} == set(bv.ACTIONS)


def test_a_blocked_by_entry_says_where_who_and_until_when() -> None:
    now = time.time()
    said = bv.blocked_by_text(
        {"code": "held", "devices": [0, 1], "tenant": "bench", "priority": 3, "until": now}, now
    )
    assert said == (
        f"another holder has the card (cards 0 and 1, background bench) until "
        f"{bv.clock_text(now, now)}"
    )


MODEL = {"what": "model", "tenant": "translator", "priority": 3, "devices": [0]}
LEASE = {"what": "lease", "tenant": "bench", "priority": 3, "devices": [0, 1]}
WHO = {"tenant": "bench", "priority": 3, "devices": [0]}

DECISIONS: list[tuple[dict[str, Any], str]] = [
    (
        {"kind": "grant", "rule": "in_order", "waited_s": 90, **WHO},
        "Background bench was given card 0 after waiting 1m 30s",
    ),
    ({"kind": "grant", "rule": "lease_book", **WHO}, "bench took card 0 without the queue"),
    ({"kind": "grant", "rule": "turn", **WHO}, "(its turn)"),
    ({"kind": "grant_failed", "rule": "lease_book", **WHO}, "could not be given card 0"),
    ({"kind": "queue", "rule": "asked", **WHO}, "Background bench joined the queue"),
    ({"kind": "queue", "rule": "stand_in", **WHO}, "a place is kept for it"),
    ({"kind": "ready", "rule": "stand_in", **WHO}, "Card 0 held for background bench"),
    (
        {"kind": "wait", "rule": "held", "codes": ["held", "host_memory"], **WHO},
        "waits: another holder has the card; not enough free host memory",
    ),
    (
        {"kind": "refuse", "rule": "queued_ahead", **WHO},
        "was refused on card 0: an earlier request goes first",
    ),
    (
        {
            "kind": "notice",
            "rule": "higher_priority",
            "forced": True,
            "by_priority": 1,
            "deadline_in_s": 45,
            "displaced": [LEASE],
        },
        "Background lease of bench on cards 0 and 1 told to leave within 45s: needed by "
        "interactive work",
    ),
    (
        {"kind": "notice", "rule": "term_ended", "forced": False, "displaced": [LEASE]},
        "asked to hand over: its longest hold is over",
    ),
    ({"kind": "withdraw", "rule": "higher_priority", "displaced": [LEASE]}, "may stay"),
    (
        {"kind": "drain", "rule": "higher_priority", "by_priority": 1, "displaced": [MODEL]},
        "Background model of translator on card 0 asked to finish: needed by interactive work",
    ),
    ({"kind": "undrain", "rule": "not_needed", "displaced": [MODEL]}, "may stay: no longer"),
    (
        {"kind": "unload", "rule": "idle", "comes_back": True, "displaced": [MODEL]},
        "unloaded: it was idle and something needs the card; it comes back later",
    ),
    (
        {"kind": "restore", "rule": "card_free", "priority": 3, "devices": [0]},
        "The background model moved earlier is loaded again on card 0",
    ),
    ({"kind": "end", "rule": "released", "held_s": 3700, **WHO}, "gave back card 0 after 1h 01m"),
    ({"kind": "end", "rule": "yielded", **WHO}, "early and queued again"),
    (
        {"kind": "end", "rule": "preempted", "because": "owner_override", **WHO},
        "made way on card 0: the owner's override",
    ),
    ({"kind": "end", "rule": "ttl_expired", **WHO}, "stopped renewing"),
    ({"kind": "end", "rule": "holder_gone", **WHO}, "program is gone"),
    ({"kind": "end", "rule": "claim_missed", **WHO}, "did not pick up card 0"),
    ({"kind": "end", "rule": "grant_failed", **WHO}, "was undone"),
    ({"kind": "cancelled", "rule": "request_cancelled", **WHO}, "request was cancelled"),
    ({"kind": "cancelled", "rule": "key_revoked", **WHO}, "cancelled: its key was revoked"),
    ({"kind": "expired", "rule": "request_expired", **WHO}, "stopped waiting: no card in time"),
    (
        {"kind": "expired", "rule": "stand_in_unused", **WHO},
        "the place kept for a program was not used and is free again",
    ),
    ({"kind": "failed", "rule": "broker_disabled", **WHO}, "failed: the broker was switched off"),
    ({"kind": "switch", "rule": "enforce"}, "The broker started deciding"),
    ({"kind": "switch", "rule": "observe"}, "The broker went back to only watching"),
]


@pytest.mark.parametrize(("line", "said"), DECISIONS)
def test_a_decision_reads_as_a_sentence(line: dict[str, Any], said: str) -> None:
    assert said.lower() in bv.decision_text(line).lower()


def test_the_cases_above_cover_every_kind_of_the_contract() -> None:
    kinds = schema("decisions")["$defs"]["line"]["properties"]["kind"]["enum"]
    assert {line["kind"] for line, _ in DECISIONS} == set(kinds)


def test_a_decision_has_its_time_and_a_date_when_it_is_older() -> None:
    now = time.time()
    line = {"kind": "switch", "rule": "enforce", "at": now}
    assert bv.decision_text(line, now).startswith(time.strftime("%H:%M ", time.localtime(now)))
    assert bv.decision_text(line, now + 3 * 86400).startswith(
        time.strftime("%d %b %H:%M ", time.localtime(now))
    )


def test_what_is_unknown_is_shown_as_it_is() -> None:
    assert bv.blocked_by_text({"code": "new_code"}) == "new_code"
    said = bv.decision_text({"kind": "levitate", "rule": "why_not", **WHO})
    assert said == "Levitate (why_not): background bench on card 0"
    assert "odd_rule" in bv.decision_text({"kind": "end", "rule": "odd_rule", **WHO})
    assert bv.decision_text({"kind": "queue", "rule": "asked", "priority": 7}).startswith("Class 7")
    assert bv.header("paused", "new_reason", None).text == "Mode: paused"
    assert "new_reason" in bv.header("observe", "new_reason", None).warning
    assert "new_state" in bv.card_rows({"devices": [{"index": 0, "status": "new_state"}]})[0].title
    assert "New: 1" not in bv.not_ready_line({"ready": False, "not_ready_reason": "new"})
    assert bv.rehearsal_lines({"would_do": {"NewThing": 2}})[0] == "It would: NewThing × 2"


def test_an_empty_state_says_so() -> None:
    assert bv.card_rows({}) == []
    assert bv.queue_rows({}) == []
    assert bv.preemption_rows({}) == []
    assert bv.not_ready_line({}) == ""
    assert bv.host_memory_line(None) == ("Host memory: unknown", False)
    assert bv.counters_line(None) == (
        "Since the server started: 0 grants, 0 preemptions, 0 restores, 0 refusals · longest "
        "wait: interactive 0s, requested 0s, background 0s"
    )
    assert bv.rehearsal_lines({})[0] == "It would change nothing right now."


def test_the_header_says_what_it_does_and_what_to_do() -> None:
    deciding = bv.header("enforce", None, None)
    assert deciding.text == "Decides: lower priorities give way to higher ones"
    assert deciding.deciding and not deciding.warning
    watching = bv.header("observe", None, None)
    assert watching.text == "Only watches: nothing is changed"
    assert not watching.deciding and watching.can_turn_on
    for reason in ("unclean_stop", "damaged_database", "rounds_failed", "switched_off"):
        held = bv.header("observe", reason, None)
        assert bv.SWITCH_LABEL in held.warning and reason not in held.warning
    stopped = bv.header("observe", "rounds_failed", "OperationalError")
    assert stopped.text.startswith("Stopped:") and "OperationalError" in stopped.text
    assert "Restart the server" in stopped.warning and not stopped.can_turn_on
    assert "stopped answering" in bv.header("observe", None, "hangs").text


def test_saving_the_mode_says_whether_it_took() -> None:
    assert bv.mode_saved_note("enforce", "enforce")[1] == "positive"
    assert bv.mode_saved_note("enforce", "observe")[1] == "warning"
    assert bv.mode_saved_note("observe", "observe")[1] == "positive"


def test_a_card_shows_what_holds_it_and_hides_model_ids() -> None:
    now = time.time()
    state = {
        "generated_at": now,
        "devices": [
            {
                "index": 0,
                "status": "leased",
                "total_gib": 32,
                "free_gib": 2.04,
                "lease_ids": ["L1"],
                "occupied": {"gib": 3.0, "since": now, "processes": ["private.exe"]},
                "set_aside_for": "rq_1",
                "reserved_by_override": "ov_1",
            },
            {"index": 1, "status": "unknown"},
            {"index": 2, "status": "free"},
        ],
        "leases": [
            {
                "id": "L1",
                "tenant": "bench",
                "priority": 3,
                "kind": "benchmark",
                "acquire_time": now,
                "phase": "preempting",
                "holder": "private-holder",
                "job_id": "private-job",
            }
        ],
        "requests": [{"id": "rq_1", "tenant": "chat-app", "priority": 1}],
        "overrides": [{"id": "ov_1", "tenant": "owner", "until": now}],
        "residents": [
            {
                "tenant": "translator",
                "priority": 2,
                "devices": [0],
                "busy": False,
                "idle_s": 65,
                "pinned": True,
                "model_id": "private/model",
            }
        ],
    }
    first, unknown, free = bv.card_rows(state)
    at = bv.clock_text(now, now)
    assert first.title == "Card 0 · leased · 2.0 of 32 GiB free"
    assert first.lines == [
        f"Lease: background bench · benchmark · since {at} · asked to leave",
        "Model: requested translator · idle 1m 05s · pinned",
        f"In use by a program outside the broker: 3.0 GiB · since {at}",
        "Set aside for interactive chat-app, waiting in the queue",
        f"Reserved for owner until {at}",
    ]
    assert "private" not in repr(bv.card_rows(state))
    assert "private/model" in bv.card_rows(state, show_models=True)[0].lines[1]
    assert unknown.warn and free.lines == ["Nothing holds it"]


def test_preemptions_say_who_goes_and_when() -> None:
    state = {
        "leases": [
            {
                "tenant": "bench",
                "priority": 3,
                "devices": [0],
                "preemption": {
                    "devices": [0],
                    "reason_code": "term_ended",
                    "at_deadline": "asked",
                    "deadline_in_s": 0,
                    "delivered": False,
                },
            }
        ],
        "residents": [
            {"tenant": "x", "priority": 3, "devices": [1], "evict_deadline_in_s": 20},
        ],
    }
    lease, model = bv.preemption_rows(state)
    assert lease == (
        "Background bench on card 0 is asked to hand over: its longest hold is over and "
        "others are waiting. Nothing is taken if it stays · it has not seen this yet"
    )
    assert model == "Background x model on card 1 is finishing: unloaded in 20s at the latest"


# -- against a real broker ---------------------------------------------------------------------


def test_the_documents_of_a_real_broker_read_well(busy: Runtime) -> None:
    state, decisions = broker_panel.read_documents(busy)
    [waiting] = bv.queue_rows(state)
    assert waiting.startswith("1. interactive chat-app · making room · since ")
    assert "why: another holder has the card" in waiting
    [going] = bv.preemption_rows(state)
    assert going.startswith("Background bench on cards 0, 1, 2 and 3 has to go in ")
    assert "needed by interactive work" in going
    said = [bv.decision_text(row, state["generated_at"]) for row in decisions["decisions"]]
    assert any("told to leave within" in line for line in said)
    assert any("Background bench was given cards 0, 1, 2 and 3" in line for line in said)
    assert "1 grant," in bv.counters_line(decisions["counters"])
    shown = repr([said, waiting, going, bv.card_rows(state, show_models=True)])
    assert "secret" not in shown and "k1" not in shown


def test_reading_gives_up_on_a_lock_that_is_taken(
    busy: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(broker_panel, "LOCK_WAIT_S", 0.05)
    held, let_go = threading.Event(), threading.Event()

    def hold() -> None:
        with busy.service.changed:
            held.set()
            let_go.wait(5)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert held.wait(5)
    try:
        with pytest.raises(broker_panel.BrokerBusy):
            broker_panel.read_documents(busy)
        with pytest.raises(broker_panel.BrokerBusy):
            broker_panel.read_rehearsal(busy)
    finally:
        let_go.set()
        thread.join(5)
    assert broker_panel.read_documents(busy)[0]["mode"] == "enforce"


async def test_the_page_does_not_wait_for_a_broker_that_hangs() -> None:
    release = threading.Event()
    began = time.monotonic()
    try:
        with pytest.raises(broker_panel.BrokerBusy):
            await broker_panel.in_worker(lambda: release.wait(10), 0.1)
        assert time.monotonic() - began < 5
    finally:
        release.set()


# -- the switch --------------------------------------------------------------------------------


@pytest.fixture
def ctx(tmp_path: Path) -> tabs.GuiContext:
    config = Config(data_dir=tmp_path / "data")
    config.models.dir = tmp_path / "models"
    config.models.dir.mkdir(parents=True, exist_ok=True)
    config.ensure_dirs()
    config.broker.mode = "observe"
    return tabs.GuiContext(config=config, api_state=SimpleNamespace(config=config, broker=None))


async def test_the_switch_saves_broker_mode_and_switches_live(ctx: tabs.GuiContext) -> None:
    runtime = ctx.api_state.broker = Runtime("observe")
    said = await broker_panel.set_mode(ctx, "enforce")
    assert said == ("The broker decides from now on.", "positive")
    assert runtime.switched == ["enforce"] and ctx.config.broker.mode == "enforce"
    assert "enforce" in ctx.config.config_path.read_text("utf-8")
    await broker_panel.set_mode(ctx, "observe")
    # The way out goes first, before the save, and once more after it.
    assert runtime.switched == ["enforce", "observe", "observe"]
    assert ctx.config.broker.mode == "observe"


async def test_a_mode_that_cannot_be_saved_still_stops_the_broker(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = ctx.api_state.broker = Runtime("enforce")

    async def full_disk(*_: Any) -> None:
        raise OSError("disk full")

    errors: list[str] = []
    monkeypatch.setattr(broker_panel, "apply_config_updates", full_disk)
    monkeypatch.setattr(broker_panel, "notify_error", lambda exc, what="": errors.append(what))
    said = await broker_panel.set_mode(ctx, "observe")
    assert said is not None and said[1] == "warning" and runtime.switched == ["observe"]
    # Only the way back to watching goes round a failed save.
    assert await broker_panel.set_mode(ctx, "enforce") is None
    assert runtime.switched == ["observe"] and errors == ["save broker.mode"] * 2


async def test_a_viewer_who_may_not_change_the_box_cannot_switch(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = ctx.api_state.broker = Runtime("enforce")
    monkeypatch.setattr(tabs, "viewer_host", lambda: "192.168.1.50")
    monkeypatch.setattr(broker_panel, "notify_error", lambda *_, **__: None)
    assert await broker_panel.set_mode(ctx, "observe") is None
    assert runtime.switched == []


# -- the section, built without a browser ------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    async def visible() -> bool:
        return True

    monkeypatch.setattr(broker_panel, "_window_visible", visible)
    made = Client(page("/broker-test"), request=None)
    yield made
    made.delete()


def texts(client: Client, kind: type = ui.label) -> list[str]:
    return [e.text for e in client.elements.values() if isinstance(e, kind) and e.visible]


async def refresh_of(client: Client) -> None:
    [timer, *_] = [e for e in client.elements.values() if isinstance(e, ui.timer)]
    with timer.parent_slot:
        await timer.callback()


def test_a_server_without_a_broker_has_no_section(ctx: tabs.GuiContext, client: Client) -> None:
    with client:
        broker_panel.render(ctx)
    assert texts(client) == []


async def test_the_section_draws_header_queue_and_decisions(
    ctx: tabs.GuiContext, client: Client, busy: Runtime
) -> None:
    ctx.api_state.broker = busy
    with client:
        broker_panel.render(ctx)
    assert "Decides: lower priorities give way to higher ones" in texts(client)
    assert "What would it do now?" not in texts(client, ui.button)
    await refresh_of(client)
    said = "\n".join(texts(client))
    for part in ("Card 0 ·", "Making way", "Queue", "interactive chat-app", "Last decisions"):
        assert part in said, part
    assert "Nobody is waiting." not in said


async def test_a_busy_broker_leaves_a_notice_and_the_switch(
    ctx: tabs.GuiContext, client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = ctx.api_state.broker = Runtime("observe")
    runtime.held_back = "unclean_stop"
    with client:
        broker_panel.render(ctx)

    def stuck(_runtime: Any) -> None:
        raise broker_panel.BrokerBusy("no answer in time")

    monkeypatch.setattr(broker_panel, "read_documents", stuck)
    await refresh_of(client)
    said = "\n".join(texts(client))
    assert "no answer in time" in said and "did not end in good order" in said
    [switch] = [e for e in client.elements.values() if isinstance(e, ui.switch)]
    assert switch.enabled and switch.value is False
    assert bv.WATCH_LABEL in texts(client, ui.button)
    assert "What would it do now?" in texts(client, ui.button)


async def test_flipping_the_switch_asks_first(ctx: tabs.GuiContext, client: Client) -> None:
    runtime = ctx.api_state.broker = Runtime("observe")
    with client:
        broker_panel.render(ctx)
        [switch] = [e for e in client.elements.values() if isinstance(e, ui.switch)]
        switch.set_value(True)
    assert switch.value is False and runtime.switched == []
    assert bv.CONFIRM_ON in texts(client)
    assert "Let it decide" in texts(client, ui.button)


def test_a_section_on_a_page_that_is_not_shown_is_not_read(client: Client) -> None:
    with client, ui.tab_panels(value="one") as panels:
        with ui.tab_panel("one"):
            first = ui.label("a")
        with ui.tab_panel("two"):
            second = ui.label("b")
    assert broker_panel.on_screen(first) and not broker_panel.on_screen(second)
    panels.set_value("two")
    assert broker_panel.on_screen(second) and not broker_panel.on_screen(first)


def test_a_section_in_a_hidden_tab_of_the_shell_is_not_read(client: Client) -> None:
    with client, n.Tag("div", cls="sf-tab", hidden=True) as box:
        inside = ui.label("a")
    assert not broker_panel.on_screen(inside)
    box.attr("hidden", False)
    assert broker_panel.on_screen(inside)


def test_a_live_switch_of_the_broker_asks_for_no_restart(ctx: tabs.GuiContext) -> None:
    ctx.boot_values = ctx.config.to_yaml_dict()
    ctx.config.broker.mode = "enforce"
    ctx.config.save()
    assert restart_pending(ctx) == ["broker.mode"], "no broker runs, so it starts with the server"
    ctx.api_state.broker = Runtime("enforce")
    assert restart_pending(ctx) == []
    ctx.config.broker.mode = "off"
    ctx.config.save()
    assert restart_pending(ctx) == ["broker.mode"], "off needs a restart"


async def test_the_status_tab_warns_when_the_lease_table_cannot_be_read(
    ctx: tabs.GuiContext, client: Client
) -> None:
    """With the broker off too: the lease book says it, not the broker."""
    from studioforge.core.leases import LeaseBook
    from studioforge.gui.tabs import lease_table_panel

    book = LeaseBook()
    ctx.api_state.manager = SimpleNamespace(leases=book)
    with client:
        lease_table_panel.render(ctx)
        [card] = [e for e in client.elements.values() if isinstance(e, ui.card)]
        assert not card.visible
        book.readable = False
        timer = [e for e in client.elements.values() if isinstance(e, ui.timer)][0]
        timer.callback()
    assert card.visible and lease_table_panel.WORDS["unreadable"] in texts(client)
    assert "Declare it empty" in texts(client, ui.button)
    book.declare_empty()
    timer.callback()
    assert lease_table_panel.WORDS["declared_empty"] in texts(client)
    assert "Declare it empty" not in texts(client, ui.button)

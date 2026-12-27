"""The four-tab panel: registry, redirects, the Settings sections, the Models page and Test Chat.

Pure derivations (``gui/nav.py``, ``gui/models_view.py``, ``gui/status_view.py``) are tested
directly. The pages are tested through ``TestClient`` against the real NiceGUI build, the way
``test_panel_ia.py`` does it: a page that crashes becomes an error card with a 200, so the
assertions look at the text. Nothing here starts a process, binds a port or loads a model.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nicegui import ui

from studioforge.config import Config
from studioforge.errors import StudioForgeError
from studioforge.gui import models_view as mv
from studioforge.gui import nav, tabs
from studioforge.gui import state as st
from studioforge.gui import status_view as sv
from studioforge.gui.app import TAB_NAMES, create_gui_app
from studioforge.types import GB, GpuInfo, InstanceInfo, LoadPlan
from tests.unit.test_gui import _FakeState, make_record

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config(tmp_path: Path) -> Config:
    cfg = Config(data_dir=tmp_path / "data")
    cfg.models.dir = tmp_path / "models"
    cfg.models.dir.mkdir(parents=True, exist_ok=True)
    cfg.ensure_dirs()
    return cfg


def fetch(config: Config, state: Any, path: str = "/", *, follow: bool = True) -> Any:
    with TestClient(create_gui_app(config, api_state=state)) as client:
        return client.get(path, follow_redirects=follow)


def tab_labels(text: str) -> list[str]:
    """The names of the top tabs in the rendered element tree, in order."""
    return re.findall(
        r'"tag":"a","text":"","class":\["ui-tab"\],"props":\{[^}]*"data-tab":"([^"]+)"', text
    )


# The names the 2.0.x panel accepted: eleven sections and the seven tabs of 2.0 (plus aliases).
OLD_SECTIONS = (
    "Overview",
    "Models",
    "Serving",
    "Engines",
    "Placement",
    "Integrations",
    "Users & Keys",
    "Updates",
    "Logs & Metrics",
    "Diagnostics",
    "Advanced",
)
OLD_TABS = ("dashboard", "setup", "models", "model", "download", "downloads", "chat")
OLD_TABS += ("server", "settings", "logs", "log")


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


def test_the_registry_has_exactly_four_top_level_tabs_in_order() -> None:
    assert nav.TOP_TABS == ("Status", "Models", "Test chat", "Settings")
    assert TAB_NAMES == nav.TOP_TABS
    assert len(set(nav.TOP_TABS)) == 4


def test_the_rendered_top_line_is_those_four_and_nothing_else(config: Config) -> None:
    for path in ("/", "/?section=Models", "/?section=Test%20chat"):
        assert tab_labels(fetch(config, _FakeState(config), path).text) == list(nav.TOP_TABS), path


def test_the_settings_sections_hold_everything_the_old_pages_did() -> None:
    labels = [section.label for section in nav.SETTINGS_SECTIONS]
    assert labels == [
        "Connect apps",
        "Network and access",
        "Accounts and keys",
        "Models and memory",
        "Graphics cards",
        "Engines",
        "Downloads",
        "Notices and logs",
        "Start-up and recovery",
        "Appearance",
        "About and updates",
        "All settings",
    ]
    assert len(set(nav.SETTINGS_SLUGS)) == len(nav.SETTINGS_SECTIONS)
    assert set(nav.OLD_ADVANCED_PAGES.values()) <= set(nav.SETTINGS_SLUGS)


def test_every_section_renders_with_its_heading(config: Config) -> None:
    for section in nav.SETTINGS_SECTIONS:
        text = fetch(config, _FakeState(config), f"/?section=Settings&page={section.slug}").text
        assert "could not be rendered" not in text, section.slug
        assert section.label in text and section.summary.split(",")[0] in text, section.slug


def test_every_previously_registered_panel_is_reachable_in_settings_or_a_tab() -> None:
    """Each of the 2.0.x sections lands somewhere that exists."""
    reached = set()
    for name in OLD_SECTIONS:
        location = nav.resolve_location({"section": name})
        assert location.tab in nav.TOP_TABS, name
        if location.tab == nav.SETTINGS:
            assert location.page in nav.SETTINGS_SLUGS, name
            reached.add(location.page)
    # Serving, Engines, Placement, Integrations, Users & Keys, Updates and Diagnostics,
    # Logs, Advanced.
    assert reached == {
        "network",
        "engines",
        "gpus",
        "connect",
        "accounts",
        "about",
        "notices",
        "all",
    }


def test_every_settings_key_the_old_panel_rendered_is_still_rendered(config: Config) -> None:
    """Every row is on the page whichever section opens first, so the search finds it."""
    from studioforge.gui import settings_map as smap

    text = fetch(config, _FakeState(config), "/?section=Settings&page=connect").text
    for key in (
        "server.port",
        "server.host",
        "gui.host",
        "watchdog.host",
        "models.dir",
        "models.default_ctx",
        "hf.max_concurrent_downloads",
        "planner.headroom_fraction",
        "watchdog.enabled",
        "watchdog.port",
        "watchdog.poll_interval_s",
        "watchdog.health_timeout_s",
        "watchdog.wedged_after_failures",
        "gateway.max_restarts",
        "engine.pinned_tag",
    ):
        assert f'"id":"{smap.row_id(key)}"' in text, key


# ---------------------------------------------------------------------------
# Old links redirect
# ---------------------------------------------------------------------------


def test_every_old_name_redirects_to_a_canonical_page_that_renders(config: Config) -> None:
    state = _FakeState(config)
    with TestClient(create_gui_app(config, api_state=state)) as client:
        names = [("section", name) for name in OLD_SECTIONS if name != "Models"]
        names += [("tab", name) for name in OLD_TABS if name not in ("models",)]
        names += [("section", name.lower()) for name in OLD_SECTIONS if name == "Overview"]
        for key, value in names:
            first = client.get("/", params={key: value}, follow_redirects=False)
            assert first.status_code == 307, (key, value)
            target = first.headers["location"]
            assert target == "/" or target.startswith("/?section="), (key, value, target)
            # canonical: asking again for the answer does not redirect a second time
            second = client.get(target, follow_redirects=False)
            assert second.status_code == 200, (key, value, target)
            assert "could not be rendered" not in second.text, (key, value)


def test_settings_without_a_section_leaves_the_choice_to_the_screen() -> None:
    """A phone opens on the section list; naming a section would skip past it."""
    assert nav.resolve_location({"section": "Settings"}) == nav.Location(nav.SETTINGS)
    assert nav.needs_redirect({"section": "Settings"}) is False


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({"tab": "dashboard"}, "/"),
        ({"tab": "setup"}, "/"),
        ({"section": "Overview"}, "/"),
        ({"tab": "models"}, "/?section=Models"),
        ({"tab": "download"}, "/?section=Models&filter=downloads"),
        ({"tab": "chat"}, "/?section=Test%20chat"),
        ({"tab": "server"}, "/?section=Settings&page=connect"),
        ({"tab": "settings"}, "/?section=Settings"),
        ({"tab": "logs"}, "/?section=Settings&page=notices"),
        ({"section": "Serving"}, "/?section=Settings&page=network"),
        ({"section": "Engines"}, "/?section=Settings&page=engines"),
        ({"section": "Placement"}, "/?section=Settings&page=gpus"),
        ({"section": "Integrations"}, "/?section=Settings&page=connect"),
        ({"section": "Users & Keys"}, "/?section=Settings&page=accounts"),
        ({"section": "users"}, "/?section=Settings&page=accounts"),
        ({"section": "Updates"}, "/?section=Settings&page=about"),
        ({"section": "Logs & Metrics"}, "/?section=Settings&page=notices"),
        ({"section": "Diagnostics"}, "/?section=Settings&page=about"),
        ({"section": "Advanced"}, "/?section=Settings&page=all"),
        # the twelve pages of the former Advanced tab
        ({"section": "Advanced", "page": "serving"}, "/?section=Settings&page=network"),
        ({"section": "Advanced", "page": "placement"}, "/?section=Settings&page=gpus"),
        ({"section": "Advanced", "page": "accounts"}, "/?section=Settings&page=accounts"),
        ({"section": "Advanced", "page": "engines"}, "/?section=Settings&page=engines"),
        ({"section": "Advanced", "page": "watchdog"}, "/?section=Settings&page=recovery"),
        ({"section": "Advanced", "page": "catalog"}, "/?section=Settings&page=models"),
        ({"section": "Advanced", "page": "integrations"}, "/?section=Settings&page=connect"),
        ({"section": "Advanced", "page": "peers"}, "/?section=Settings&page=about"),
        ({"section": "Advanced", "page": "logs"}, "/?section=Settings&page=notices"),
        ({"section": "Advanced", "page": "config"}, "/?section=Settings&page=all"),
        ({"section": "Advanced", "page": "diagnostics"}, "/?section=Settings&page=about"),
        ({"section": "Advanced", "page": "about"}, "/?section=Settings&page=about"),
        ({"section": "Test Chat"}, "/?section=Test%20chat"),
    ],
)
def test_the_old_names_map_to_their_new_home(query: dict[str, str], expected: str) -> None:
    assert nav.needs_redirect(query) is True
    assert nav.canonical_url(nav.resolve_location(query)) == expected
    # and the answer is itself stable
    again = dict(
        pair.split("=", 1) for pair in expected.removeprefix("/?").split("&") if "=" in pair
    )
    assert nav.needs_redirect({k: v.replace("%20", " ") for k, v in again.items()}) is False


def test_the_protocol_handlers_links_survive_with_their_arguments(config: Config) -> None:
    from studioforge.core import protocol

    link = protocol.gui_url_for(
        protocol.parse_deep_link("lmstudio://open_from_hf?model=owner/repo&quant=Q4_K_M"), config
    )
    assert "tab=download" in link  # the backend still writes the old grammar
    query = dict(pair.split("=", 1) for pair in link.split("?", 1)[1].split("&"))
    response = fetch(
        config,
        _FakeState(config),
        "/?" + "&".join(f"{k}={v}" for k, v in query.items()),
        follow=False,
    )
    assert response.status_code == 307
    assert response.headers["location"].startswith(
        "/?section=Models&filter=downloads&repo=owner/repo"
    )


def test_a_model_link_keeps_the_model(config: Config) -> None:
    response = fetch(config, _FakeState(config), "/?tab=models&model=pub/some-model", follow=False)
    assert response.headers["location"] == "/?section=Models&model=pub/some-model"


def test_a_canonical_link_and_a_bare_slash_are_not_redirected(config: Config) -> None:
    state = _FakeState(config)
    for path in (
        "/",
        "/?section=Models",
        "/?section=Test%20chat",
        "/?section=Settings&page=notices",
        "/?section=Settings&page=network&setting=set-server-port",
        "/?section=Models&filter=loaded",
    ):
        assert fetch(config, state, path, follow=False).status_code == 200, path


def test_an_unknown_name_opens_status_not_an_error() -> None:
    assert nav.resolve_location({"tab": "nonsense"}).tab == nav.STATUS
    assert nav.resolve_location({"section": "nonsense", "page": "zzz"}).tab == nav.STATUS
    assert nav.resolve_location({"section": "Settings", "page": "zzz"}).page == "connect"
    assert nav.resolve_location({"section": "Advanced", "page": "zzz"}).page == "connect"
    # a bare "Advanced" is a 2.0.x link: it meant the page of every setting
    assert nav.resolve_location({"section": "Advanced"}).page == "all"
    assert nav.needs_redirect({"section": "Advanced"}) is True
    assert nav.needs_redirect({"section": "Settings", "page": "all"}) is False
    assert nav.needs_redirect({"model_repo": "owner/repo"}) is True
    assert nav.resolve_location(None).tab == nav.STATUS


def test_the_old_name_table_covers_the_deep_link_grammar() -> None:
    assert {name.lower() for name in st.DEEP_LINK_TABS} <= set(nav.old_names()) | {"models"}
    for old in OLD_SECTIONS:
        assert old.lower() in nav.old_names() or old.lower() in {"models", "advanced"}


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def _gpu(index: int, used_gib: float = 1.0, total_gib: float = 32.0) -> GpuInfo:
    return GpuInfo(
        index=index,
        name="RTX 5090",
        total_bytes=int(total_gib * GB),
        used_bytes=int(used_gib * GB),
        free_bytes=int((total_gib - used_gib) * GB),
    )


def _instance(model_id: str, *, state: str = "ready", active: int = 0, devices=(0,)) -> Any:
    return InstanceInfo(
        model_id=model_id,
        state=state,  # type: ignore[arg-type]
        port=18100,
        plan=LoadPlan(
            model_id=model_id,
            devices=list(devices),
            ctx_size=8192,
            per_gpu_bytes=dict.fromkeys(devices, 10 * GB),
        ),
        active_requests=active,
        last_tokens_per_second=55.5,
    )


def test_health_chip_orders_boot_drain_failure_and_missing_gpu() -> None:
    assert sv.health_chip({"ready": False, "phase": "scanning models"}).label == "Starting"
    assert "scanning models" in sv.health_chip({"ready": False, "phase": "scanning models"}).detail
    assert sv.health_chip({"ready": True, "error": "no engine"}).label == "Could not start"
    assert sv.health_chip({"ready": True}, draining=True).label == "Finishing up"
    failed = sv.health_chip({"ready": True}, instances=[_instance("m", state="failed")])
    assert failed.label == "Needs attention" and "m" in failed.detail
    assert sv.health_chip({"ready": True}, gpus_seen=False).label == "No graphics card"
    assert sv.health_chip({"ready": True}, manager_present=False).label == "Not fully started"
    assert sv.health_chip(None).label == "Ready"


def test_gpu_occupants_name_models_other_programs_and_leases() -> None:
    gpu = _gpu(0, used_gib=14.0)
    lines = sv.gpu_occupant_lines(
        gpu,
        [_instance("alpha", devices=(0,)), _instance("beta", devices=(1,))],
        [SimpleNamespace(devices=[0], holder="comfyui")],
    )
    assert any(line.startswith("alpha") for line in lines)
    assert not any(line.startswith("beta") for line in lines)
    assert any("Other programs" in line for line in lines)  # 14 used, 10 ours
    assert "Reserved for comfyui" in lines
    assert sv.gpu_occupant_lines(_gpu(3, used_gib=0.0), [], []) == ["Nothing loaded"]


def test_busy_label_and_request_totals() -> None:
    assert sv.busy_label(_instance("m", active=2)) == ("Busy", "primary")
    assert sv.busy_label(_instance("m")) == ("Idle", "grey")
    assert sv.busy_label(_instance("m", state="loading")) == ("Loading", "warning")
    assert sv.total_active_requests([_instance("a", active=2), _instance("b", active=1)]) == 3


def test_status_renders_health_gpus_models_and_only_the_allowed_actions(config: Config) -> None:
    state = _FakeState(config)
    state.supervisor = SimpleNamespace(list=lambda: [_instance("alpha-8b", active=1)])
    state.manager = SimpleNamespace(draining=False, leases=SimpleNamespace(all=lambda: []))
    text = fetch(config, state).text
    assert "could not be rendered" not in text
    for needle in (
        "Ready",
        "RTX 5090",
        "alpha-8b",
        "1 request",
        "55.5 tokens a second",
        "Running for",
    ):
        assert needle in text, needle
    assert "Open in Models" in text and "Unload" in text and "Open logs" in text
    # No settings on Status: none of the controls that moved away.
    for gone in ("Unload all", "Restart engines", "Restart the server", "Free this memory", "Pin"):
        assert f'"text":"{gone}"' not in text and f'"label":"{gone}"' not in text, gone


# ---------------------------------------------------------------------------
# Models: pure helpers
# ---------------------------------------------------------------------------


def test_friendly_name_drops_the_quant_and_the_gguf_noise() -> None:
    plain = make_record("Qwen3-32B-Q4_K_M", quant="Q4_K_M")
    plain = plain.model_copy(update={"name": "Qwen3-32B-Q4_K_M"})
    assert mv.friendly_name(plain) == "Qwen3-32B"
    shard = make_record("vendor/Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf")
    assert mv.friendly_name(shard.model_copy(update={"name": shard.id})) == (
        "Llama-3.3-70B-Instruct"
    )
    named = make_record("x").model_copy(update={"name": "Custom Name"})
    assert mv.friendly_name(named) == "Custom Name"
    assert mv.friendly_name(make_record("only_id")) == "only id"


def test_context_formatting() -> None:
    assert mv.fmt_ctx(131072) == "128k"
    assert mv.fmt_ctx(8192) == "8k"
    assert mv.fmt_ctx(1_048_576) == "1M"
    assert mv.fmt_ctx(None) == st.UNKNOWN


def test_fits_hint_words_the_catalogs_answer_without_recomputing_it() -> None:
    rec = {
        "label": "2x RTX 5090",
        "ctx_per_slot": 131072,
        "fits_now": True,
        "would_evict": [],
    }
    now = mv.fits_hint({"recommended": rec})
    assert (now.text, now.colour) == ("2x RTX 5090 · 128k", "positive")
    evict = mv.fits_hint({"recommended": {**rec, "fits_now": False, "would_evict": ["big"]}})
    assert evict.colour == "warning" and "big" in evict.tooltip
    outside = mv.fits_hint({"recommended": {**rec, "fits_now": False}})
    assert outside.colour == "warning" and outside.tooltip
    assert mv.fits_hint({"recommended": None}).text == "does not fit"
    assert (
        mv.fits_hint({"arch_supported": False, "arch_note": "no such arch"}).text == "unsupported"
    )
    assert mv.fits_hint(None).text == st.UNKNOWN


def test_row_state_covers_idle_loading_loaded_error_and_the_badges() -> None:
    record = make_record("m")
    idle = mv.row_state(record, None, pinned=False, leased=False)
    assert (idle.primary, idle.badges) == (mv.STATE_IDLE, ())
    both = mv.row_state(record, None, pinned=True, leased=True)
    assert [b[0] for b in both.badges] == ["pinned", "reserved"]
    loading = mv.row_state(record, None, pinned=False, leased=False, pending_since=100.0, now=107.0)
    assert loading.primary == mv.STATE_LOADING and loading.progress_s == 7.0
    spawning = mv.row_state(record, _instance("m", state="loading"), pinned=False, leased=False)
    assert spawning.primary == mv.STATE_LOADING
    busy = mv.row_state(record, _instance("m", active=3), pinned=False, leased=False)
    assert busy.primary == mv.STATE_LOADED and "answering 3 requests" in busy.detail
    assert "55.5 tokens a second" in busy.detail
    error = mv.LoadError("insufficient_vram", "needs 40 GiB, 30 usable")
    failed = mv.row_state(record, None, pinned=False, leased=False, error=error)
    assert failed.primary == mv.STATE_ERROR and failed.error is error
    assert failed.detail == "insufficient_vram"
    # a running model has nothing to explain
    up = mv.row_state(record, _instance("m"), pinned=False, leased=False, error=error)
    assert up.primary == mv.STATE_LOADED and up.error is None
    refused = mv.row_state(record, None, pinned=False, leased=False, arch_refusal="old engine")
    assert refused.badges[0][0] == st.UNSUPPORTED_ARCH_BADGE


def test_leased_models_are_named_ones_and_residents_on_leased_cards() -> None:
    lease = SimpleNamespace(model_ids=["named"], devices=[2])
    ids = mv.leased_model_ids(
        [lease], [_instance("on-card", devices=(2,)), _instance("elsewhere", devices=(0,))]
    )
    assert ids == {"named", "on-card"}


def test_filter_rows_applies_the_loaded_chip_and_a_friendly_name_search() -> None:
    records = [
        make_record("Qwen3-32B-Q4_K_M"),
        make_record("Llama-3.1-8B-Instruct-Q8_0", quant="Q8_0", arch="llama"),
    ]
    ids = {r.id for r in mv.filter_rows(records, needle="llama 8b", chip="all", loaded_ids=set())}
    assert ids == {"Llama-3.1-8B-Instruct-Q8_0"}
    loaded = mv.filter_rows(
        records, needle="", chip=nav.FILTER_LOADED, loaded_ids={"Qwen3-32B-Q4_K_M"}
    )
    assert [r.id for r in loaded] == ["Qwen3-32B-Q4_K_M"]
    assert len(mv.filter_rows(records, needle=None, chip="all", loaded_ids=set())) == 2
    # the Downloads chip shows the queue, so it does not narrow the table
    assert len(mv.filter_rows(records, needle="", chip=nav.FILTER_DOWNLOADS, loaded_ids=set())) == 2


def test_fit_bars_show_every_card_and_what_this_load_adds() -> None:
    gpus = [_gpu(0, used_gib=2), _gpu(1, used_gib=4), _gpu(2, used_gib=30, total_gib=24)]
    accepted = {"fits": True, "per_gpu_bytes": {0: 20 * GB, 1: 20 * GB}, "devices": [0, 1]}
    bars = mv.fit_bars(accepted, gpus)
    assert [b.index for b in bars] == [0, 1, 2]
    assert [b.targeted for b in bars] == [True, True, False]
    assert bars[0].add_bytes == 20 * GB and not bars[0].over
    assert bars[2].used_bytes == 30 * GB  # not part of this load, still drawn
    refused = mv.fit_bars({"fits": False, "reason": "too big"}, gpus)
    assert all(b.add_bytes == 0 for b in refused)
    over = mv.fit_bars({"fits": True, "per_gpu_bytes": {1: 40 * GB}, "devices": [1]}, gpus)
    assert over[1].over is True and over[1].add_fraction <= 1.0
    # a reload replaces the model's own footprint rather than stacking on it
    credited = mv.fit_bars(accepted, gpus, credit={0: 2 * GB})
    assert credited[0].used_bytes == 0


@pytest.mark.parametrize(
    ("text", "repo"),
    [
        ("owner/repo", "owner/repo"),
        ("  bartowski/Qwen3-GGUF ", "bartowski/Qwen3-GGUF"),
        ("https://huggingface.co/owner/repo", "owner/repo"),
        ("https://huggingface.co/owner/repo/tree/main", "owner/repo"),
        ("https://huggingface.co/owner/repo/blob/main/x-Q4_K_M.gguf", "owner/repo"),
        ("https://hf.co/owner/repo", "owner/repo"),
        ("https://huggingface.co/models/owner/repo", "owner/repo"),
        ("lmstudio://open_from_hf?model=owner%2Frepo", "owner/repo"),
    ],
)
def test_parse_hf_reference_accepts_ids_pages_and_the_lmstudio_link(text: str, repo: str) -> None:
    assert mv.parse_hf_reference(text) == (repo, None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not-a-repo",
        "../../etc/passwd",
        "owner/../repo",
        "https://evil.example/owner/repo",
        "https://huggingface.co/datasets/owner/repo",
        "lmstudio://open_from_hf?model=../x/y",
        "a/b/c",
    ],
)
def test_parse_hf_reference_refuses_everything_else_with_a_sentence(text: str) -> None:
    repo, error = mv.parse_hf_reference(text)
    assert repo is None and error


# ---------------------------------------------------------------------------
# Models: the page and the drawer, rendered
# ---------------------------------------------------------------------------


class _Supervisor:
    def __init__(self, instances: list[Any]) -> None:
        self.instances = instances

    def list(self) -> list[Any]:
        return list(self.instances)

    def get(self, model_id: str) -> Any:
        return next((i for i in self.instances if i.model_id == model_id), None)


class _Manager:
    """Just enough manager for the Models page: a catalog, a dry-run planner, a load recorder."""

    def __init__(self) -> None:
        self.leases = SimpleNamespace(all=lambda: [])
        self.draining = False
        self.loads: list[tuple[str, dict[str, Any]]] = []
        self.fail_with: Exception | None = None

    def catalog(self, *, model: str | None = None, compact: bool = False, refresh: bool = False):
        entry = {
            "id": "alpha-8b",
            "recommended": {
                "label": "2x RTX 5090",
                "ctx_per_slot": 131072,
                "kv_cache_type": "f16",
                "fits_now": True,
                "would_evict": [],
                "load_args": {
                    "model_id": "alpha-8b",
                    "ctx_size": 131072,
                    "parallel": 2,
                    "kv_cache_type": "f16",
                    "devices": [0, 1],
                },
            },
        }
        other = {"id": "beta-70b", "recommended": None, "recommended_basis": "too large"}
        models = [entry, other]
        if model:
            models = [m for m in models if m["id"] == model]
        return {"models": models, "count": len(models)}

    def plan_preview(self, name: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "fits": True,
            "model_id": name,
            "devices": kwargs.get("devices") or [0, 1],
            "split_mode": "layer",
            "ctx_size": kwargs.get("ctx_size") or 8192,
            "parallel": 2,
            "kv_cache_type": "f16",
            "flash_attn": "on",
            "per_gpu_bytes": {0: 9 * GB, 1: 9 * GB},
            "estimate_mb": {"total": 18 * 1024},
            "evict_model_ids": [],
            "notes": [],
        }

    async def load(self, model_id: str, **kwargs: Any) -> Any:
        self.loads.append((model_id, kwargs))
        if self.fail_with is not None:
            raise self.fail_with
        return _instance(model_id)

    def serving_record(self, record: Any) -> Any:
        return record


def _models_state(config: Config, *, loaded: list[Any] | None = None) -> _FakeState:
    state = _FakeState(config)
    state.registry._records = [
        make_record("alpha-8b", quant="Q4_K_M", added_at=2_000.0, mtime=2_000.0),
        make_record("beta-70b", quant="Q8_0", arch="llama", size=70 * GB, added_at=1_000.0),
    ]
    state.supervisor = _Supervisor(loaded or [])
    state.probe = SimpleNamespace(
        backend="fake", list_gpus=lambda: [_gpu(0), _gpu(1), _gpu(2, total_gib=24.0)]
    )
    state.manager = _Manager()
    return state


def test_the_models_page_lists_the_library_with_chips_state_and_the_fits_on_column(
    config: Config,
) -> None:
    state = _models_state(config, loaded=[_instance("alpha-8b")])
    text = fetch(config, state, "/?section=Models").text
    assert "could not be rendered" not in text
    for needle in (
        "alpha-8b",
        "beta-70b",
        "Q4_K_M",
        "Search models",
        "All 2",
        "Loaded 1",
        "Downloads 0",
        "Add model",
        "Rescan",
        "Loaded",  # the state
        "Not loaded",
        "Fits on",
    ):
        assert needle in text, needle


def test_the_loaded_chip_filters_the_table(config: Config) -> None:
    state = _models_state(config, loaded=[_instance("alpha-8b")])
    text = fetch(config, state, "/?section=Models&filter=loaded").text
    assert "alpha-8b" in text and "beta-70b" not in text


def test_a_search_link_narrows_the_table(config: Config) -> None:
    text = fetch(config, _models_state(config), "/?section=Models&q=70b").text
    assert "beta-70b" in text and "alpha-8b" not in text


def test_the_downloads_chip_has_the_add_box_the_search_and_the_queue(config: Config) -> None:
    text = fetch(config, _models_state(config), "/?section=Models&filter=downloads").text
    assert "could not be rendered" not in text
    for needle in (
        "Add a model",
        "Look up",
        "Search Hugging Face",
        "MTP only",
        "Downloads are not available",  # the fake state has no downloader
    ):
        assert needle in text, needle


def test_a_repo_link_opens_the_quant_picker_in_the_downloads_view(config: Config) -> None:
    text = fetch(config, _models_state(config), "/?tab=download&repo=owner/repo&quant=Q4_K_M").text
    assert "owner/repo — Q4_K_M" in text and "Choose which version to download" in text


def test_an_unknown_model_link_says_so_in_the_table(config: Config) -> None:
    text = fetch(config, _models_state(config), "/?section=Models&model=nope/nothing").text
    assert "nope/nothing" in text


_DRAWER_STATE: dict[str, Any] = {}
_DRAWER_REGISTERED = False


def _register_drawer_page() -> None:
    """A page that builds the drawer open on ``?model=``, so its content is in the HTML."""
    global _DRAWER_REGISTERED
    if _DRAWER_REGISTERED:
        return
    _DRAWER_REGISTERED = True

    @ui.page("/_drawer_smoke")
    def _page(model: str = "alpha-8b") -> None:
        from studioforge.gui.tabs import models_page

        ctx = _DRAWER_STATE["ctx"]

        def entry(model_id: str) -> Any:
            rows = ctx.manager.catalog(model=model_id, compact=True)["models"]
            return rows[0] if rows else None

        drawer = models_page.ModelDrawer(ctx, lambda loc: None, entry_source=entry)
        drawer.open(model)


def _drawer_html(config: Config, state: Any, model: str = "alpha-8b") -> str:
    _register_drawer_page()
    _DRAWER_STATE["ctx"] = tabs.GuiContext(config=config, api_state=state)
    return fetch(config, state, f"/_drawer_smoke?model={model}").text


def test_the_drawer_prefills_the_planners_recommendation_and_draws_the_fit_before_loading(
    config: Config,
) -> None:
    text = _drawer_html(config, _models_state(config))
    assert "could not be rendered" not in text
    for needle in (
        "alpha-8b",
        "Recommended: 2x RTX 5090, 128k context",
        "Conversation length (tokens)",
        "131072",  # the pre-filled context
        "Leave all of them off to let StudioForge choose",
        "Graphics cards and memory",
        "All settings…",
        "Fits on GPU0 and GPU1",  # the verdict, from plan_preview
        "GPU0: ",  # a bar per GPU, with a text alternative (its aria-label)
        "percent used",
        "GPU2",
        "Manage",
        "sampler defaults",
        "Personas and variants",
        "Other names",
        "Pin",
        "Delete…",
    ):
        assert needle in text, needle
    # nothing was loaded to find that out
    assert "Reload with these settings" not in text


def test_the_drawer_of_a_loaded_model_offers_reload_and_unload(config: Config) -> None:
    state = _models_state(config, loaded=[_instance("alpha-8b", devices=(0, 1))])
    text = _drawer_html(config, state)
    assert "Reload with these settings" in text and "Unload" in text
    assert "GPU0, GPU1" in text  # where it runs now


def test_the_drawer_says_why_a_model_with_no_recommendation_will_not_fit(config: Config) -> None:
    text = _drawer_html(config, _models_state(config), "beta-70b")
    assert "No recommendation" in text


def test_the_drawer_refuses_to_load_what_the_engine_cannot_run(config: Config) -> None:
    state = _models_state(config)
    state.manager.arch_verdicts = lambda records: {
        r.id: SimpleNamespace(
            fields=lambda with_message=False: {
                "arch_supported": False,
                "arch_note": "no k2",
                "arch_message": "this build does not include the k2 architecture",
            }
        )
        for r in records
    }
    text = _drawer_html(config, state)
    assert st.UNSUPPORTED_ARCH_BADGE in text
    assert "does not include the k2 architecture" in text


async def test_every_load_goes_through_manager_load_with_the_catalogs_arguments(
    config: Config,
) -> None:
    from studioforge.gui.tabs import models_page

    state = _models_state(config)
    ctx = tabs.GuiContext(config=config, api_state=state)
    args = {"ctx_size": 131072, "parallel": 2, "kv_cache_type": "f16", "devices": [0, 1]}
    instance = await models_page.run_load(ctx, "alpha-8b", args, force=False)
    assert instance.model_id == "alpha-8b"
    assert state.manager.loads == [("alpha-8b", {**args, "force": False, "source": "gui"})]
    assert "alpha-8b" not in models_page._PENDING and "alpha-8b" not in models_page._ERRORS


async def test_a_failed_load_is_kept_for_the_row_with_its_code_and_sentence(
    config: Config,
) -> None:
    from studioforge.gui.tabs import models_page

    state = _models_state(config)
    state.manager.fail_with = StudioForgeError(
        "alpha-8b needs 40 GiB but 30 GiB are usable.", code="insufficient_vram", status_code=409
    )
    ctx = tabs.GuiContext(config=config, api_state=state)
    try:
        with pytest.raises(StudioForgeError):
            await models_page.run_load(ctx, "alpha-8b", {}, force=True)
        error = models_page._ERRORS["alpha-8b"]
        assert error.code == "insufficient_vram"
        assert error.message == "alpha-8b needs 40 GiB but 30 GiB are usable."
        text = fetch(config, state, "/?section=Models").text
        assert "insufficient_vram" in text and "needs 40 GiB but 30 GiB are usable" in text
        assert state.manager.loads[0][1]["force"] is True
    finally:
        models_page._ERRORS.clear()
        models_page._PENDING.clear()


def test_a_loading_row_shows_progress_inline(config: Config) -> None:
    from studioforge.gui.tabs import models_page

    state = _models_state(config)
    models_page._PENDING["alpha-8b"] = 0.0
    try:
        text = fetch(config, state, "/?section=Models").text
    finally:
        models_page._PENDING.clear()
    assert "loading" in text


def test_aliases_are_only_the_names_that_really_resolve_to_the_model(config: Config) -> None:
    from studioforge.gui.tabs import models_page

    state = _models_state(config)
    record = state.registry._records[0]
    state.registry._alias_candidates = lambda r: [r.id, "alpha", "ghost"]
    state.registry.resolve = lambda name: record if name in ("alpha-8b", "alpha") else None
    ctx = tabs.GuiContext(config=config, api_state=state)
    assert models_page.aliases_of(ctx, record) == ["alpha"]
    bare = tabs.GuiContext(config=config, api_state=_FakeState(config))
    assert models_page.aliases_of(bare, record) == []


# ---------------------------------------------------------------------------
# Test Chat
# ---------------------------------------------------------------------------


def test_test_chat_keeps_the_chat_features_and_adds_curl_and_the_load_drawer(
    config: Config,
) -> None:
    text = fetch(config, _models_state(config), "/?section=Test%20chat").text
    assert "could not be rendered" not in text
    for needle in (
        "Copy as curl",
        "Load options…",
        "Copy all",
        "Clear all",
        "Request settings",
        "Quick tests",
        "Conversation",
    ):
        assert needle in text, needle


def test_chat_curl_repeats_the_request_against_the_gateway_and_never_carries_a_key() -> None:
    text = mv.chat_curl(
        base_url="http://127.0.0.1:1234/v1/",
        model_id="alpha-8b",
        messages=[
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what's this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
        ],
        sampler={"temperature": 0.2, "stream_options": {"include_usage": True}},
        needs_key=True,
    )
    assert text.startswith("curl -N http://127.0.0.1:1234/v1/chat/completions")
    assert "Authorization: Bearer $STUDIOFORGE_API_KEY" in text
    assert "AAAA" not in text and "<image omitted>" in text
    assert '"temperature": 0.2' in text and "stream_options" not in text
    assert "'\"'\"'" in text  # the apostrophe in "what's this?" is shell-escaped
    keyless = mv.chat_curl(base_url="http://x/v1", model_id="m", messages=[], needs_key=False)
    assert "Authorization" not in keyless


# ---------------------------------------------------------------------------
# Settings sections
# ---------------------------------------------------------------------------


def test_the_recovery_section_has_the_watchdog_and_the_recovery_buttons(config: Config) -> None:
    text = fetch(config, _FakeState(config), "/?section=Settings&page=recovery").text
    for needle in ("Watchdog", "set-watchdog-port", "Unload all models", "Restart the server"):
        assert needle in text, needle


def test_the_engines_section_has_restart_engines_and_one_install_card(config: Config) -> None:
    text = fetch(config, _FakeState(config), "/?section=Settings&page=engines").text
    assert "Restart engines" in text and "Install and update" in text


def test_the_graphics_cards_section_has_holders_reservations_and_programs(config: Config) -> None:
    text = fetch(config, _FakeState(config), "/?section=Settings&page=gpus").text
    for needle in ("What is using the memory", "Sharing with other programs", "Your cards"):
        assert needle in text, needle


def test_the_about_section_has_the_version_the_checklist_and_the_checks(config: Config) -> None:
    from studioforge import __version__

    text = fetch(config, _FakeState(config), "/?section=Settings&page=about").text
    assert __version__ in text and "Build" in text
    assert "Is everything set up?" in text and "Run checks" in text


def test_all_settings_lists_every_key_with_its_default_and_a_way_there(config: Config) -> None:
    text = fetch(config, _FakeState(config), "/?section=Settings&page=all").text
    assert "gateway.max_restarts" in text and "Change it under" in text and "Default" in text


# ---------------------------------------------------------------------------
# Security and accessibility basics
# ---------------------------------------------------------------------------


def test_the_panel_registers_no_route_of_its_own_for_the_new_tabs(config: Config) -> None:
    """The redirect is the only new behaviour: no new path, no new API surface."""
    app = create_gui_app(config, api_state=_FakeState(config))
    paths = {getattr(route, "path", "") for route in app.routes}
    for forbidden in ("/models", "/status", "/advanced", "/test-chat", "/api/panel"):
        assert forbidden not in paths, forbidden


def test_the_redirect_target_is_always_a_relative_path() -> None:
    nasty = {
        "section": "//evil.example/x",
        "tab": "https://evil.example",
        "repo": "https://evil.example/a/b",
        "model": "//evil.example",
    }
    target = nav.canonical_url(nav.resolve_location(nasty))
    assert target.startswith("/") and not target.startswith("//")
    assert "evil.example" not in target.split("?", 1)[0]


def test_a_remote_viewer_on_an_open_install_cannot_pin_or_delete(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drawer's box-changing buttons are disabled with the reason, as the old table's were."""
    monkeypatch.setattr(tabs, "viewer_host", lambda: "192.168.1.50")
    text = _drawer_html(config, _models_state(config))
    assert "this changes the server itself" in text  # the D32 note is the buttons' tooltip


def test_interactive_controls_carry_accessible_names(config: Config) -> None:
    text = fetch(config, _models_state(config), "/?section=Models").text
    for needle in (
        '"aria-label":"Search models"',
        '"aria-label":"Sort models"',
        '"role":"button"',
        '"tabindex":"0"',
        '"aria-pressed":"true"',
        '"aria-pressed":"false"',
    ):
        assert needle in text, needle
    drawer = _drawer_html(config, _models_state(config))
    for needle in ('"aria-label":"Close the details"', '"aria-label":"Copy the model id"'):
        assert needle in drawer, needle


# ---------------------------------------------------------------------------
# Review fixes: what the Load form starts from, refresh discipline, the shell, gating
# ---------------------------------------------------------------------------


def _button(text: str, label: str) -> str | None:
    """The button that says ``label`` in the rendered element tree, native or Quasar."""
    said = re.escape(label)
    for pattern in (
        r'\{"tag":"button","text":"' + said + r'"[^{}]*"props":\{[^{}]*\}',
        r'\{"tag":"q-btn"[^{}]*\{[^{}]*"label":"' + said + r'"[^{}]*\}',
    ):
        found = re.search(pattern, text)
        if found:
            return found.group(0)
    return None


def test_the_load_form_starts_from_what_runs_then_saved_settings_then_the_recommendation() -> None:
    from studioforge.types import ModelSettings

    rec = {"ctx_size": 131072, "parallel": 2, "kv_cache_type": "f16", "devices": [0, 1]}
    plan = LoadPlan(
        model_id="m",
        devices=[2],
        ctx_size=16384,
        ctx_per_slot=16384,
        parallel=3,
        kv_cache_type="q8_0",
        kv_cache_type_v="q8_0",
    )
    running = mv.load_form_defaults(
        running_plan=plan,
        settings=ModelSettings(ctx_size=4096),
        recommended_args=rec,
        default_ctx=8192,
    )
    assert (running.source, running.ctx_size, running.devices, running.parallel) == (
        "running",
        16384,
        (2,),
        3,
    )
    assert running.kv_cache_type == "q8_0"
    saved = mv.load_form_defaults(
        running_plan=None,
        settings=ModelSettings(ctx_size=4096, kv_cache_type="q4_0"),
        recommended_args=rec,
        default_ctx=8192,
    )
    assert saved.source == "saved" and saved.ctx_size == 4096 and saved.kv_cache_type == "q4_0"
    assert saved.devices == (0, 1) and saved.parallel == 2  # unset fields take the recommendation
    pinned_devices = mv.load_form_defaults(
        running_plan=None,
        settings=ModelSettings(device_override=[3]),
        recommended_args=rec,
        default_ctx=8192,
    )
    assert pinned_devices.devices == (3,)
    recommended = mv.load_form_defaults(
        running_plan=None, settings=ModelSettings(), recommended_args=rec, default_ctx=8192
    )
    assert recommended.source == "recommended" and recommended.ctx_size == 131072
    bare = mv.load_form_defaults(
        running_plan=None, settings=ModelSettings(), recommended_args=None, default_ctx=8192
    )
    assert (bare.source, bare.ctx_size, bare.devices) == ("defaults", 8192, ())


def test_a_reload_never_offers_to_unload_the_model_being_reloaded() -> None:
    preview = {"evict_model_ids": ["alpha-8b", "other", "beta-70b"]}
    assert mv.evictions_for(preview, ("alpha-8b", "beta-70b")) == ["other"]
    assert mv.evictions_for(None, ("x",)) == [] and mv.evictions_for({}, ()) == []


def test_the_drawer_starts_from_the_models_saved_settings_not_only_the_recommendation(
    config: Config,
) -> None:
    from studioforge.types import ModelSettings

    state = _models_state(config)
    record = state.registry._records[0]
    state.registry._records[0] = record.model_copy(
        update={"settings": ModelSettings(ctx_size=12288, kv_cache_type="q8_0")}
    )
    text = _drawer_html(config, state)
    assert "12288" in text and "saved settings" in text
    assert "131072" not in text.split("Conversation length (tokens)")[1][:400]


def test_the_drawer_leaves_the_cards_to_a_curated_default(config: Config) -> None:
    from studioforge.core.model_defaults import ModelDefault
    from studioforge.types import ModelSettings

    asked: list[dict[str, Any]] = []
    state = _models_state(config)
    default = ModelDefault("alpha-8b", {"ctx_size": 4096}, source="https://example.com/card")
    record = state.registry._records[0]
    state.registry._records[0] = record.model_copy(
        update={"settings": ModelSettings(ctx_size=4096)}
    )
    state.registry.model_defaults = lambda: [default]
    state.registry.followed_default = lambda model_id: default
    state.manager.plan_preview = lambda name, **kw: asked.append(kw) or {"fits": True}
    text = _drawer_html(config, state)
    assert "curated default" in text and "https://example.com/card" in text
    assert asked and not any("devices" in kw or "parallel" in kw for kw in asked)


def test_the_drawer_of_a_running_model_reloads_what_runs_and_can_restart_it_as_it_is(
    config: Config,
) -> None:
    state = _models_state(config, loaded=[_instance("alpha-8b", devices=(2,))])
    text = _drawer_html(config, state)
    assert "Filled in with what runs now" in text
    assert _button(text, "Restart as it is") is not None  # the old "Reload this model" control
    assert _button(text, "Reload with these settings") is not None
    assert _button(text, "Unload") is not None


def _refusing_preview(name: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "fits": False,
        "model_id": name,
        "reason": "insufficient_vram",
        "required_bytes": 40 * GB,
        "available_bytes": 30 * GB,
        "per_gpu_free": {0: 30 * GB},
        "notes": [],
        "suggestions": [],
    }


def test_load_is_withheld_when_the_fit_check_says_no_but_never_for_a_running_model(
    config: Config,
) -> None:
    cold = _models_state(config)
    cold.manager.plan_preview = _refusing_preview
    assert '"disabled":true' in (_button(_drawer_html(config, cold), "Load") or "")
    ok = _models_state(config)
    assert '"disable"' not in (_button(_drawer_html(config, ok), "Load") or "")
    running = _models_state(config, loaded=[_instance("alpha-8b")])
    running.manager.plan_preview = _refusing_preview
    reload_props = _button(_drawer_html(config, running), "Reload with these settings") or ""
    assert reload_props and '"disable"' not in reload_props


def test_a_remote_viewer_on_an_open_install_cannot_pin_delete_or_save_defaults_but_can_load(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tabs, "viewer_host", lambda: "192.168.1.50")
    text = _drawer_html(config, _models_state(config))
    for label in ("Pin", "Delete…", "Save defaults"):
        assert '"disable":true' in (_button(text, label) or ""), label
    assert '"disable"' not in (_button(text, "Load") or "")  # residency stays open (D32)
    monkeypatch.setattr(tabs, "viewer_host", lambda: "127.0.0.1")
    local = _drawer_html(config, _models_state(config))
    for label in ("Pin", "Delete…", "Save defaults"):
        assert '"disable"' not in (_button(local, label) or ""), label


class _Refreshable:
    def __init__(self) -> None:
        self.calls = 0

    def refresh(self) -> None:
        self.calls += 1


def _page_with_fakes(config: Config, state: Any, chip: str) -> Any:
    from studioforge.gui.tabs import models_page

    page = models_page.ModelsPage(tabs.GuiContext(config=config, api_state=state), lambda loc: None)
    page.body, page.chips = _Refreshable(), _Refreshable()
    page.view["chip"] = chip
    return page


async def test_the_downloads_view_is_not_rebuilt_under_the_person_typing_in_it(
    config: Config,
) -> None:
    """A catalog refresh, a tick or a drawer action used to wipe the add box and the picker."""
    state = _models_state(config)
    page = _page_with_fakes(config, state, nav.FILTER_DOWNLOADS)
    await page._load_fits()  # the first catalog answer arrives 50 ms after the page does
    assert page.body.calls == 0 and page.view["fits"], "fits are stored, the view is left alone"
    state.supervisor.instances.append(_instance("alpha-8b"))
    await page._tick()
    assert page.body.calls == 0 and page.chips.calls == 1  # the chips (counts) still update
    page.refresh_all()
    assert page.body.calls == 0
    page.refresh_all(rebuild_downloads=True)  # a click on the chip does rebuild it
    assert page.body.calls == 1


async def test_the_table_view_is_repainted_when_the_catalog_or_the_state_changes(
    config: Config,
) -> None:
    state = _models_state(config)
    page = _page_with_fakes(config, state, nav.FILTER_ALL)
    await page._load_fits()
    assert page.body.calls == 1
    state.supervisor.instances.append(_instance("alpha-8b"))
    await page._tick()
    assert page.body.calls == 2 and page.chips.calls == 1
    await page._tick()  # nothing changed: nothing is sent to the browser
    assert page.body.calls == 2


def test_the_shell_opens_what_a_button_asked_for_and_rewrites_the_address(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.gui import shell as shell_module

    scripts: list[str] = []
    monkeypatch.setattr(shell_module.n, "run_js", scripts.append)
    built: list[tuple[str, nav.Location]] = []

    class Handle:
        def __init__(self, tab: str) -> None:
            self.applied: list[nav.Location] = []

        def apply(self, location: nav.Location) -> None:
            self.applied.append(location)

        def location(self) -> nav.Location:
            return nav.Location(nav.SETTINGS, page="notices")

    class Part:
        """Stands in for a tab link and the box of its page."""

        def __init__(self) -> None:
            self.attrs: dict[str, Any] = {}

        def attr(self, name: str, value: Any) -> None:
            self.attrs[name] = value

        def __enter__(self) -> Part:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    shell = shell_module.Shell(
        tabs.GuiContext(config=config, api_state=_FakeState(config)), nav.Location(nav.STATUS), {}
    )
    shell.boxes = {name: Part() for name in nav.TOP_TABS}
    shell.links = {name: Part() for name in nav.TOP_TABS}

    def build_tab(tab: str, where: nav.Location) -> Handle:
        built.append((tab, where))
        return Handle(tab)

    monkeypatch.setattr(shell, "_build_tab", build_tab)
    shell.ensure(nav.STATUS, nav.Location(nav.STATUS))
    shell.go(nav.Location(nav.MODELS, model="alpha-8b"))
    assert built[-1] == (nav.MODELS, nav.Location(nav.MODELS, model="alpha-8b"))
    assert "section=Models" in scripts[-1]
    assert shell.links[nav.MODELS].attrs["aria-current"] == "page"
    assert shell.links[nav.STATUS].attrs["aria-current"] is None
    assert shell.boxes[nav.STATUS].attrs["hidden"] and not shell.boxes[nav.MODELS].attrs["hidden"]
    # already open: applied to the page that exists, not rebuilt
    shell.go(nav.Location(nav.MODELS, filter=nav.FILTER_LOADED))
    assert len([b for b in built if b[0] == nav.MODELS]) == 1
    assert shell.handles[nav.MODELS].applied == [nav.Location(nav.MODELS, filter="loaded")]
    shell.go(nav.Location(nav.SETTINGS, page="notices"))
    assert built[-1] == (nav.SETTINGS, nav.Location(nav.SETTINGS, page="notices"))
    assert "page=notices" in scripts[-1], "the first open of Settings writes its section, too"
    shell.go(nav.Location(nav.STATUS))
    shell.go(nav.Location(nav.SETTINGS, page="engines"))  # coming back to a named section
    assert shell.handles[nav.SETTINGS].applied == [nav.Location(nav.SETTINGS, page="engines")]
    shell.go(nav.Location(nav.STATUS))
    shell.go(nav.Location(nav.SETTINGS))  # a click on the tab: the section that was open
    assert shell.handles[nav.SETTINGS].applied == [nav.Location(nav.SETTINGS, page="engines")]
    assert "page=notices" in scripts[-1]


def test_status_keeps_every_detail_the_overview_card_had(config: Config) -> None:
    state = _FakeState(config)
    state.supervisor = SimpleNamespace(list=lambda: [_instance("alpha-8b", active=1)])
    state.manager = SimpleNamespace(draining=False, leases=SimpleNamespace(all=lambda: []))
    text = fetch(config, state).text
    for needle in (
        "Unloads when idle",
        "Priority",
        "Requests running now",
        "Accepts",
        "Written so far",
        "Requests at once",
        "Port",
        "Engine",
        "Speed",
    ):
        assert needle in text, needle


async def test_a_persona_load_marks_its_base_row_as_loading(config: Config) -> None:
    from studioforge.gui.tabs import models_page

    state = _models_state(config)
    persona = make_record("alpha-persona", virtual=True, base_model_id="alpha-8b")
    state.registry._records.append(persona)
    seen: list[set[str]] = []

    async def slow_load(model_id: str, **kwargs: Any) -> Any:
        seen.append(set(models_page._PENDING))
        return _instance("alpha-8b")

    state.manager.load = slow_load
    state.manager.serving_record = lambda rec: (
        state.registry.resolve(rec.base_model_id) if rec.is_virtual and rec.base_model_id else rec
    )
    ctx = tabs.GuiContext(config=config, api_state=state)
    await models_page.run_load(ctx, "alpha-persona", {}, force=True)
    assert seen == [{"alpha-persona", "alpha-8b"}]  # the base row spins too
    assert not models_page._PENDING

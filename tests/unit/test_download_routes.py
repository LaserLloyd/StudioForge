"""``GET /api/downloads``: the queue, its retry state, and the disk under it.

Two things this route got wrong and now must not get wrong again:

* it hand-built its payload and so silently dropped the retry/resume fields
  WP11 added to :class:`~studioforge.core.downloader.DownloadProgress`, leaving
  an API client unable to tell a backing-off download from a stalled one;
* it could not answer "will this even fit on the disk", which is the question
  the GUI is now asking it.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.api.app import build_state, create_app
from studioforge.config import Config
from studioforge.core.diskspace import clear_cache
from studioforge.core.downloader import DownloadProgress
from studioforge.errors import ConfigError

GIB = 1024**3
TIB = 1024**4


def make_progress(
    download_id: str = "d1",
    *,
    status: str = "running",
    attempt: int = 0,
    next_retry_at: float | None = None,
    last_error: str | None = None,
    part_bytes: int = 0,
) -> DownloadProgress:
    return DownloadProgress(
        id=download_id,
        group_id="g1",
        repo_id="unsloth/Qwen3.8-27B-GGUF",
        filename=f"{download_id}.gguf",
        status=status,  # type: ignore[arg-type]
        downloaded_bytes=4 * GIB,
        total_bytes=20 * GIB,
        speed_bps=50_000_000.0,
        eta_s=320.0,
        error=None,
        attempt=attempt,
        next_retry_at=next_retry_at,
        last_error=last_error,
        part_bytes=part_bytes,
    )


class FakeDownloader:
    """Only the four methods the route touches."""

    def __init__(
        self,
        models_dir: Path | None,
        progress: list[DownloadProgress],
        queued: int = 0,
    ) -> None:
        self._dir = models_dir
        self._progress = progress
        self._queued = queued

    def all(self) -> list[DownloadProgress]:
        return list(self._progress)

    def active(self) -> list[DownloadProgress]:
        return [p for p in self._progress if p.status in ("queued", "running")]

    def models_dir(self) -> Path:
        if self._dir is None:
            raise ConfigError("no model directory configured", param="models.dir")
        return self._dir

    def queued_remaining_bytes(self) -> int:
        return self._queued


@pytest.fixture(autouse=True)
def _fresh_cache() -> Any:
    clear_cache()
    yield
    clear_cache()


@pytest.fixture()
def app(tmp_path: Path) -> Any:
    config = Config(
        data_dir=tmp_path / "data",
        server={"host": "127.0.0.1", "port": 1234},
        models={"dir": tmp_path / "models"},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    return create_app(config, state=build_state(config), start_background=False)


def fake_usage(monkeypatch: pytest.MonkeyPatch, *, total: int, free: int) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: (total, total - free, free))


# ---------------------------------------------------------------------------
# The disk block
# ---------------------------------------------------------------------------


def test_downloads_carries_a_disk_block(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    app.state.downloader = FakeDownloader(tmp_path / "models", [make_progress()], 120 * GIB)
    with TestClient(app) as http:
        body = http.get("/api/downloads").json()

    disk = body["disk"]
    assert disk["free_bytes"] == 500 * GIB
    assert disk["queued_bytes"] == 120 * GIB
    assert disk["free_after_queue_bytes"] == 380 * GIB
    assert disk["low"] is False
    assert disk["drive"]


def test_the_disk_block_reports_low_after_the_queue(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage(monkeypatch, total=1 * TIB, free=50 * GIB)
    app.state.downloader = FakeDownloader(tmp_path / "models", [make_progress()], 45 * GIB)
    with TestClient(app) as http:
        disk = http.get("/api/downloads").json()["disk"]
    assert disk["low"] is True


def test_the_list_shape_is_unchanged(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``disk`` is additive: the CLI and GUI read ``downloads``/``active``."""
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    running = make_progress("d1", status="running")
    done = make_progress("d2", status="completed")
    app.state.downloader = FakeDownloader(tmp_path / "models", [running, done])
    with TestClient(app) as http:
        body = http.get("/api/downloads").json()

    assert set(body) == {"downloads", "active", "disk"}
    assert [d["id"] for d in body["downloads"]] == ["d1", "d2"]
    assert [d["id"] for d in body["active"]] == ["d1"]


def test_an_unmeasurable_volume_sends_null_not_zeroes(app: Any) -> None:
    """No ``models.dir`` yet. A zeroed block would render as a full disk."""
    app.state.downloader = FakeDownloader(None, [make_progress()])
    with TestClient(app) as http:
        body = http.get("/api/downloads").json()
    assert body["disk"] is None
    assert body["downloads"]


# ---------------------------------------------------------------------------
# The WP11 retry keys
# ---------------------------------------------------------------------------


def test_the_retry_fields_reach_the_wire(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    backing_off = make_progress(
        "d1",
        attempt=2,
        next_retry_at=9_999_999_999.0,
        last_error="ReadTimeout: the CDN hung up",
    )
    app.state.downloader = FakeDownloader(tmp_path / "models", [backing_off])
    with TestClient(app) as http:
        row = http.get("/api/downloads").json()["downloads"][0]

    assert row["attempt"] == 2
    assert row["max_attempts"] >= 1
    assert row["next_retry_at"] == 9_999_999_999.0
    assert row["retry_in_s"] > 0
    assert "CDN hung up" in row["last_error"]


def test_a_failed_row_says_what_resume_would_keep(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    failed = make_progress("d1", status="failed", part_bytes=19 * GIB)
    app.state.downloader = FakeDownloader(tmp_path / "models", [failed])
    with TestClient(app) as http:
        row = http.get("/api/downloads").json()["downloads"][0]
    assert row["part_bytes"] == 19 * GIB


def test_the_payload_does_not_drift_from_the_progress_object(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drift guard.

    ``_progress_payload`` is hand-built, which is how the retry fields went
    missing from the API for a whole work package while the GUI (which calls
    ``to_dict()``) had them. Pinning the two key sets together means the next
    field added to one is a failing test rather than a silent omission.
    """
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    progress = make_progress()
    app.state.downloader = FakeDownloader(tmp_path / "models", [progress])
    with TestClient(app) as http:
        row = http.get("/api/downloads").json()["downloads"][0]
    assert set(row) == set(progress.to_dict())


# ---------------------------------------------------------------------------
# Verification on the wire
# ---------------------------------------------------------------------------


def test_the_hash_and_how_the_file_was_verified_reach_the_wire(
    app: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage(monkeypatch, total=1 * TIB, free=500 * GIB)
    done = make_progress("d1", status="completed")
    done.sha256 = "ab" * 32
    done.verified = "sha256"
    pending = make_progress("d2", status="running")
    app.state.downloader = FakeDownloader(tmp_path / "models", [done, pending])
    with TestClient(app) as http:
        rows = http.get("/api/downloads").json()["downloads"]
    assert rows[0]["sha256"] == "ab" * 32 and rows[0]["verified"] == "sha256"
    assert rows[1]["verified"] is None and rows[1]["sha256"] is None


# ---------------------------------------------------------------------------
# Leftovers
# ---------------------------------------------------------------------------


class LeftoverDownloader(FakeDownloader):
    def __init__(self, models_dir: Path, entries: list[dict[str, Any]], fail: bool = False):
        super().__init__(models_dir, [])
        self.entries = entries
        self.fail = fail
        self.removed_calls = 0

    async def leftovers(self) -> list[dict[str, Any]]:
        return list(self.entries)

    async def remove_leftovers(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self.removed_calls += 1
        if self.fail:
            return self.entries[:1], [{**self.entries[1], "reason": "PermissionError: in use"}]
        return list(self.entries), []


#: The DELETE is an admin mutation: on an install without keys it needs a
#: caller on this machine (D32), which TestClient's default peer is not.
LOCAL = {"base_url": "http://127.0.0.1", "client": ("127.0.0.1", 50000)}


def _leftover(name: str, size: int) -> dict[str, Any]:
    return {
        "path": f"/models/pub/repo/{name}",
        "kind": "part" if name.endswith(".part") else "corrupt",
        "size_bytes": size,
        "modified_at": 1.0,
        "age_s": 3600.0,
    }


def test_leftovers_are_listed_with_their_total(app: Any, tmp_path: Path) -> None:
    entries = [_leftover("a.gguf.part", 10), _leftover("b.gguf.corrupt-1", 5)]
    app.state.downloader = LeftoverDownloader(tmp_path / "models", entries)
    with TestClient(app, **LOCAL) as http:
        body = http.get("/api/downloads/leftovers").json()
    assert body == {"leftovers": entries, "count": 2, "total_bytes": 15}


def test_deleting_leftovers_needs_confirm_and_is_not_a_cancel(app: Any, tmp_path: Path) -> None:
    """``DELETE /api/downloads/leftovers`` must not be routed to the cancel of a group."""
    entries = [_leftover("a.gguf.part", 10), _leftover("b.gguf.corrupt-1", 5)]
    fake = LeftoverDownloader(tmp_path / "models", entries)
    app.state.downloader = fake
    with TestClient(app, **LOCAL) as http:
        refused = http.delete("/api/downloads/leftovers")
        assert refused.status_code == 400
        assert refused.json()["error"]["code"] == "confirmation_required"
        assert fake.removed_calls == 0
        done = http.delete("/api/downloads/leftovers", params={"confirm": "true"})
    assert done.status_code == 200, done.text
    assert done.json() == {"removed": entries, "failed": [], "freed_bytes": 15}


def test_a_leftover_that_cannot_be_removed_is_an_error_with_both_lists(
    app: Any, tmp_path: Path
) -> None:
    entries = [_leftover("a.gguf.part", 10), _leftover("b.gguf.corrupt-1", 5)]
    app.state.downloader = LeftoverDownloader(tmp_path / "models", entries, fail=True)
    with TestClient(app, **LOCAL) as http:
        response = http.delete("/api/downloads/leftovers", params={"confirm": "true"})
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "delete_incomplete" and error["fix"]
    assert [e["path"] for e in error["studioforge"]["removed"]] == [entries[0]["path"]]
    assert error["studioforge"]["failed"][0]["reason"] == "PermissionError: in use"


def test_leftovers_are_for_the_download_queue_scope_to_read_and_to_delete() -> None:
    """The list is absolute paths into the model directories: not for a read key.

    D93: whoever may run the queue (a ``models`` key, or ``admin``) reads and
    clears it."""
    from studioforge.api.auth import required_scope

    assert required_scope("GET", "/api/downloads/leftovers") == "models"
    assert required_scope("DELETE", "/api/downloads/leftovers") == "models"
    assert required_scope("GET", "/api/downloads") == "read"


# ---------------------------------------------------------------------------
# DELETE /api/models/{id}: honest results, no debris, lease guard
# ---------------------------------------------------------------------------

BASE = "pub/Tiny-GGUF/Tiny-Q8_0"


@pytest.fixture()
def model_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import os

    from studioforge.core.gpu import reset_probe
    from tests.unit.test_gguf import llm_kv, write_gguf

    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    reset_probe()
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    folder.mkdir(parents=True)
    write_gguf(folder / "Tiny-Q8_0.gguf", llm_kv(), [("blk.0.attn_q.weight", (64, 64), 8)])
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    app = create_app(config, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        client.get("/api/models")  # let the boot scan finish
        yield client
    reset_probe()


def _delete_files(client: Any) -> Any:
    return client.delete(f"/api/models/{BASE}", params={"delete_files": "true", "confirm": "true"})


def test_a_files_delete_removes_debris_and_empty_folders(model_client: Any, tmp_path: Path) -> None:
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    (folder / "Tiny-Q8_0.gguf.part").write_bytes(b"p")
    (folder / "Tiny-Q8_0.gguf.corrupt-20260101-000000").write_bytes(b"c")

    response = _delete_files(model_client)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == BASE and isinstance(body["removed"], list)
    assert body["failed"] == []
    names = {Path(p).name for p in body["removed"]}
    assert {"Tiny-Q8_0.gguf", "Tiny-Q8_0.gguf.part", "Tiny-GGUF", "pub"} <= names
    assert not (tmp_path / "models" / "pub").exists()
    assert (tmp_path / "models").is_dir()


def test_a_file_that_cannot_be_deleted_is_reported_not_claimed(
    model_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = (tmp_path / "models" / "pub" / "Tiny-GGUF" / "Tiny-Q8_0.gguf").resolve()
    real_unlink = Path.unlink

    def locked(self: Path, missing_ok: bool = False) -> None:
        if self == model:
            raise PermissionError(13, "The process cannot access the file", str(self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    response = _delete_files(model_client)

    assert response.status_code == 500, response.text
    error = response.json()["error"]
    assert error["code"] == "delete_incomplete"
    details = error["studioforge"]
    assert details["model_id"] == BASE
    assert [Path(f["path"]) for f in details["failed"]] == [model]
    assert str(model) not in details["removed"]
    assert model.exists()


def test_a_model_a_lease_names_cannot_be_deleted(
    model_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    lease = SimpleNamespace(id="lease-1", holder="bench", model_ids=[BASE], devices=[0])
    leases = model_client.app.state.manager.leases
    monkeypatch.setattr(leases, "all", lambda: [lease])

    response = _delete_files(model_client)

    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "model_leased" and error["fix"]
    assert error["studioforge"]["lease_id"] == "lease-1"
    assert (tmp_path / "models" / "pub" / "Tiny-GGUF" / "Tiny-Q8_0.gguf").exists()
    assert model_client.app.state.registry.get(BASE) is not None


def test_leftovers_answer_503_until_the_download_queue_is_loaded(model_client: Any) -> None:
    """The app here never started its downloader: ownership is unknown, so no list."""
    for response in (
        model_client.get("/api/downloads/leftovers"),
        model_client.delete("/api/downloads/leftovers", params={"confirm": "true"}),
    ):
        assert response.status_code == 503, response.text
        assert response.json()["error"]["code"] == "leftovers_unavailable"
        assert response.headers["Retry-After"] == "5"


@pytest.mark.parametrize("dest_name", ["Tiny-Q8_0.gguf", "Tiny-Q8_0-00002-of-00002.gguf"])
def test_a_model_a_live_download_writes_cannot_have_its_files_deleted(
    model_client: Any, tmp_path: Path, dest_name: str
) -> None:
    """The model's own file, or another shard of its set, still being downloaded."""
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    model_client.app.state.downloader.db.upsert_download(
        {
            "id": f"g1:{dest_name}",
            "group_id": "g1",
            "repo_id": "pub/Tiny-GGUF",
            "filename": dest_name,
            "dest_path": str(folder / dest_name),
            "status": "paused",
        }
    )

    response = _delete_files(model_client)

    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "download_active" and error["fix"]
    assert [row["group_id"] for row in error["studioforge"]["downloads"]] == ["g1"]
    assert (folder / "Tiny-Q8_0.gguf").exists()
    assert model_client.app.state.registry.get(BASE) is not None
    # Removing it from the registry only (no files) stays possible.
    assert model_client.delete(f"/api/models/{BASE}").status_code == 200


def test_the_panel_delete_takes_the_shared_delete_path() -> None:
    """Lease and live-download refusals and the row cleanup live in delete_model_everywhere."""
    import inspect

    from studioforge.gui.tabs import models as models_tab

    source = inspect.getsource(models_tab._delete_dialog)
    assert "delete_model_everywhere(" in source
    assert "delete_model_detailed(" not in source

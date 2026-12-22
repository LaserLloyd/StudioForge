"""Verify on demand, tags and notes, disk use (D100): core, API, panel and ``sfctl``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.api.app import create_app
from studioforge.config import Config
from studioforge.core import model_files as mf
from studioforge.core.model_notes import ModelNote, ModelNotes, clean_tags
from studioforge.db import Database
from studioforge.errors import BadRequestError
from studioforge.types import ModelRecord, ModelSettings
from tests.unit.test_gguf import llm_kv, write_gguf

COMPANION_SRC = Path(__file__).resolve().parents[2] / "packages/studioforge-companion/src"
if str(COMPANION_SRC) not in sys.path:
    sys.path.insert(0, str(COMPANION_SRC))

BASE = "pub/Tiny-GGUF/Tiny-Q8_0"
OTHER = "pub/Tiny-GGUF/Tiny-Q4_0"


def make_gguf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(path, llm_kv(), [("blk.0.attn_q.weight", (64, 64), 8)])
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def downloaded(db: Database, path: Path, **over: Any) -> None:
    """The row a finished, hash-checked download of ``path`` leaves behind."""
    db.upsert_download(
        {
            "id": f"g:{path.name}",
            "group_id": "g",
            "repo_id": "pub/Tiny-GGUF",
            "filename": path.name,
            "dest_path": str(path),
            "status": "completed",
            "total_bytes": path.stat().st_size,
            "downloaded_bytes": path.stat().st_size,
            "sha256": sha(path),
            "verified": "sha256",
            **over,
        }
    )


def wait_job(job: mf.VerifyJob, timeout_s: float = 30.0) -> mf.VerifyJob:
    assert job.closed.wait(timeout_s), job.to_dict()
    return job


@pytest.fixture()
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "registry.sqlite3")
    database.migrate()
    yield database
    database.close()


@pytest.fixture()
def jobs(db: Database) -> Iterator[mf.VerifyJobs]:
    made = mf.VerifyJobs(db)
    yield made
    made.close()


def record_for(path: Path, *, mmproj: Path | None = None, model_id: str = BASE) -> ModelRecord:
    return ModelRecord(
        id=model_id,
        name=path.stem,
        path=path,
        shards=[path],
        size_bytes=path.stat().st_size if path.exists() else 0,
        mmproj_path=mmproj,
        mmproj_bytes=mmproj.stat().st_size if mmproj is not None else 0,
    )


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


def test_an_intact_file_is_verified_and_a_flipped_byte_is_found(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    downloaded(db, path)
    record = record_for(path)

    job = wait_job(jobs.start(record))
    body = job.to_dict()
    assert body["state"] == "completed" and body["verdict"] == "verified"
    assert body["progress"]["fraction"] == 1.0
    assert body["progress"]["bytes_done"] == path.stat().st_size
    assert "path" not in body["files"][0] and body["files"][0]["file"] == path.name

    data = bytearray(path.read_bytes())
    data[-1] ^= 1  # same length, same header: only a hash sees it
    path.write_bytes(bytes(data))
    assert mf.structural_problem(path) is None
    job = wait_job(jobs.start(record))
    assert job.to_dict()["verdict"] == "damaged"
    assert job.files[0].status == "mismatch" and job.files[0].actual_sha256 == sha(path)
    assert mf.last_check(db, record)["verdict"] == "damaged", "the result is kept"


def test_a_file_with_no_recorded_hash_is_never_called_verified(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    job = wait_job(jobs.start(record_for(path)))
    assert job.to_dict()["verdict"] == "no_recorded_hash"
    assert job.files[0].status == "structure_ok" and "no sha256" in (job.files[0].detail or "")

    # A download the repository published no hash for is the same case.
    downloaded(db, path, sha256=None, verified="length-only")
    assert wait_job(jobs.start(record_for(path))).to_dict()["verdict"] == "no_recorded_hash"


def test_one_hashed_file_and_one_without_is_partly_verified(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    projector = make_gguf(tmp_path / "mmproj-Tiny.gguf")
    downloaded(db, path)
    job = wait_job(jobs.start(record_for(path, mmproj=projector)))
    assert job.to_dict()["verdict"] == "partly_verified"
    assert [check.role for check in job.files] == ["model", "mmproj"]


def test_a_truncated_or_missing_file_is_named(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    record = record_for(path)
    whole = path.read_bytes()
    path.write_bytes(whole[:-100])
    job = wait_job(jobs.start(record))
    assert job.to_dict()["verdict"] == "damaged"
    assert "cut short" in (job.files[0].detail or "")

    path.write_bytes(b"not a gguf at all")
    problem = mf.structural_problem(path)
    assert problem is not None and str(tmp_path) not in problem, "no absolute path"

    path.write_bytes(whole)
    downloaded(db, path)
    path.write_bytes(whole[:-100])
    job = wait_job(jobs.start(record))
    assert job.files[0].status == "mismatch" and job.files[0].actual_sha256 is None
    assert str(len(whole)) in (job.files[0].detail or ""), "a wrong length needs no hashing"

    path.unlink()
    job = wait_job(jobs.start(record))
    assert job.to_dict()["verdict"] == "unavailable" and job.files[0].status == "missing"


def test_a_job_can_be_canceled_and_releases_the_file(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    downloaded(db, path)
    record = record_for(path)
    reading, go_on = threading.Event(), threading.Event()
    real = mf.VerifyJob.advance

    def slow(self: mf.VerifyJob, count: int) -> None:
        real(self, count)
        reading.set()
        go_on.wait(10)

    monkeypatch.setattr(mf, "_READ_CHUNK", 64)
    monkeypatch.setattr(mf.VerifyJob, "advance", slow)
    running = jobs.start(record)
    assert reading.wait(10)
    assert jobs.start(record) is running, "asking twice is one job"
    queued = jobs.start(record_for(path, model_id=OTHER))
    assert queued.state == "queued"
    jobs.cancel(queued)
    assert queued.state == "canceled"

    threading.Timer(0.05, go_on.set).start()
    jobs.release([path])
    assert running.closed.is_set() and running.state == "canceled"
    assert running.to_dict()["verdict"] is None
    path.unlink()  # nothing of ours holds it open


def test_the_job_table_is_bounded_and_close_stops_the_thread(tmp_path: Path, db: Database) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    jobs = mf.VerifyJobs(db, limit=3)
    for index in range(6):
        wait_job(jobs.start(record_for(path, model_id=f"m{index}")))
    assert [job.model_id for job in jobs.all()] == ["m5", "m4", "m3"]
    thread = jobs._thread
    jobs.close()
    assert thread is not None and not thread.is_alive()


def test_the_published_hash_outlives_the_download_row(tmp_path: Path, db: Database) -> None:
    """Finished download rows go after 30 days; the hash went with them."""
    from studioforge.core.downloader import Downloader, completed_download_index, file_integrity

    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    downloaded(db, path)
    db.execute_write("UPDATE downloads SET updated_at = 1")
    expected = sha(path)

    async def boot() -> None:
        downloader = Downloader(Config(data_dir=tmp_path / "d", models={"dir": tmp_path}), db)
        await downloader.start()
        await downloader.stop()

    asyncio.run(boot())
    assert db.list_downloads() == [], "the row is pruned"
    entry = file_integrity(record_for(path), completed_download_index(db))[0]
    assert entry["sha256"] == expected and entry["verified"] == "sha256"

    mf.forget_files(db, [path])
    assert mf.recorded_hashes(db) == {}, "a deleted file's hash must not judge its successor"


def test_a_result_says_when_the_file_changed_since(
    tmp_path: Path, db: Database, jobs: mf.VerifyJobs
) -> None:
    path = make_gguf(tmp_path / "Tiny-Q8_0.gguf")
    downloaded(db, path)
    record = record_for(path)
    before = mf.last_check(db, record)
    assert before["verdict"] is None and before["checked_at"] is None
    assert before["files"][0]["has_recorded_hash"] is True
    wait_job(jobs.start(record))
    assert mf.last_check(db, record)["changed_since"] is False
    path.write_bytes(path.read_bytes() + b"\0")
    assert mf.last_check(db, record)["changed_since"] is True


# ---------------------------------------------------------------------------
# Tags and notes
# ---------------------------------------------------------------------------


def test_tags_are_cleaned_and_bounded() -> None:
    assert clean_tags(["  Coding ", "coding", "long  context", ""]) == ("coding", "long context")
    for bad in (["a,b"], ["a\nb".replace("\n", "\x07")], ["x" * 41], [str(i) for i in range(33)]):
        with pytest.raises(BadRequestError):
            clean_tags(bad)


def test_notes_change_only_what_is_named(db: Database) -> None:
    notes = ModelNotes(db)
    notes.save("m", tags=["a", "b"], note="first")
    changed = notes.change("m", add_tags=["C"], remove_tags=["a"])
    assert changed.tags == ("b", "c") and changed.note == "first"
    assert notes.change("m", note="").tags == ("b", "c")
    assert notes.tag_counts(["m", "gone"]) == {"b": 1, "c": 1}
    assert notes.change("m", tags=[]).empty and notes.all() == {}, "nothing left, no row"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A file that was moved to another library folder
# ---------------------------------------------------------------------------

TINY = Path("pub") / "Tiny-GGUF" / "Tiny-Q8_0.gguf"


@pytest.mark.parametrize("pruned", [False, True])
def test_a_copy_damaged_by_a_move_is_found(tmp_path: Path, db: Database, pruned: bool) -> None:
    """The hash was filed under the old drive, so the damage passed as "no recorded hash"."""
    from studioforge.core.downloader import completed_download_index, file_integrity

    roots = [tmp_path / "a", tmp_path / "b"]
    old = make_gguf(roots[0] / TINY)
    downloaded(db, old)
    expected = sha(old)
    if pruned:
        mf.remember_hashes(db)
        db.execute_write("DELETE FROM downloads")
    new = roots[1] / TINY
    new.parent.mkdir(parents=True)
    old.rename(new)
    jobs = mf.VerifyJobs(db, roots=lambda: roots)
    try:
        assert wait_job(jobs.start(record_for(new))).to_dict()["verdict"] == "verified"
        listed = file_integrity(record_for(new), completed_download_index(db, roots))[0]
        assert listed["sha256"] == expected
        assert listed["verified"] == "length-only", "nobody hashed it since the move"

        damaged = bytearray(new.read_bytes())
        damaged[-1] ^= 0xFF
        new.write_bytes(damaged)
        job = wait_job(jobs.start(record_for(new)))
    finally:
        jobs.close()
    assert job.to_dict()["verdict"] == "damaged" and str(job.files[0].detail).startswith(
        "differs from what was downloaded to a: damaged in the move, or another version"
    )
    assert str(tmp_path) not in str(job.files[0].detail)
    last = mf.last_check(db, record_for(new), roots)
    assert last["verdict"] == "damaged" and last["files"][0]["has_recorded_hash"] is True


def test_a_hash_is_not_borrowed_from_a_different_file(tmp_path: Path, db: Database) -> None:
    roots = [tmp_path / "a", tmp_path / "b", tmp_path / "c"]
    first = make_gguf(roots[0] / TINY)
    downloaded(db, first)
    new = make_gguf(roots[2] / TINY)
    assert mf.recorded_hashes(db, roots).find(new)["sha256"] == sha(first)
    assert mf.recorded_hashes(db).find(new) == {}, "not in a library folder"
    other_name = make_gguf(roots[2] / "pub" / "Other-GGUF" / "Tiny-Q8_0.gguf")
    assert mf.recorded_hashes(db, roots).find(other_name) == {}

    # Two old places that disagree: neither may call this file damaged.
    downloaded(db, make_gguf(roots[1] / TINY), id="other", sha256="0" * 64)
    assert mf.recorded_hashes(db, roots).find(new) == {}

    db.execute_write("DELETE FROM downloads WHERE id = 'other'")
    new.write_bytes(new.read_bytes() + b"x")
    assert mf.recorded_hashes(db, roots).find(new) == {}, "another size is another file"


@pytest.mark.parametrize("pruned", [False, True])
def test_the_hash_goes_to_the_copy_that_stays(client: Any, tmp_path: Path, pruned: bool) -> None:
    """Both drives have the model; deleting the first copy forgot the hash of both."""
    import shutil

    state = client.app.state
    first = tmp_path / "models" / TINY
    second = tmp_path / "unplugged" / TINY
    second.parent.mkdir(parents=True)
    shutil.copyfile(first, second)
    downloaded(state.db, first)
    expected = sha(first)
    if pruned:
        mf.remember_hashes(state.db)
        state.db.execute_write("DELETE FROM downloads")
    client.post("/api/models/scan")
    files = {"delete_files": "true", "confirm": "true"}
    gone = client.delete(f"/api/models/{BASE}", params=files).json()
    assert gone["other_copy"] == str(second)
    client.post("/api/models/scan")
    row = mf.recorded_hashes(state.db, state.config.model_dirs()).find(second)
    assert row["sha256"] == expected and row["moved_from"] == "models"
    assert finish(client, client.post(f"/api/models/{BASE}/verify").json())["verdict"] == "verified"

    damaged = bytearray(second.read_bytes())
    damaged[-1] ^= 0xFF
    second.write_bytes(damaged)
    job = finish(client, client.post(f"/api/models/{BASE}/verify").json())
    assert job["verdict"] == "damaged"
    assert "differs from what was downloaded to models" in job["files"][0]["detail"]
    assert client.delete(f"/api/models/{BASE}", params=files).status_code == 200
    assert state.db.query("SELECT * FROM file_hashes") == []


def test_deleting_a_moved_model_forgets_its_old_place_too(client: Any, tmp_path: Path) -> None:
    """Otherwise the next file of that name is held to the hash of the deleted one."""
    state = client.app.state
    old = tmp_path / "models" / TINY
    downloaded(state.db, old)
    mf.remember_hashes(state.db)
    new = tmp_path / "unplugged" / TINY
    new.parent.mkdir(parents=True)
    old.rename(new)
    client.post("/api/models/scan")
    job = finish(client, client.post(f"/api/models/{BASE}/verify").json())
    assert job["verdict"] == "verified"
    gone = client.delete(f"/api/models/{BASE}", params={"delete_files": "true", "confirm": "true"})
    assert gone.status_code == 200, gone.text
    assert state.db.query("SELECT * FROM file_hashes") == []


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    import os

    from studioforge.core.gpu import reset_probe

    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    reset_probe()
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    for name in ("Tiny-Q8_0.gguf", "Tiny-Q4_0.gguf"):
        make_gguf(folder / name)
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models", "extra_dirs": [tmp_path / "unplugged"]},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    app = create_app(config, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as opened:
        opened.get("/api/models")
        yield opened
    reset_probe()


def finish(client: Any, job: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while job["state"] in ("queued", "running"):
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
        job = client.get(f"/api/verify/jobs/{job['job_id']}").json()
    return job


def test_verify_over_http(client: Any, tmp_path: Path) -> None:
    path = tmp_path / "models" / "pub" / "Tiny-GGUF" / "Tiny-Q8_0.gguf"
    downloaded(client.app.state.db, path)
    fresh = client.get(f"/api/models/{BASE}/verify").json()
    assert fresh["verdict"] is None and fresh["job"] is None

    started = client.post(f"/api/models/{BASE}/verify")
    assert started.status_code == 200, started.text
    job = finish(client, started.json())
    assert job["verdict"] == "verified"
    last = client.get(f"/api/models/{BASE}/verify").json()
    assert last["verdict"] == "verified" and last["checked_at"] and last["changed_since"] is False
    assert client.get("/api/verify/jobs").json()["count"] == 1

    # Cancelling a finished job is not a model delete, and changes nothing.
    assert client.delete(f"/api/verify/jobs/{job['job_id']}").json()["state"] == "completed"
    missing = client.delete("/api/verify/jobs/nope")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "job_not_found"
    assert client.post("/api/models/nope/verify").status_code == 404


def test_a_virtual_copy_is_verified_as_its_base(client: Any) -> None:
    client.app.state.registry.create_virtual_model(
        id="v/p", base_model_id=BASE, name=None, adapters=[]
    )
    assert client.post("/api/models/v/p/verify").json()["model_id"] == BASE


def test_a_delete_does_not_trip_over_a_running_verification(
    client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to unlink a file that is open, and here we have it open."""
    path = tmp_path / "models" / "pub" / "Tiny-GGUF" / "Tiny-Q8_0.gguf"
    downloaded(client.app.state.db, path)
    reading = threading.Event()
    real = mf.VerifyJob.advance

    def slow(self: mf.VerifyJob, count: int) -> None:
        real(self, count)
        reading.set()
        time.sleep(0.02)

    monkeypatch.setattr(mf, "_READ_CHUNK", 16)
    monkeypatch.setattr(mf.VerifyJob, "advance", slow)
    client.post(f"/api/models/{BASE}/verify")
    assert reading.wait(10)
    gone = client.delete(f"/api/models/{BASE}", params={"delete_files": "true", "confirm": "true"})
    assert gone.status_code == 200, gone.text
    assert not path.exists()
    assert client.app.state.db.query("SELECT * FROM file_checks") == []


def test_tags_filter_the_list_and_survive_a_rescan(client: Any) -> None:
    put = client.put(f"/api/models/{BASE}/notes", json={"tags": ["Coding", "fast"], "note": "good"})
    assert put.json()["tags"] == ["coding", "fast"]
    client.patch(f"/api/models/{OTHER}/notes", json={"add_tags": ["coding"]})
    client.post("/api/models/scan", params={"force": "true"})

    rows = {row["id"]: row for row in client.get("/api/models").json()["models"]}
    assert rows[BASE]["tags"] == ["coding", "fast"] and rows[BASE]["note"] == "good"
    assert rows[OTHER]["note"] == ""

    def listed(*tags: str) -> list[str]:
        body = client.get("/api/models", params=[("tag", tag) for tag in tags]).json()
        return [row["id"] for row in body["models"]]

    assert listed("CODING") == sorted([BASE, OTHER])
    assert listed("coding", "fast") == listed("coding,fast") == [BASE]
    assert listed("nope") == []
    assert client.get("/api/library/tags").json()["tags"][0] == {"tag": "coding", "count": 2}


def test_a_tag_is_not_a_setting(client: Any) -> None:
    """A tagged persona must keep sharing its base's server."""
    state = client.app.state
    state.registry.create_virtual_model(id="v/p", base_model_id=BASE, name=None, adapters=[])
    client.put("/api/models/v/p/notes", json={"tags": ["chat"], "note": "x"})
    assert "tags" not in client.get("/api/models/v/p/settings").json()
    record = state.registry.get("v/p")
    assert record.settings == ModelSettings()
    assert state.manager.serving_record(record).id == BASE


@pytest.mark.parametrize(
    "payload", [{"tag": ["x"]}, {"tags": "x"}, {"tags": [1]}, {"note": 5}, {"note": "x" * 4001}]
)
def test_a_wrong_notes_payload_is_refused(client: Any, payload: dict[str, Any]) -> None:
    response = client.patch(f"/api/models/{BASE}/notes", json=payload)
    assert response.status_code == 400, response.text
    assert client.get(f"/api/models/{BASE}/notes").json()["tags"] == []


def test_notes_go_with_the_files_and_stay_without_them(client: Any) -> None:
    client.put(f"/api/models/{BASE}/notes", json={"tags": ["keep"]})
    client.delete(f"/api/models/{BASE}")
    client.post("/api/models/scan")
    assert client.get(f"/api/models/{BASE}/notes").json()["tags"] == ["keep"]
    client.delete(f"/api/models/{BASE}", params={"delete_files": "true", "confirm": "true"})
    assert ModelNotes(client.app.state.db).all() == {}


def test_a_remote_caller_without_a_credential_changes_nothing(client: Any) -> None:
    remote = TestClient(client.app, base_url="http://127.0.0.1", client=("192.168.1.9", 5000))
    for method, path, body in (
        ("POST", f"/api/models/{BASE}/verify", None),
        ("PUT", f"/api/models/{BASE}/notes", {"tags": ["x"]}),
        ("PATCH", f"/api/models/{BASE}/notes", {"note": "x"}),
    ):
        response = remote.request(method, path, json=body)
        assert response.status_code == 403, (method, path, response.text)
    from studioforge.api.auth import required_scope

    assert required_scope("POST", f"/api/models/{BASE}/verify") == "admin"
    assert required_scope("PATCH", f"/api/models/{BASE}/notes") == "admin"
    assert required_scope("DELETE", "/api/verify/jobs/abc") == "admin"
    assert required_scope("GET", "/api/library/disk") == "read"


def test_disk_use_adds_up(client: Any, tmp_path: Path) -> None:
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    (folder / "Tiny-Q8_0.gguf.part").write_bytes(b"p" * 30)
    (folder / "README.md").write_bytes(b"r" * 7)
    body = client.get("/api/library/disk").json()
    size = (folder / "Tiny-Q8_0.gguf").stat().st_size
    assert {row["model_id"]: row["total_bytes"] for row in body["models"]} == {
        BASE: size,
        OTHER: size,
    }
    main, away = body["folders"]
    assert main["available"] is True and main["model_count"] == 2
    assert (main["models_bytes"], main["leftovers_bytes"], main["other_bytes"]) == (2 * size, 30, 7)
    assert main["total_bytes"] == 2 * size + 37 and main["drive_free_bytes"] > 0
    assert away["available"] is False and away["drive_free_bytes"] == 0
    assert len(body["drives"]) == 1


def test_a_shared_projector_is_counted_once_and_not_freed(tmp_path: Path) -> None:
    root = tmp_path / "models"
    projector = make_gguf(root / "p/r/mmproj-F16.gguf")
    records = [
        record_for(make_gguf(root / f"p/r/m-{quant}.gguf"), mmproj=projector, model_id=quant)
        for quant in ("Q4", "Q8")
    ]
    config = Config(data_dir=tmp_path / "d", models={"dir": root})
    report = mf.disk_use(config, records, [])
    each = records[0].size_bytes
    row = report["models"][0]
    assert row["mmproj_shared"] and row["freed_by_delete_bytes"] == each
    assert row["total_bytes"] == each + projector.stat().st_size
    assert report["models_bytes"] == 2 * each + projector.stat().st_size
    assert report["folders"][0]["other_bytes"] == 0


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


def test_the_table_filter_knows_tags_and_notes() -> None:
    from studioforge.gui import models_view as mv
    from studioforge.gui import nav

    rows = [ModelRecord(id=name, name=name, path=Path(name), quant="Q4") for name in ("a", "b")]
    notes = {"a": ModelNote(("coding",), "slow but careful")}

    def ids(**kwargs: Any) -> list[str]:
        given = {"needle": "", "chip": nav.FILTER_ALL, "loaded_ids": set(), "notes": notes}
        return [r.id for r in mv.filter_rows(rows, **{**given, **kwargs})]

    assert ids() == ["a", "b"]
    assert ids(tag="coding") == ["a"] and ids(tag="other") == []
    assert ids(needle="careful") == ["a"]


def test_the_panel_lines_say_what_is_happening() -> None:
    from studioforge.gui.tabs import model_files as tab

    assert "before this one" in tab.progress_text({"state": "queued"})
    line = tab.progress_text(
        {
            "state": "running",
            "progress": {
                "file": "x.gguf",
                "bytes_done": 2**30,
                "bytes_total": 2**31,
                "speed_bps": 2**29,
                "eta_s": 2,
            },
        }
    )
    assert "x.gguf" in line and "1.0 GiB of 2.0 GiB" in line and "2s left" in line
    assert "not available" in tab.folder_line({"path": "X", "available": False, "model_count": 3})
    assert set(tab.VERDICTS) == {
        mf.VERIFIED,
        mf.PARTLY_VERIFIED,
        mf.NO_RECORDED_HASH,
        mf.DAMAGED,
        mf.UNAVAILABLE,
    }


# ---------------------------------------------------------------------------
# sfctl
# ---------------------------------------------------------------------------


class FakeServer:
    """The client calls of the new ``sfctl models`` commands."""

    def __init__(self, verdict: str = "verified") -> None:
        self.calls: list[Any] = []
        self.polls = 0
        self.verdict = verdict

    def _job(self, state: str) -> dict[str, Any]:
        done = state == "completed"
        return {
            "job_id": "j1",
            "model_id": "m",
            "state": state,
            "verdict": self.verdict if done else None,
            "progress": {"bytes_done": 5, "bytes_total": 10, "file": "m.gguf"},
            "files": [{"file": "m.gguf", "status": "ok", "size_bytes": 10}],
        }

    async def start_verify(self, model: str) -> Any:
        self.calls.append(("start", model))
        return self._job("queued")

    async def verify_job(self, job_id: str) -> Any:
        self.polls += 1
        return self._job("completed" if self.polls > 1 else "running")

    async def verify_status(self, model: str) -> Any:
        return {**self._job("x"), "checked_at": None, "job": self._job("running")}

    async def cancel_verify(self, job_id: str) -> Any:
        self.calls.append(("cancel", job_id))
        return self._job("canceled")

    async def notes(self, model: str) -> Any:
        return {"model_id": model, "tags": ["coding"], "note": "hello"}

    async def patch_notes(self, model: str, changes: dict[str, Any]) -> Any:
        self.calls.append(changes)
        return {"model_id": model, "tags": ["a"], "note": changes.get("note", "")}

    async def models(self) -> Any:
        rows = [{"id": "m1", "tags": ["coding", "fast"]}, {"id": "m2", "tags": []}, {"id": "m3"}]
        return {"models": rows}

    async def library_disk(self) -> Any:
        rows = [
            {"model_id": f"m{i}", "files": 1, "total_bytes": 2**30, "freed_by_delete_bytes": 2**29}
            for i in range(3)
        ]
        folder = {"path": "/lib", "available": True, "drive_free_bytes": 2**40, "low": True}
        return {"models": rows, "folders": [folder, {"path": "/gone", "available": False}]}


@pytest.fixture()
def sfctl(monkeypatch: pytest.MonkeyPatch) -> Any:
    from studioforge_companion import cli
    from typer.testing import CliRunner

    monkeypatch.setattr(cli, "_VERIFY_POLL_S", 0.0)

    def call(server: FakeServer, *args: str) -> Any:
        monkeypatch.setattr(cli, "with_client", lambda work: asyncio.run(work(server)))
        return CliRunner().invoke(
            cli.app, ["--url", "http://rig:1234", "--no-color", "models", *args]
        )

    return call


def test_sfctl_verify_waits_and_its_exit_code_is_the_answer(sfctl: Any) -> None:
    good = sfctl(FakeServer(), "verify", "m", "--json")
    assert good.exit_code == 0 and json.loads(good.stdout)["verdict"] == "verified"
    honest = sfctl(FakeServer("no_recorded_hash"), "verify", "m")
    assert honest.exit_code == 0 and "nothing to compare with" in honest.stdout
    assert sfctl(FakeServer("damaged"), "verify", "m").exit_code == 1

    server = FakeServer()
    started = sfctl(server, "verify", "m", "--no-wait")
    assert started.exit_code == 0 and "j1" in started.stdout and server.polls == 0
    assert "never verified" in sfctl(FakeServer(), "verify", "m", "--last").stdout
    server = FakeServer()
    assert sfctl(server, "verify", "m", "--cancel").exit_code == 0
    assert server.calls == [("cancel", "j1")]


def test_sfctl_tags_notes_and_the_tag_filter(sfctl: Any) -> None:
    server = FakeServer()
    assert "coding" in sfctl(server, "tag", "m").stdout and server.calls == []
    sfctl(server, "tag", "m", "a", "b", "--remove", "c")
    sfctl(server, "note", "m", "good at maths")
    sfctl(server, "note", "m", "--clear")
    assert server.calls == [
        {"add_tags": ["a", "b"], "remove_tags": ["c"]},
        {"note": "good at maths"},
        {"note": ""},
    ]
    listed = sfctl(server, "list", "--tag", "Coding,fast", "--json")
    assert [row["id"] for row in json.loads(listed.stdout)["models"]] == ["m1"]


def test_sfctl_disk(sfctl: Any) -> None:
    shown = sfctl(FakeServer(), "disk", "--top", "2")
    assert shown.exit_code == 0, shown.output
    assert "1 more not shown" in shown.stdout and "not available" in shown.stdout
    assert len(json.loads(sfctl(FakeServer(), "disk", "--json").stdout)["models"]) == 3

"""The library index survives a drive that goes away, broken files and torn rows (D100).

Incident: one of two library drives dropped off the bus for a while. Windows
answers that with ``WinError 433`` (``errno 22``), which ``Path.is_dir`` *raises*
instead of answering ``False``, so the whole scan failed -- the models on the
healthy drive with it -- and a server restarted in that window came up with an
empty model list.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from studioforge.config import Config, ModelsConfig
from studioforge.core.diskspace import clear_cache, disk_report
from studioforge.core.registry import Registry
from studioforge.db import Database
from studioforge.errors import BadRequestError, ModelLoadError
from studioforge.types import AdapterAttachment, GgufMeta, ModelSettings

HOME = "pub/home-GGUF/home-Q4_K_M"
AWAY = "pub/away-GGUF/away-Q4_K_M"
SPLIT = "pub/split-GGUF/split-Q4_K_M"
LORA = "LORAs/z-GGUF/z-lora"


class Reader:
    """A metadata reader that classifies by file name and can run a hook per file."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.hook: Callable[[Path], None] | None = None

    def __call__(self, path: Path, shard_paths: Sequence[Path] | None = None) -> GgufMeta:
        self.calls.append(path.name)
        if self.hook is not None:
            self.hook(path)
        meta = GgufMeta(
            architecture="qwen3",
            n_layer=32,
            n_embd=4096,
            n_head=32,
            n_head_kv=8,
            n_ctx_train=131072,
            quant_label="Q4_K_M",
            tensor_bytes=5000,
        )
        if "mmproj" in path.name:
            return meta.model_copy(update={"is_mmproj": True, "has_vision_tensors": True})
        if "lora" in path.name:
            return meta.model_copy(update={"is_adapter": True, "architecture": "llama"})
        return meta


def put(root: Path, rel: str, size: int = 4096) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


@pytest.fixture(autouse=True)
def _no_sf_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "data" / "registry.sqlite3")
    database.migrate()
    yield database
    database.close()


@pytest.fixture()
def roots(tmp_path: Path) -> tuple[Path, Path]:
    home, away = tmp_path / "home", tmp_path / "away"
    put(home, f"{HOME}.gguf")
    put(away, f"{AWAY}.gguf")
    put(away, "pub/away-GGUF/mmproj-away-F16.gguf", 777)
    put(away, f"{SPLIT}-00001-of-00002.gguf", 3000)
    put(away, f"{SPLIT}-00002-of-00002.gguf", 2000)
    put(away, f"{LORA}.gguf")
    return home, away


@pytest.fixture()
def config(tmp_path: Path, roots: tuple[Path, Path]) -> Config:
    home, away = roots
    return Config(data_dir=tmp_path / "data", models=ModelsConfig(dir=home, extra_dirs=[away]))


@pytest.fixture()
def reader() -> Reader:
    return Reader()


@pytest.fixture()
def reg(config: Config, db: Database, reader: Reader) -> Registry:
    registry = Registry(config, db, meta_reader=reader)
    registry.scan()
    return registry


def device_gone(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Every stat under ``root`` fails the way Windows fails for a vanished drive."""
    real = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == root or root in self.parents:
            raise OSError(22, "A device which does not exist was specified", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)


# ---------------------------------------------------------------------------
# A drive that goes away
# ---------------------------------------------------------------------------


def test_a_vanished_device_does_not_fail_the_scan_or_remove_models(
    reg: Registry, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    device_gone(monkeypatch, roots[1])
    result = reg.scan()
    assert result.removed == []
    assert {AWAY, SPLIT} <= set(result.stale)
    assert reg.get(HOME) is not None and reg.get(HOME).stale is False
    kept = reg.get(AWAY)
    assert kept is not None and kept.stale and "not available" in (kept.stale_reason or "")
    assert [a.id for a in reg.adapters()] == [LORA], "adapters are kept like models"


def test_the_disk_report_degrades_for_a_vanished_device(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    device_gone(monkeypatch, roots[1])
    clear_cache()
    assert disk_report(roots[1] / "pub", 0)["path"]


def test_a_folder_that_cannot_be_listed_keeps_its_models(
    reg: Registry, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``os.walk`` skips an unreadable folder in silence, which read as "removed" --
    and the sweeper unloads a removed model."""
    real = os.scandir

    def scandir(path: Any = ".") -> Any:
        if Path(path).name == "away-GGUF":
            raise PermissionError(13, "Access is denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    result = reg.scan()
    assert result.removed == [] and AWAY in result.stale
    assert reg.get(SPLIT).stale is False


def test_a_drive_that_drops_mid_scan_removes_nothing(
    reg: Registry, roots: tuple[Path, Path], reader: Reader
) -> None:
    """The walk listed the files; the drive was gone by the time they were read."""

    def drop(path: Path) -> None:
        if path.name.startswith("home"):
            shutil.rmtree(roots[1])

    reader.hook = drop
    result = reg.scan(force=True)
    assert result.removed == []
    assert {AWAY, SPLIT} <= set(result.stale)


def test_a_restart_while_the_drive_is_away_still_knows_its_models(
    reg: Registry, config: Config, db: Database, roots: tuple[Path, Path], tmp_path: Path
) -> None:
    before = reg.get(AWAY)
    reg.save_settings(AWAY, ModelSettings(ctx_size=16384))
    reg.create_virtual_model(id="v/persona", base_model_id=AWAY, name=None, adapters=[])
    roots[1].rename(tmp_path / "unplugged")

    reader = Reader()
    fresh = Registry(config, db, meta_reader=reader)
    result = fresh.scan()

    record = fresh.get(AWAY)
    assert record is not None and record.stale and AWAY in result.stale
    assert record.settings.ctx_size == 16384
    assert record.size_bytes == before.size_bytes
    assert record.mmproj_path == before.mmproj_path and record.mmproj_bytes == 777
    assert record.capabilities.vision is True
    split = fresh.get(SPLIT)
    assert split is not None and len(split.shards) == 2 and split.size_bytes == 5000
    persona = fresh.get("v/persona")
    assert persona is not None and persona.stale and persona.mmproj_bytes == 777
    assert fresh.get(HOME).stale is False

    # It comes back: fresh again, from the cache the outage did not throw away.
    (tmp_path / "unplugged").rename(roots[1])
    reader.calls.clear()
    back = fresh.scan()
    assert back.stale == [] and back.removed == []
    assert fresh.get(AWAY).stale is False and fresh.get(AWAY).settings.ctx_size == 16384
    assert reader.calls == [], "nothing had to be re-read"


def test_a_model_on_an_absent_drive_is_refused_before_a_load(
    reg: Registry, roots: tuple[Path, Path], tmp_path: Path
) -> None:
    from studioforge.core.manager import ModelManager

    roots[1].rename(tmp_path / "unplugged")
    reg.scan()
    record = reg.get(AWAY)
    with pytest.raises(ModelLoadError) as caught:
        ModelManager._refuse_unavailable_files(record)
    assert caught.value.code == "model_files_unavailable" and caught.value.status_code == 503
    # Back again, no rescan yet: the file is what counts.
    (tmp_path / "unplugged").rename(roots[1])
    ModelManager._refuse_unavailable_files(record)


# ---------------------------------------------------------------------------
# Broken files and rows
# ---------------------------------------------------------------------------


def test_any_parser_failure_is_one_file_s_error(reg: Registry, reader: Reader) -> None:
    """A corrupt length field can ask for more memory than there is."""

    def explode(path: Path) -> None:
        if path.name.startswith("home"):
            raise MemoryError

    reader.hook = explode
    result = reg.scan(force=True)
    assert [model_id for model_id, _ in result.errors] == [HOME]
    assert reg.get(HOME).stale and not reg.get(AWAY).stale


def test_one_unreadable_setting_does_not_reset_the_others(reg: Registry, db: Database) -> None:
    db.save_model_settings(HOME, {"ctx_size": 32768, "pinned": True, "split_mode": "from-2028"})
    reg.scan()
    settings = reg.get(HOME).settings
    assert settings.ctx_size == 32768 and settings.pinned is True and settings.split_mode is None


def test_torn_rows_do_not_abort_the_scan(reg: Registry, db: Database) -> None:
    db.execute_write(
        "INSERT INTO model_settings (model_id, settings_json, updated_at) VALUES (?, ?, 0)",
        (HOME, "{torn"),
    )
    for row_id, payload in (("v/torn", "[{"), ("v/odd", '[{"scale": 1}]')):
        db.execute_write(
            "INSERT INTO virtual_models (id, base_model_id, name, adapters_json, created_at) "
            "VALUES (?, ?, ?, ?, 0)",
            (row_id, HOME, row_id, payload),
        )
    reg.scan()
    assert reg.get(HOME) is not None
    assert reg.get("v/odd") is not None and reg.get("v/torn") is None


def test_moving_the_library_root_up_a_level_does_not_break_every_scan(
    tmp_path: Path, db: Database, reader: Reader
) -> None:
    """The adapter keeps its path and changes its id, and ``path`` is unique."""
    put(tmp_path / "lib" / "Models", f"{LORA}.gguf")
    for root in (tmp_path / "lib" / "Models", tmp_path / "lib"):
        config = Config(data_dir=tmp_path / "data", models=ModelsConfig(dir=root))
        Registry(config, db, meta_reader=reader).scan()
    assert [row["id"] for row in db.list_adapters()] == [f"Models/{LORA}"]


def test_a_model_deleted_during_a_scan_stays_deleted(reg: Registry, reader: Reader) -> None:
    def delete(path: Path) -> None:
        if path.name.startswith("split"):
            reg.delete_model(HOME, delete_files=True)

    reader.hook = delete
    reg.scan(force=True)
    assert reg.get(HOME) is None


# ---------------------------------------------------------------------------
# Deleting
# ---------------------------------------------------------------------------


def test_deleting_files_on_an_absent_drive_is_refused(
    reg: Registry, db: Database, roots: tuple[Path, Path], tmp_path: Path
) -> None:
    """Every unlink "succeeded" on a missing file, and the settings went."""
    reg.save_settings(AWAY, ModelSettings(ctx_size=16384))
    roots[1].rename(tmp_path / "unplugged")
    reg.scan()
    with pytest.raises(BadRequestError) as caught:
        reg.delete_model_detailed(AWAY, delete_files=True)
    assert caught.value.code == "library_unavailable"
    assert reg.get(AWAY) is not None and db.get_model_settings(AWAY)["ctx_size"] == 16384


def test_a_model_on_a_vanished_device_can_still_be_forgotten(
    reg: Registry, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    device_gone(monkeypatch, roots[1])
    reg.scan()
    outcome = reg.delete_model_detailed(AWAY)
    assert outcome.ok and outcome.targets and reg.get(AWAY) is None


def test_a_delete_that_removed_nothing_keeps_settings_and_copies(
    reg: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg.save_settings(HOME, ModelSettings(ctx_size=16384))
    reg.create_virtual_model(id="v/persona", base_model_id=HOME, name=None, adapters=[])

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(13, "in use", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        outcome = reg.delete_model_detailed(HOME, delete_files=True)
    assert not outcome.ok
    reg.scan()
    assert reg.get(HOME).settings.ctx_size == 16384
    assert reg.get("v/persona") is not None


def test_deleting_a_linked_model_removes_the_link_not_the_weights(
    reg: Registry, roots: tuple[Path, Path]
) -> None:
    target = roots[0] / f"{HOME}.gguf"
    link = roots[0] / "links" / "linked-Q4_K_M.gguf"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this account may not create symlinks")
    reg.scan()
    outcome = reg.delete_model_detailed("links/linked-Q4_K_M", delete_files=True)
    assert outcome.ok and not link.is_symlink()
    assert target.is_file(), "the link's target belongs to another model"
    assert reg.get(HOME) is not None


# ---------------------------------------------------------------------------
# DELETE routes: what else uses it
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(config: Config, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    from studioforge.api.app import build_state, create_app
    from studioforge.core.gpu import reset_probe

    monkeypatch.setenv("SF_GPU_PROBE", "null")
    reset_probe()
    config = config.model_copy(deep=True)
    config.gui.enabled = False
    config.watchdog.enabled = False
    state = build_state(config)
    state.registry._meta_reader = Reader()
    app = create_app(config, state=state, start_background=False)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as opened:
        opened.get("/api/models")
        yield opened
    reset_probe()


FILES = {"delete_files": "true", "confirm": "true"}


def test_a_draft_model_another_model_uses_is_not_deleted(
    client: Any, monkeypatch: pytest.MonkeyPatch, roots: tuple[Path, Path]
) -> None:
    from types import SimpleNamespace

    state = client.app.state
    state.registry.save_settings(HOME, ModelSettings(draft_model_id="away-Q4_K_M"))
    refused = client.delete(f"/api/models/{AWAY}", params=FILES)
    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["code"] == "model_in_use" and error["studioforge"]["draft_for"] == [HOME]

    # Loaded, the child has the draft's file open: force does not help.
    monkeypatch.setattr(state.supervisor, "list", lambda: [SimpleNamespace(model_id=HOME)])
    loaded = client.delete(f"/api/models/{AWAY}", params={**FILES, "force": "true"})
    assert loaded.status_code == 409 and loaded.json()["error"]["code"] == "model_loaded"
    assert state.downloader._is_in_use(roots[1] / f"{AWAY}.gguf") is True
    monkeypatch.undo()

    forced = client.delete(f"/api/models/{AWAY}", params={**FILES, "force": "true"})
    assert forced.status_code == 200, forced.text


def test_an_adapter_a_virtual_model_uses_is_not_deleted(
    client: Any, roots: tuple[Path, Path]
) -> None:
    client.app.state.registry.create_virtual_model(
        id="v/lora",
        base_model_id=HOME,
        name=None,
        adapters=[AdapterAttachment(adapter_id=LORA, scale=1.0)],
    )
    params = {"delete_file": "true", "confirm": "true"}
    refused = client.delete(f"/api/adapters/{LORA}", params=params)
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["studioforge"]["used_by"] == ["v/lora"]
    assert (roots[1] / f"{LORA}.gguf").exists()
    assert client.delete(f"/api/adapters/{LORA}", params={**params, "force": "true"}).json() == {
        "adapter_id": LORA,
        "deleted": True,
    }
    assert not (roots[1] / f"{LORA}.gguf").exists()


def test_the_delete_answer_names_the_virtual_copies_that_went_with_it(client: Any) -> None:
    client.app.state.registry.create_virtual_model(
        id="v/persona", base_model_id=HOME, name=None, adapters=[]
    )
    body = client.delete(f"/api/models/{HOME}").json()
    assert body["virtual_models_removed"] == ["v/persona"]

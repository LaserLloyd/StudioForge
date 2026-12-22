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
from studioforge.core.model_files import disk_use
from studioforge.core.model_notes import ModelNotes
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
        if "mtp" in path.name:
            return meta.model_copy(update={"extra": {"mtp_only": True}})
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


def move(root: Path, other: Path, rel: str) -> Path:
    """What the script that shuffles models between the drives does."""
    (other / rel).parent.mkdir(parents=True, exist_ok=True)
    return Path(shutil.move(root / rel, other / rel))


def owned(reg: Registry) -> None:
    reg.save_settings(HOME, ModelSettings(ctx_size=16384))
    ModelNotes(reg._db).change(HOME, note="mine")
    reg.create_virtual_model(id="v/persona", base_model_id=HOME, name=None, adapters=[])


def still_owned(reg: Registry) -> None:
    record = reg.get(HOME)
    assert record is not None and record.settings.ctx_size == 16384
    assert ModelNotes(reg._db).get(HOME).note == "mine"
    assert reg.get("v/persona") is not None


def test_a_model_moved_since_the_scan_is_not_deleted(
    reg: Registry, roots: tuple[Path, Path]
) -> None:
    """The unlink "succeeded" on the empty old path, and the settings went."""
    owned(reg)
    moved = move(*roots, f"{HOME}.gguf")
    with pytest.raises(BadRequestError) as caught:
        reg.delete_model_detailed(HOME, delete_files=True)
    assert (caught.value.status_code, caught.value.code) == (409, "model_files_moved")
    assert "Rescan" in caught.value.message
    still_owned(reg)
    reg.scan()
    still_owned(reg)
    assert reg.get(HOME).path == moved


def test_a_half_moved_split_model_is_not_deleted(reg: Registry, roots: tuple[Path, Path]) -> None:
    move(roots[1], roots[0], f"{SPLIT}-00002-of-00002.gguf")
    with pytest.raises(BadRequestError) as caught:
        reg.delete_model_detailed(SPLIT, delete_files=True)
    assert caught.value.code == "model_files_moved"
    assert (roots[1] / f"{SPLIT}-00001-of-00002.gguf").is_file()


def test_a_file_that_vanishes_during_the_delete_takes_nothing_with_it(
    reg: Registry, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    owned(reg)

    def gone(self: Path, missing_ok: bool = False) -> None:
        raise FileNotFoundError(2, "No such file or directory", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", gone)
        outcome = reg.delete_model_detailed(HOME, delete_files=True)
    assert outcome.removed == [] and [p.name for p, _ in outcome.failed] == [
        f"{Path(HOME).name}.gguf"
    ]
    still_owned(reg)


def test_a_projector_stays_when_the_model_beside_it_could_not_be_deleted(
    reg: Registry, roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.unlink

    def locked(self: Path, missing_ok: bool = False) -> None:
        if self.name.startswith("away"):
            raise PermissionError(13, "in use", str(self))
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    outcome = reg.delete_model_detailed(AWAY, delete_files=True)
    assert outcome.removed == [] and len(outcome.failed) == 1
    assert (roots[1] / "pub/away-GGUF/mmproj-away-F16.gguf").is_file()


def test_settings_stay_for_the_copy_on_the_other_drive(
    reg: Registry, roots: tuple[Path, Path]
) -> None:
    owned(reg)
    twin = put(roots[1], f"{HOME}.gguf")
    outcome = reg.delete_model_detailed(HOME, delete_files=True)
    assert outcome.ok and outcome.other_copy == twin and outcome.copies_removed == []
    assert twin.is_file() and not (roots[0] / f"{HOME}.gguf").exists()
    reg.scan()
    still_owned(reg)


def test_settings_stay_for_a_copy_on_a_drive_that_is_away(
    reg: Registry, roots: tuple[Path, Path], tmp_path: Path
) -> None:
    owned(reg)
    put(roots[1], f"{HOME}.gguf")
    reg.scan()
    roots[1].rename(tmp_path / "unplugged")
    outcome = reg.delete_model_detailed(HOME, delete_files=True)
    assert outcome.other_copy is not None
    (tmp_path / "unplugged").rename(roots[1])
    reg.scan()
    still_owned(reg)


def test_a_projector_an_incomplete_sibling_needs_is_kept(
    reg: Registry, roots: tuple[Path, Path]
) -> None:
    """A split quant with a shard on the other drive is in no index, and lost its vision."""
    folder = roots[1] / "pub/away-GGUF"
    shard = put(roots[1], "pub/away-GGUF/away-Q8_0-00001-of-00002.gguf")
    reg.scan()
    assert reg.get("pub/away-GGUF/away-Q8_0") is None
    assert reg.delete_model_detailed(AWAY, delete_files=True).ok
    assert (folder / "mmproj-away-F16.gguf").is_file() and shard.is_file()


@pytest.mark.parametrize("scanned", [True, False])
def test_files_that_need_no_projector_do_not_keep_it(
    reg: Registry, roots: tuple[Path, Path], scanned: bool
) -> None:
    """It stayed for a LoRA or an MTP head, with nothing left that lists it."""
    folder = "pub/away-GGUF"
    put(roots[1], f"{folder}/style-lora.gguf")
    put(roots[1], f"{folder}/away-mtp-head.gguf")
    put(roots[1], f"{folder}/other-thing-Q4_K_M.gguf")
    put(roots[1], f"{folder}/mmproj-other-thing-F16.gguf", 555)
    if scanned:
        reg.scan()
        other = reg.get(f"{folder}/other-thing-Q4_K_M")
        assert other.mmproj_path.name == "mmproj-other-thing-F16.gguf"
    else:
        (roots[1] / folder / "other-thing-Q4_K_M.gguf").unlink()
    mine = reg.get(AWAY)
    assert mine.mmproj_path.name == "mmproj-away-F16.gguf"
    assert reg.projector_wanted_by(mine) is None
    assert reg.delete_model_detailed(AWAY, delete_files=True).ok
    assert not mine.mmproj_path.exists()
    assert (roots[1] / folder / "mmproj-other-thing-F16.gguf").is_file()


@pytest.mark.parametrize("name", ["away-Q8_0-00002-of-00002.gguf", "away-Q8_0.gguf.part"])
def test_a_kept_projector_is_named_in_the_disk_figures(
    reg: Registry, config: Config, roots: tuple[Path, Path], name: str
) -> None:
    put(roots[1], f"pub/away-GGUF/{name}")
    rows = disk_use(config, reg.all(), reg.adapters(), reg.projector_wanted_by)["models"]
    (row,) = (r for r in rows if r["model_id"] == AWAY)
    assert (row["mmproj_kept"], row["mmproj_wanted_by"]) == ("mmproj-away-F16.gguf", name)
    assert row["freed_by_delete_bytes"] == row["weights_bytes"] == 4096
    reg.delete_model_detailed(AWAY, delete_files=True)
    assert (roots[1] / "pub/away-GGUF/mmproj-away-F16.gguf").is_file()


@pytest.mark.parametrize("asked_by", ["disk use", "delete"])
def test_a_shard_seen_alone_is_not_remembered_as_the_whole_model(
    config: Config, db: Database, roots: tuple[Path, Path], asked_by: str
) -> None:
    """Opening "Disk use" while a split model arrived made the planner place it by the
    weight of its first shard, also after a restart."""

    class ByShard(Reader):
        def __call__(self, path: Path, shard_paths: Sequence[Path] | None = None) -> GgufMeta:
            meta = super().__call__(path, shard_paths)
            return meta.model_copy(update={"tensor_bytes": 1000 * len(shard_paths or [path])})

    reg = Registry(config, db, meta_reader=ByShard())
    new = "pub/away-GGUF/away-Q8_0"
    put(roots[1], f"{new}-00001-of-00002.gguf")
    reg.scan()
    if asked_by == "disk use":
        disk_use(config, reg.all(), reg.adapters(), reg.projector_wanted_by)
    else:
        assert reg.delete_model_detailed(AWAY, delete_files=True).ok
    put(roots[1], f"{new}-00002-of-00002.gguf")
    for registry in (reg, Registry(config, db, meta_reader=ByShard())):  # and after a restart
        registry.scan()
        meta = registry.get(new).meta
        assert meta is not None and meta.tensor_bytes == 2000


def test_what_is_left_of_a_split_model_can_be_deleted(
    reg: Registry, roots: tuple[Path, Path]
) -> None:
    """The advice was to rescan, which drops the model and strands its other shards."""
    first, second = (roots[1] / f"{SPLIT}-0000{n}-of-00002.gguf" for n in (1, 2))
    second.unlink()
    outcome = reg.delete_model_detailed(SPLIT, delete_files=True)
    assert outcome.ok and outcome.targets == [first.resolve()] and not first.exists()
    assert reg.get(SPLIT) is None


def test_a_lost_shard_may_be_on_the_drive_that_is_away(
    reg: Registry, roots: tuple[Path, Path], tmp_path: Path
) -> None:
    (roots[1] / f"{SPLIT}-00002-of-00002.gguf").unlink()
    roots[0].rename(tmp_path / "unplugged")
    with pytest.raises(BadRequestError) as caught:
        reg.delete_model_detailed(SPLIT, delete_files=True)
    assert caught.value.code == "model_files_moved"
    assert (roots[1] / f"{SPLIT}-00001-of-00002.gguf").is_file()


def test_the_last_quant_takes_its_projector_along(reg: Registry, roots: tuple[Path, Path]) -> None:
    put(roots[1], "pub/away-GGUF/mmproj-away-BF16.gguf.part")
    assert reg.delete_model_detailed(AWAY, delete_files=True).ok
    assert not (roots[1] / "pub/away-GGUF/mmproj-away-F16.gguf").exists()


# ---------------------------------------------------------------------------
# One model in two library folders
# ---------------------------------------------------------------------------


def real_gguf(root: Path, rel: str) -> Path:
    from tests.unit.test_gguf import llm_kv, write_gguf

    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(path, llm_kv(), [("blk.0.attn_q.weight", (64, 64), 8)])
    return path


@pytest.mark.parametrize("cut", ["first", "second", "neither"])
def test_a_copy_that_is_cut_short_does_not_hide_the_good_one(
    config: Config, db: Database, roots: tuple[Path, Path], cut: str
) -> None:
    rel = "pub/real-GGUF/real-Q8_0.gguf"
    copies = [real_gguf(root, rel) for root in roots]
    if cut != "neither":
        torn = copies[0 if cut == "first" else 1]
        torn.write_bytes(torn.read_bytes()[:-64])
    registry = Registry(config, db)
    result = registry.scan()
    record = registry.get("pub/real-GGUF/real-Q8_0")
    assert record is not None and record.path == copies[1 if cut == "first" else 0]
    assert any("duplicate model id" in text for _id, text in result.errors)


def test_a_copied_vision_model_keeps_its_projector(reg: Registry, roots: tuple[Path, Path]) -> None:
    """The second drive's projector replaced the first's, which sits beside the model."""
    put(roots[0], f"{AWAY}.gguf")
    beside = put(roots[0], "pub/away-GGUF/mmproj-away-F16.gguf", 777)
    reg.scan()
    record = reg.get(AWAY)
    assert record.path.is_relative_to(roots[0]) and record.mmproj_path == beside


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


def test_a_moved_model_is_a_409_over_http(client: Any, roots: tuple[Path, Path]) -> None:
    old = move(*roots, f"{HOME}.gguf")
    refused = client.delete(f"/api/models/{HOME}", params=FILES)
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "model_files_moved"
    assert old.is_file() and client.app.state.registry.get(HOME) is not None


def test_the_answer_names_the_copy_on_the_other_drive(
    client: Any, roots: tuple[Path, Path]
) -> None:
    twin = put(roots[1], f"{HOME}.gguf")
    body = client.delete(f"/api/models/{HOME}", params=FILES).json()
    assert body["other_copy"] == str(twin) and "virtual_models_removed" not in body


async def test_waiting_for_a_verification_does_not_block_the_event_loop(client: Any) -> None:
    import asyncio
    import threading

    from studioforge.api.mgmt_routes import delete_model_everywhere

    state = client.app.state
    let_go = threading.Event()

    class SlowJobs:
        def release(self, paths: Any) -> None:
            assert let_go.wait(10), "the event loop never got its turn"

    state.verify_jobs = SlowJobs()
    record = state.registry.get(HOME)
    deletion = asyncio.create_task(delete_model_everywhere(state, record, delete_files=True))
    await asyncio.sleep(0.05)
    assert not deletion.done()
    let_go.set()
    assert (await deletion)["failed"] == []


async def test_a_model_loaded_while_the_verification_let_go_is_not_deleted(
    client: Any, monkeypatch: pytest.MonkeyPatch, roots: tuple[Path, Path]
) -> None:
    from types import SimpleNamespace

    from studioforge.api.mgmt_routes import delete_model_everywhere

    state = client.app.state

    class Jobs:
        def release(self, paths: Any) -> None:
            monkeypatch.setattr(state.supervisor, "list", lambda: [SimpleNamespace(model_id=HOME)])

    state.verify_jobs = Jobs()
    with pytest.raises(BadRequestError) as caught:
        await delete_model_everywhere(state, state.registry.get(HOME), delete_files=True)
    monkeypatch.undo()
    assert caught.value.code == "model_loaded" and (roots[0] / f"{HOME}.gguf").is_file()


def test_the_delete_answer_names_the_virtual_copies_that_went_with_it(client: Any) -> None:
    client.app.state.registry.create_virtual_model(
        id="v/persona", base_model_id=HOME, name=None, adapters=[]
    )
    body = client.delete(f"/api/models/{HOME}").json()
    assert body["virtual_models_removed"] == ["v/persona"]

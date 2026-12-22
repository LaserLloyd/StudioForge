"""Downloader behaviour fixed in the D100 review.

* ``force`` checks every file for a loaded model before it deletes the first one;
* cancelling one of two downloads that share a projector leaves the partial the
  other still wants;
* a Resume asks about disk space again;
* a failed row still knows its partial after a restart, and an enqueue counts it;
* a library folder that is away is said in words.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from studioforge.config import Config
from studioforge.core import diskspace
from studioforge.core.downloader import _part_path
from studioforge.core.hf_search import LogicalDownload
from studioforge.db import Database
from studioforge.errors import BadRequestError
from tests.unit.test_downloader import REPO, blob, finfo, make_downloader, one

#: Nothing listens here; these tests never let a transfer start.
NO_SERVER = "http://127.0.0.1:9"
GB = 1024**3


@pytest.fixture(autouse=True)
def _roomy_disk(monkeypatch: pytest.MonkeyPatch) -> Any:
    """1 TiB free, whatever this machine has: the queue refuses to go under 10 GiB."""
    diskspace.clear_cache()
    monkeypatch.setattr(diskspace, "_usage", lambda path: (2**41, 2**40, 2**40))
    yield
    diskspace.clear_cache()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path / "data", models={"dir": tmp_path / "models"})


@pytest.fixture
def db(tmp_path: Path) -> Any:
    database = Database(tmp_path / "registry.sqlite3")
    database.migrate()
    yield database
    database.close()


@pytest.fixture
def downloader(config: Config, db: Database, monkeypatch: pytest.MonkeyPatch) -> Any:
    made = make_downloader(config, db, NO_SERVER)
    monkeypatch.setattr(made, "_launch", lambda group_id: None)
    return made


def with_projector(quant: str) -> LogicalDownload:
    weights = finfo(f"model-{quant}.gguf", 1000)
    projector = finfo("mmproj-F16.gguf", 100)
    return LogicalDownload(
        repo_id=REPO, quant=quant, files=[weights], mmproj=projector, total_bytes=1100
    )


def sized(name: str, size: int) -> LogicalDownload:
    info = finfo(name, size)
    return LogicalDownload(
        repo_id=REPO, quant=info.quant, files=[info], mmproj=None, total_bytes=size
    )


def disk_with(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr(diskspace, "_usage", lambda path: (2**41, 2**41 - free, free))


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


async def test_force_checks_every_file_before_deleting_any(downloader: Any, db: Database) -> None:
    weights = write(downloader.dest_for(REPO, "model-Q4_K_M.gguf"), b"w" * 1000)
    projector = write(downloader.dest_for(REPO, "mmproj-F16.gguf"), b"p" * 100)
    downloader.set_in_use_check(lambda path: Path(path) == projector)
    with pytest.raises(BadRequestError) as caught:
        await downloader.enqueue(with_projector("Q4_K_M"), force=True)
    assert caught.value.code == "model_loaded"
    assert weights.exists() and projector.exists()
    assert db.list_downloads() == [], "no row without a group"


async def test_force_on_a_file_another_program_holds_queues_nothing(
    downloader: Any, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(downloader.dest_for(REPO, "model-Q4_K_M.gguf"), b"w" * 1000)

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(13, "in use", str(self))

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(BadRequestError) as caught:
        await downloader.enqueue(with_projector("Q4_K_M"), force=True)
    assert caught.value.code == "dest_collision" and "another program" in caught.value.message
    assert db.list_downloads() == []


async def test_cancelling_one_quant_keeps_the_partial_the_other_wants(downloader: Any) -> None:
    first = await downloader.enqueue(with_projector("Q4_K_M"))
    second = await downloader.enqueue(with_projector("Q8_0"))
    part = write(_part_path(downloader.dest_for(REPO, "mmproj-F16.gguf")), b"p" * 60)
    await downloader.cancel(first)
    assert part.exists()
    await downloader.cancel(second)
    assert not part.exists(), "nobody wants it any more"


async def test_resume_asks_about_the_disk_again(
    downloader: Any, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    group_id = await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    await downloader.pause(group_id)
    monkeypatch.setattr(diskspace, "_usage", lambda path: (2**40, 2**40 - 5, 5))
    with pytest.raises(BadRequestError) as caught:
        await downloader.resume(group_id)
    assert caught.value.code == "insufficient_disk"
    assert downloader.group_status(group_id) == "paused", "as it was, not failed"
    assert db.list_downloads()[0]["status"] == "paused"


async def test_a_refused_resume_keeps_the_reason_of_the_failure(
    downloader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    group_id = await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    downloader._fail(downloader._files[f"{group_id}:model-Q4_K_M.gguf"], "network")
    disk_with(monkeypatch, 5)
    with pytest.raises(BadRequestError):
        await downloader.resume(group_id)
    row = downloader.group(group_id)[0]
    assert (row.status, row.error) == ("failed", "network")


async def test_resuming_a_small_download_ignores_the_paused_ones(
    downloader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paused ones write nothing; what is queued or running does."""
    big = await downloader.enqueue(sized("big-Q4_K_M.gguf", 40 * GB))
    small = await downloader.enqueue(sized("small-Q8_0.gguf", GB))
    await downloader.pause(big)
    await downloader.pause(small)
    disk_with(monkeypatch, 20 * GB)
    await downloader.resume(small)
    assert downloader.group_status(small) == "queued"
    with pytest.raises(BadRequestError) as caught:
        await downloader.resume(big)
    assert caught.value.details["queued_bytes"] == 41 * GB
    assert downloader.group_status(big) == "paused"


async def test_a_refused_enqueue_of_a_paused_download_leaves_it_paused(
    downloader: Any, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = sized("big-Q4_K_M.gguf", 40 * GB)
    group_id = await downloader.enqueue(item)
    await downloader.pause(group_id)
    disk_with(monkeypatch, 20 * GB)
    with pytest.raises(BadRequestError):
        await downloader.enqueue(item)
    assert downloader.group_status(group_id) == "paused"
    assert db.list_downloads()[0]["status"] == "paused"


async def test_force_without_room_keeps_the_old_file(
    downloader: Any, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old file was deleted first, and then the download was refused."""
    old = write(downloader.dest_for(REPO, "model-Q4_K_M.gguf"), b"w" * 1000)
    disk_with(monkeypatch, 20 * GB)
    with pytest.raises(BadRequestError) as caught:
        await downloader.enqueue(sized("model-Q4_K_M.gguf", 40 * GB), force=True)
    assert caught.value.code == "insufficient_disk"
    assert "Nothing was deleted" in caught.value.message
    assert old.read_bytes() == b"w" * 1000 and db.list_downloads() == []


async def test_force_counts_the_file_it_replaces_as_free(
    downloader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = write(downloader.dest_for(REPO, "model-Q4_K_M.gguf"), b"w" * 1000)
    disk_with(monkeypatch, 10 * GB)  # exactly the floor
    with pytest.raises(BadRequestError):
        await downloader.enqueue(sized("model-Q4_K_M.gguf", 1001), force=True)
    assert old.exists()
    group_id = await downloader.enqueue(sized("model-Q4_K_M.gguf", 1000), force=True)
    assert not old.exists() and downloader.group_status(group_id) == "queued"


async def test_a_partial_counts_as_progress_when_queued_again(downloader: Any) -> None:
    write(_part_path(downloader.dest_for(REPO, "model-Q4_K_M.gguf")), b"x" * 400)
    group_id = await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    assert downloader.group(group_id)[0].downloaded_bytes == 400
    assert downloader.queued_remaining_bytes() == 600


async def test_a_failed_row_knows_its_partial_after_a_restart(
    downloader: Any, config: Config, db: Database
) -> None:
    group_id = await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    downloader._fail(downloader._files[f"{group_id}:model-Q4_K_M.gguf"], "network")
    write(_part_path(downloader.dest_for(REPO, "model-Q4_K_M.gguf")), b"x" * 400)

    again = make_downloader(config, db, NO_SERVER)
    await again.start()
    row = again.group(group_id)[0]
    assert row.status == "failed" and row.part_bytes == 400
    await again.stop()


async def test_a_library_folder_that_is_away_is_said_in_words(downloader: Any) -> None:
    group_id = await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    state = downloader._files[f"{group_id}:model-Q4_K_M.gguf"]
    message = downloader._describe_os_error(state, OSError(22, "Invalid argument"))
    assert "not available right now" in message and "Resume" in message


async def test_a_download_to_a_vanished_device_is_refused_in_words(
    downloader: Any, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(str(config.models.dir))
    real = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == root or root in self.parents:
            raise OSError(22, "A device which does not exist was specified")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(BadRequestError) as caught:
        await downloader.enqueue(one("model-Q4_K_M.gguf", blob(1000)))
    assert caught.value.code == "library_unavailable"
    assert downloader._scan_leftovers(set()) == []

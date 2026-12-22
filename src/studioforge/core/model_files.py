"""What is known about a model's files on disk: are they intact, how big are they (D100).

**Verify on demand.** The downloader hashes a file as it arrives. Nothing ever
looked at it again, and a file adopted because it was already there is only
checked by length above 2 GiB. :class:`VerifyJobs` re-reads a model's files in
one background thread and compares them with the sha256 the repository
published. It says exactly what it could check: a file with no recorded hash gets
a structural check (the header parses and every tensor lies inside the file),
reported as ``no_recorded_hash`` -- never as verified.

**Recorded hashes** live on the download rows, and finished rows are pruned after
30 days. :func:`remember_hashes` copies them to ``file_hashes`` first.

**Disk use** (:func:`disk_use`) adds up what each model holds, what deleting it
would give back (a projector shared with another quant stays), and what else is in
each library folder.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from studioforge.config import Config
from studioforge.core import gguf
from studioforge.core.diskspace import dir_available, disk_report
from studioforge.db import Database
from studioforge.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "VerifyJob",
    "VerifyJobs",
    "carry_hashes",
    "disk_use",
    "RecordedHashes",
    "forget_files",
    "former_places",
    "last_check",
    "path_key",
    "recorded_hashes",
    "remember_hashes",
    "structural_problem",
]

#: Bytes hashed between two looks at the cancel flag: under 10 ms of work.
_READ_CHUNK: Final = 4 * 1024 * 1024
#: Window the speed (and so the ETA) is measured over.
_SPEED_WINDOW_S: Final = 5.0

#: Per file. ``ok``: the sha256 matches. ``structure_ok``: no hash is recorded and
#: the file is a complete GGUF. The rest are problems, except ``not_checked``.
FILE_OK: Final = "ok"
FILE_MISMATCH: Final = "mismatch"
FILE_STRUCTURE_OK: Final = "structure_ok"
FILE_STRUCTURE_BAD: Final = "structure_bad"
FILE_MISSING: Final = "missing"
FILE_UNREADABLE: Final = "unreadable"
FILE_NOT_CHECKED: Final = "not_checked"

#: Per model.
VERIFIED: Final = "verified"
PARTLY_VERIFIED: Final = "partly_verified"
NO_RECORDED_HASH: Final = "no_recorded_hash"
DAMAGED: Final = "damaged"
UNAVAILABLE: Final = "unavailable"


def path_key(path: Path | str) -> str:
    """One spelling per file: absolute, normalised, case-folded on Windows."""
    return os.path.normcase(os.path.normpath(str(path)))


# ---------------------------------------------------------------------------
# Recorded hashes
# ---------------------------------------------------------------------------


def remember_hashes(db: Database) -> int:
    """Copy the facts of every finished download row to ``file_hashes``.

    Called before old download rows are pruned. The newest row of a path wins:
    rows come back oldest first.
    """
    count = 0
    for row in db.list_downloads(statuses=["completed"]):
        if not row.get("dest_path"):
            continue
        db.execute_write(
            "INSERT INTO file_hashes (path_key, path, repo_id, revision, sha256, verified, "
            "size_bytes, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (path_key) DO UPDATE SET path = excluded.path, "
            "repo_id = excluded.repo_id, revision = excluded.revision, "
            "sha256 = excluded.sha256, verified = excluded.verified, "
            "size_bytes = excluded.size_bytes, recorded_at = excluded.recorded_at",
            (
                path_key(row["dest_path"]),
                str(row["dest_path"]),
                row.get("repo_id"),
                row.get("revision"),
                row.get("sha256"),
                row.get("verified"),
                row.get("total_bytes"),
                float(row.get("updated_at") or time.time()),
            ),
        )
        count += 1
    return count


class RecordedHashes(dict[str, dict[str, Any]]):
    """``{path_key: row}`` that also finds a file moved to another library folder.

    The rows know a file by its full path. Models are moved between library drives
    while the server runs, and a copy the move damaged then had "no recorded hash"
    (D100). So a file without a row of its own is judged by the row of the same
    path under another library folder, when the size is the same too.
    """

    def __init__(self, rows: Mapping[str, dict[str, Any]], roots: Iterable[Path | str]) -> None:
        super().__init__(rows)
        self._roots = _root_keys(roots)
        self._moved: dict[str, list[dict[str, Any]]] = {}
        for key, row in rows.items():
            relative = _relative_key(key, self._roots)
            if relative is not None:
                self._moved.setdefault(relative, []).append(row)

    def find(self, path: Path | str) -> dict[str, Any]:
        """The row for ``path`` (``{}`` for none); ``moved`` is set on one from another place."""
        key = path_key(path)
        own = self.get(key)
        if own is not None and path_key(_recorded_path(own)) == key:
            return own
        if own is not None:
            candidates = [own]  # carried over from a copy that was deleted
        else:
            relative = _relative_key(key, self._roots)
            candidates = self._moved.get(relative, []) if relative is not None else []
        if not candidates:
            return {}
        try:
            size = Path(path).stat().st_size
        except OSError:
            return {}
        same = [row for row in candidates if int(row.get("total_bytes") or 0) == size]
        if len({str(row.get("sha256") or "").lower() for row in same}) != 1:
            return {}  # none, or two that disagree: neither may call the file damaged
        return {**same[0], "moved": True, "moved_from": self._folder_name(same[0])}

    def _folder_name(self, row: Mapping[str, Any]) -> str:
        """The library folder a row's file was downloaded to: its name, never its path."""
        path = Path(_recorded_path(row))
        relative = _relative_key(path_key(path), self._roots)
        folder = path.parents[len(Path(relative).parts) - 1] if relative else path.parent
        return folder.name or folder.drive or "another folder"


def _recorded_path(row: Mapping[str, Any]) -> str:
    return str(row.get("dest_path") or row.get("path") or "")


def _root_keys(roots: Iterable[Path | str]) -> list[str]:
    """Longest first, so that a library folder inside another one is asked first."""
    keys = {path_key(root).rstrip("\\/") for root in roots}
    return sorted(keys, key=len, reverse=True)


def _relative_key(key: str, roots: Sequence[str]) -> str | None:
    for root in roots:
        if key.startswith(root + os.sep):
            return key[len(root) + 1 :]
    return None


def recorded_hashes(db: Database, roots: Iterable[Path | str] = ()) -> RecordedHashes:
    """``{path_key: {sha256, verified, revision, repo_id, total_bytes, ...}}``.

    The finished download rows, over what was remembered of the pruned ones.
    ``roots`` are the library folders, for :meth:`RecordedHashes.find`.
    """
    index: dict[str, dict[str, Any]] = {
        str(row["path_key"]): {**row, "total_bytes": row["size_bytes"]}
        for row in db.query("SELECT * FROM file_hashes")
    }
    for row in db.list_downloads(statuses=["completed"]):
        if row.get("dest_path"):
            index[path_key(row["dest_path"])] = row
    return RecordedHashes(index, roots)


def former_places(paths: Iterable[Path], roots: Iterable[Path]) -> list[Path]:
    """Where files being deleted may have been before a move: the same path under the
    other library folders, where nothing is now. What is recorded there is about them.
    """
    folders = [Path(root) for root in roots if dir_available(Path(root))]
    keys = _root_keys(roots)
    out: list[Path] = []
    for path in paths:
        relative = _relative_key(path_key(path), keys)
        if relative is None:
            continue
        places = (folder / relative for folder in folders)
        out += [p for p in places if path_key(p) != path_key(path) and not os.path.lexists(p)]
    return out


def carry_hashes(db: Database, copies: Mapping[Path, Path], roots: Iterable[Path]) -> None:
    """Before deleted files are forgotten: file their hashes under the copy that stays.

    ``copies`` is ``{deleted file: its copy}``. The row keeps the path the file was
    downloaded to, so the copy is still judged as one that was moved.
    """
    folders = list(roots)
    index = recorded_hashes(db, folders)
    for old, new in copies.items():
        if path_key(new) in index:
            continue
        places = [old, *former_places([old], folders)]
        row = next((index[k] for k in map(path_key, places) if k in index), None)
        if row is None:
            continue
        with contextlib.suppress(OSError):  # its drive is away: compared when it is back
            if new.stat().st_size != int(row.get("total_bytes") or 0):
                continue
        db.execute_write(
            "INSERT OR REPLACE INTO file_hashes (path_key, path, repo_id, revision, sha256, "
            "verified, size_bytes, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                path_key(new),
                _recorded_path(row),
                row.get("repo_id"),
                row.get("revision"),
                row.get("sha256"),
                row.get("verified"),
                row.get("total_bytes"),
                float(row.get("updated_at") or row.get("recorded_at") or time.time()),
            ),
        )


def forget_files(db: Database, paths: Iterable[Path | str]) -> None:
    """Drop what is recorded about files that were deleted.

    Otherwise another file put at the same path later is held to the old hash.
    """
    for path in paths:
        key = path_key(path)
        db.execute_write("DELETE FROM file_hashes WHERE path_key = ?", (key,))
        db.execute_write("DELETE FROM file_checks WHERE path_key = ?", (key,))


# ---------------------------------------------------------------------------
# Checking one file
# ---------------------------------------------------------------------------


def structural_problem(path: Path) -> str | None:
    """Why ``path`` is not a complete GGUF, or ``None`` when it is.

    Reads the header only: magic, metadata, tensor table, and that the last
    tensor ends inside the file, which is what a truncated copy fails. It cannot
    see a flipped bit in the weights; only a hash can.
    """
    try:
        parsed = gguf.read_gguf(path)
    except Exception as exc:  # noqa: BLE001 - any parser failure is the answer
        text = str(exc).replace(str(path), path.name)
        return text or type(exc).__name__
    unknown = set(parsed.unknown_ggml_types)
    size = parsed.file_size
    for tensor in parsed.tensors:
        if tensor.ggml_type in unknown:
            continue  # its size is a guess, so it proves nothing
        end = parsed.data_offset + tensor.offset + tensor.n_bytes
        if end > size:
            return (
                f"the file is cut short: tensor {tensor.name!r} ends at byte {end}, "
                f"the file has {size}"
            )
    return None


@dataclass
class FileCheck:
    """One file of a verify job, and what was found."""

    path: Path
    role: str
    size_bytes: int = 0
    status: str = FILE_NOT_CHECKED
    detail: str | None = None
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    mtime: float | None = None
    checked_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        # The name, not the path: like file_integrity, this is open to any reader.
        return {
            "file": self.path.name,
            "role": self.role,
            "size_bytes": self.size_bytes,
            "status": self.status,
            "detail": self.detail,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "checked_at": self.checked_at,
        }


def verdict_of(files: Sequence[FileCheck]) -> str | None:
    """The model's verdict from its files', or ``None`` while one is unchecked."""
    statuses = {check.status for check in files}
    if statuses & {FILE_MISMATCH, FILE_STRUCTURE_BAD}:
        return DAMAGED
    if statuses & {FILE_MISSING, FILE_UNREADABLE}:
        return UNAVAILABLE
    if not statuses or FILE_NOT_CHECKED in statuses:
        return None
    if statuses == {FILE_OK}:
        return VERIFIED
    return PARTLY_VERIFIED if FILE_OK in statuses else NO_RECORDED_HASH


def _files_of(record: Any) -> list[FileCheck]:
    mmproj = record.mmproj_path
    return [
        FileCheck(path=Path(path), role="mmproj" if path == mmproj else "model")
        for path in record.all_files
    ]


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@dataclass
class VerifyJob:
    """One background verification. States: queued, running, completed, failed, canceled."""

    job_id: str
    model_id: str
    files: list[FileCheck]
    state: str = "queued"
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    bytes_total: int = 0
    bytes_done: int = 0
    current_file: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    #: Set once the job holds no file open any more.
    closed: threading.Event = field(default_factory=threading.Event)
    samples: deque[tuple[float, int]] = field(default_factory=deque)

    @property
    def active(self) -> bool:
        return self.state in ("queued", "running")

    def advance(self, count: int) -> None:
        self.bytes_done += count
        now = time.monotonic()
        self.samples.append((now, self.bytes_done))
        while len(self.samples) > 2 and now - self.samples[0][0] > _SPEED_WINDOW_S:
            self.samples.popleft()

    def _speed(self) -> float:
        samples = list(self.samples)
        if len(samples) < 2 or samples[-1][0] <= samples[0][0]:
            return 0.0
        return (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])

    def to_dict(self) -> dict[str, Any]:
        speed = self._speed() if self.state == "running" else 0.0
        remaining = max(0, self.bytes_total - self.bytes_done)
        done = self.bytes_done / self.bytes_total if self.bytes_total else 0.0
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "state": self.state,
            "verdict": verdict_of(self.files) if self.state == "completed" else None,
            "progress": {
                "fraction": 1.0 if self.state == "completed" else round(min(1.0, done), 4),
                "bytes_done": self.bytes_done,
                "bytes_total": self.bytes_total,
                "file": self.current_file,
                "speed_bps": round(speed),
                "eta_s": round(remaining / speed, 1) if speed > 0 else None,
            },
            "files": [check.to_dict() for check in self.files],
            "error": self.error,
            "cancel_requested": self.cancel.is_set(),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class VerifyJobs:
    """A bounded job table and the one thread that works through it.

    One at a time, in order: two verifications of the same drive only make each
    other slower, and a load wants that drive too. The thread is a daemon, and
    :meth:`close` stops it, so a 60 GB file being hashed never holds up a restart.
    """

    def __init__(
        self,
        db: Database,
        *,
        limit: int = 20,
        roots: Callable[[], Iterable[Path]] = tuple,
    ) -> None:
        self._db = db
        self._library_dirs = roots
        self._limit = max(1, limit)
        self._jobs: OrderedDict[str, VerifyJob] = OrderedDict()
        self._queue: deque[VerifyJob] = deque()
        self._wake = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stopping = False

    # -- the table ---------------------------------------------------------

    def start(self, record: Any) -> VerifyJob:
        """Queue ``record`` for verification, or return the job already doing it."""
        with self._wake:
            existing = self.active_for(record.id)
            if existing is not None:
                return existing
            job = VerifyJob(uuid.uuid4().hex[:16], str(record.id), _files_of(record))
            job.bytes_total = int(record.size_bytes or 0) + int(record.mmproj_bytes or 0)
            self._jobs[job.job_id] = job
            for key in [k for k, j in self._jobs.items() if not j.active]:
                if len(self._jobs) <= self._limit:
                    break
                del self._jobs[key]
            self._queue.append(job)
            self._stopping = False
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name="sf-verify", daemon=True)
                self._thread.start()
            self._wake.notify_all()
        return job

    def get(self, job_id: str) -> VerifyJob | None:
        return self._jobs.get(job_id)

    def all(self) -> list[VerifyJob]:
        """Newest first."""
        with self._wake:
            return list(reversed(self._jobs.values()))

    def active_for(self, model_id: str) -> VerifyJob | None:
        with self._wake:
            return next(
                (j for j in self._jobs.values() if j.active and j.model_id == model_id), None
            )

    def cancel(self, job: VerifyJob) -> None:
        """Ask a job to stop. A queued one ends here; a running one within a read."""
        with self._wake:
            job.cancel.set()
            if job in self._queue:
                self._queue.remove(job)
                self._finish(job, "canceled")

    def release(self, paths: Iterable[Path], *, timeout_s: float = 5.0) -> None:
        """Cancel the jobs reading ``paths`` and wait until the files are closed.

        For a delete: Windows does not unlink a file somebody has open, and here
        that somebody would be this server.
        """
        wanted = {path_key(path) for path in paths}
        for job in self.all():
            if job.active and any(path_key(check.path) in wanted for check in job.files):
                self.cancel(job)
                job.closed.wait(timeout_s)

    def close(self) -> None:
        with self._wake:
            self._stopping = True
            for job in self._jobs.values():
                if job.active:
                    job.cancel.set()
            self._queue.clear()
            self._wake.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    # -- the thread --------------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._wake:
                while not self._queue and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    self._thread = None
                    return
                job = self._queue.popleft()
                job.state = "running"
                job.started_at = time.time()
            state, error = "completed", None
            try:
                hashes = recorded_hashes(self._db, self._library_dirs())
                for check in job.files:
                    if job.cancel.is_set():
                        break
                    self._check(job, check, hashes.find(check.path))
            except Exception as exc:  # noqa: BLE001 - the thread outlives a bad job
                state, error = "failed", f"{type(exc).__name__}: {exc}"
                log.exception("verify.failed", model_id=job.model_id, job_id=job.job_id)
            if job.cancel.is_set() and verdict_of(job.files) is None:
                state = "canceled"
            with self._wake:
                self._finish(job, state, error)
            log.info(
                "verify.finished",
                model_id=job.model_id,
                state=state,
                verdict=verdict_of(job.files),
                bytes=job.bytes_done,
            )

    def _finish(self, job: VerifyJob, state: str, error: str | None = None) -> None:
        job.current_file = None
        job.finished_at = time.time()
        job.error = error
        job.state = state
        job.closed.set()

    def _check(self, job: VerifyJob, check: FileCheck, recorded: Mapping[str, Any]) -> None:
        job.current_file = check.path.name
        check.expected_sha256 = str(recorded.get("sha256") or "").lower() or None
        try:
            stat = check.path.stat()
            check.size_bytes, check.mtime = stat.st_size, stat.st_mtime
            self._judge(
                job,
                check,
                int(recorded.get("total_bytes") or 0),
                moved_from=str(recorded.get("moved_from") or ""),
            )
        except FileNotFoundError:
            check.status, check.detail = FILE_MISSING, "the file is not there"
        except OSError as exc:
            check.status = FILE_UNREADABLE
            check.detail = f"{type(exc).__name__}: {exc.strerror or exc}"
        if check.status == FILE_NOT_CHECKED:
            return
        check.checked_at = time.time()
        if check.status in (FILE_MISMATCH, FILE_STRUCTURE_BAD):
            log.error(
                "verify.damaged_file",
                model_id=job.model_id,
                path=str(check.path),
                status=check.status,
                detail=check.detail,
            )
        with contextlib.suppress(Exception):  # a result that cannot be stored is still shown
            self._db.execute_write(
                "INSERT OR REPLACE INTO file_checks (path_key, status, detail, expected_sha256, "
                "actual_sha256, size_bytes, mtime, checked_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    path_key(check.path),
                    check.status,
                    check.detail,
                    check.expected_sha256,
                    check.actual_sha256,
                    check.size_bytes,
                    check.mtime,
                    check.checked_at,
                ),
            )

    def _judge(
        self, job: VerifyJob, check: FileCheck, recorded_size: int, *, moved_from: str = ""
    ) -> None:
        """Set ``check.status``; left at ``not_checked`` only when canceled half-way."""
        if check.expected_sha256 is None:
            problem = structural_problem(check.path)
            job.advance(check.size_bytes)
            if problem is not None:
                check.status, check.detail = FILE_STRUCTURE_BAD, problem
            else:
                check.status = FILE_STRUCTURE_OK
                check.detail = (
                    "no sha256 is recorded for this file, so only its structure was checked: "
                    "the header is readable and no tensor is cut off"
                )
            return
        if recorded_size > 0 and recorded_size != check.size_bytes:
            # A different length cannot have the same hash; no need to read it.
            job.advance(check.size_bytes)
            check.status = FILE_MISMATCH
            check.detail = (
                f"the file has {check.size_bytes} bytes, the download had {recorded_size}: it "
                "was cut short or replaced"
            )
            return
        hasher = hashlib.sha256()
        with check.path.open("rb", buffering=0) as handle:
            while block := handle.read(_READ_CHUNK):
                if job.cancel.is_set():
                    return
                hasher.update(block)
                job.advance(len(block))
        check.actual_sha256 = hasher.hexdigest()
        if check.actual_sha256 == check.expected_sha256:
            check.status, check.detail = FILE_OK, None
            return
        check.status = FILE_MISMATCH
        problem = structural_problem(check.path)
        if moved_from:
            # Found by relative path and size, which another version can share.
            check.detail = (
                f"differs from what was downloaded to {moved_from}: damaged in the move, or "
                "another version"
            ) + (f"; {problem}" if problem else "")
            return
        check.detail = "the sha256 is not the one the repository published" + (
            f"; {problem}" if problem else "; the GGUF structure is still readable"
        )


def last_check(db: Database, record: Any, roots: Iterable[Path] = ()) -> dict[str, Any]:
    """What is recorded about ``record``'s files and what their last check said.

    ``changed_since`` is true when a file's size or modification time is no
    longer what it was when it was checked: that result is about another file.
    """
    hashes = recorded_hashes(db, roots)
    rows = {str(row["path_key"]): row for row in db.query("SELECT * FROM file_checks")}
    files = _files_of(record)
    out: list[dict[str, Any]] = []
    changed = False
    for check in files:
        key = path_key(check.path)
        row = rows.get(key)
        recorded = hashes.find(check.path)
        check.expected_sha256 = str(recorded.get("sha256") or "").lower() or None
        file_changed = False
        if row is not None:
            check.status = str(row["status"])
            check.detail = row["detail"]
            check.expected_sha256 = row["expected_sha256"] or check.expected_sha256
            check.actual_sha256 = row["actual_sha256"]
            check.size_bytes = int(row["size_bytes"] or 0)
            check.checked_at = row["checked_at"]
            with contextlib.suppress(OSError):
                stat = check.path.stat()
                file_changed = (stat.st_size, stat.st_mtime) != (row["size_bytes"], row["mtime"])
        changed = changed or file_changed
        out.append(
            {
                **check.to_dict(),
                "has_recorded_hash": bool(recorded.get("sha256")),
                "changed_since": file_changed,
            }
        )
    checked = [c.checked_at for c in files if c.checked_at is not None]
    return {
        "verdict": verdict_of(files),
        # The oldest: the model has not been checked as a whole since then.
        "checked_at": min(checked) if len(checked) == len(files) and checked else None,
        "changed_since": changed,
        "files": out,
    }


# ---------------------------------------------------------------------------
# Disk use
# ---------------------------------------------------------------------------


def disk_use(
    config: Config,
    records: Iterable[Any],
    adapters: Iterable[Any],
    wanted_by: Callable[[Any], str | None] = lambda record: None,
) -> dict[str, Any]:
    """Bytes per model, per library folder and per drive. Blocking: it walks the folders.

    ``total_bytes`` is everything a model reads (weights and projector);
    ``freed_by_delete_bytes`` leaves out a projector that a delete keeps; then
    ``mmproj_kept`` is its file name and ``mmproj_wanted_by`` what needs it
    (``wanted_by`` is :meth:`Registry.projector_wanted_by`).
    A folder's ``other_bytes`` is what is in it and belongs to no listed model,
    adapter or unfinished download: files the scan could not use, and anything
    else kept there. Sizes of a folder that is away are the last known ones.
    """
    from studioforge.core.downloader import _leftover_kind

    folders = [Path(folder) for folder in config.model_dirs()]
    real = [record for record in records if not record.is_virtual]
    projector_users: dict[str, int] = {}
    for record in real:
        if record.mmproj_path is not None:
            key = path_key(record.mmproj_path)
            projector_users[key] = projector_users.get(key, 0) + 1

    owned: dict[str, tuple[str, int]] = {}  # path key -> (kind, bytes)
    models: list[dict[str, Any]] = []
    for record in real:
        weights = 0
        files = list(record.shards) if record.shards else [record.path]
        for path in files:
            size = _size(path, fallback=int(record.size_bytes or 0) // len(files))
            owned[path_key(path)] = ("models", size)
            weights += size
        projector, shared, wanted = 0, False, None
        if record.mmproj_path is not None:
            key = path_key(record.mmproj_path)
            projector = _size(record.mmproj_path, fallback=int(record.mmproj_bytes or 0))
            shared = projector_users[key] > 1
            wanted = wanted_by(record)
            owned[key] = ("models", projector)
        folder = _folder_of(record.path, folders)
        models.append(
            {
                "model_id": record.id,
                "folder": str(folder) if folder is not None else None,
                "weights_bytes": weights,
                "mmproj_bytes": projector,
                "mmproj_shared": shared,
                "total_bytes": weights + projector,
                "mmproj_kept": record.mmproj_path.name if shared or wanted else None,
                "mmproj_wanted_by": wanted,
                "freed_by_delete_bytes": weights + (0 if shared or wanted else projector),
                "files": len(record.all_files),
                "available": folder is not None and dir_available(folder),
            }
        )
    for adapter in adapters:
        owned.setdefault(
            path_key(adapter.path), ("adapters", _size(adapter.path, int(adapter.size_bytes or 0)))
        )

    rows: list[dict[str, Any]] = []
    for folder in folders:
        sums = {"models": 0, "adapters": 0, "leftovers": 0, "other": 0}
        for key, (kind, size) in owned.items():
            if _folder_of(Path(key), folders) == folder:
                sums[kind] += size
        available = dir_available(folder)
        if available:
            for path, size in _walk_files(folder, folders):
                if path_key(path) not in owned:
                    sums["leftovers" if _leftover_kind(path.name) else "other"] += size
        report = disk_report(folder, 0)
        rows.append(
            {
                "path": str(folder),
                "available": available,
                "error": report["error"] if available else "the folder is not available right now",
                "drive": report["drive"],
                "drive_total_bytes": report["total_bytes"] if available else 0,
                "drive_free_bytes": report["free_bytes"] if available else 0,
                "low": bool(report["low"]) and available,
                "model_count": sum(1 for row in models if row["folder"] == str(folder)),
                "models_bytes": sums["models"],
                "adapters_bytes": sums["adapters"],
                "leftovers_bytes": sums["leftovers"],
                "other_bytes": sums["other"],
                "total_bytes": sum(sums.values()),
            }
        )
    drives: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["available"]:
            drives.setdefault(
                row["drive"],
                {
                    "drive": row["drive"],
                    "total_bytes": row["drive_total_bytes"],
                    "free_bytes": row["drive_free_bytes"],
                    "low": row["low"],
                },
            )
    models.sort(key=lambda row: (-row["total_bytes"], row["model_id"]))
    return {
        "models": models,
        "folders": rows,
        # Once each: two library folders on one drive share its free space.
        "drives": list(drives.values()),
        "models_bytes": sum(size for kind, size in owned.values() if kind == "models"),
        "library_bytes": sum(row["total_bytes"] for row in rows),
        "free_bytes": sum(drive["free_bytes"] for drive in drives.values()),
    }


def _size(path: Path, fallback: int) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return fallback


def _folder_of(path: Path, folders: Sequence[Path]) -> Path | None:
    """The library folder ``path`` is in; the innermost one when they are nested."""
    target = Path(path_key(path))
    hits = [folder for folder in folders if target.is_relative_to(path_key(folder))]
    return max(hits, key=lambda folder: len(folder.parts), default=None)


def _walk_files(folder: Path, folders: Sequence[Path]) -> Iterable[tuple[Path, int]]:
    """Every file under ``folder`` with its size, leaving out other library folders inside it."""
    others = {path_key(other) for other in folders} - {path_key(folder)}
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames[:] = [d for d in dirnames if path_key(Path(dirpath) / d) not in others]
        for name in filenames:
            path = Path(dirpath) / name
            with contextlib.suppress(OSError):
                yield path, path.lstat().st_size

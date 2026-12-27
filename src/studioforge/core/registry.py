"""The model registry: turn a directory of GGUF files into addressable models.

Responsibilities
----------------

* Walk the configured model directories and build one :class:`ModelRecord` per
  *logical* model -- collapsing multi-part shards into a single record and
  attaching vision projectors (``mmproj``) to the base model they belong to.
* Give every model a **stable identifier** that survives restarts, re-scans and
  file-timestamp churn, plus a set of short aliases so clients that hardcode
  LM Studio-style names still resolve.
* Track GGUF LoRA adapters and *virtual* models (a base plus an adapter set,
  selectable by name through the OpenAI API).
* Cache parsed GGUF metadata in SQLite so a library of 60 GB+ files does not
  get re-parsed on every startup.

Design notes worth knowing before editing
-----------------------------------------

**Why the ID is a relative path, not a hash.** OpenClaw (and every other
client) persists the selected model id in its own config. A content hash would
change when a file is re-downloaded; an mtime-derived id would change when a
backup tool touches the file; an auto-increment id would change when the
library is re-indexed on another machine. The path relative to the model
directory is the only thing that is both human-readable and genuinely stable,
so that is the id: POSIX separators, ``.gguf`` stripped, and the
``-00001-of-0000N`` shard suffix stripped so a model does not change its name
when it is re-quantised into a different number of parts.

**Why mmproj pairing has four rules.** There is no standard for naming a
vision projector. The wild contains at least ``mmproj-<base>.gguf`` (prefix),
``<base>-mmproj-<quant>.gguf`` (infix), ``<base>.mmproj-<quant>.gguf``
(suffix), and a bare ``mmproj-F32.gguf`` that shares *nothing* with the base
name. A single heuristic cannot cover all four without also mis-pairing, so
the rules are tried in decreasing order of confidence and the weakest one
(directory arity) only fires when the directory is unambiguous.

**Why the cache key is (path + parser version, mtime, size).** Hashing a 60 GB
file to detect change costs more than re-parsing it. mtime alone is fooled by a
restore that preserves timestamps; size alone is fooled by an equal-size
re-quant. Together they are cheap and wrong only in contrived cases -- and
``scan(force=True)`` exists for those. What they cannot detect is a change to
the *parser*: see :func:`_cache_key`.
"""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from studioforge.config import Config
from studioforge.core import gguf
from studioforge.core.diskspace import dir_available
from studioforge.core.model_defaults import (
    ModelDefault,
    defaults_for,
    find_default,
    read_defaults,
    shipped_defaults,
)
from studioforge.core.model_files import path_key, structural_problem
from studioforge.core.model_notes import ModelNotes
from studioforge.db import Database
from studioforge.errors import BadRequestError, ModelNotFoundError
from studioforge.logging import get_logger
from studioforge.types import (
    AdapterAttachment,
    AdapterRecord,
    GgufMeta,
    ModelCapabilities,
    ModelKind,
    ModelRecord,
    ModelSettings,
    VirtualPreset,
    validate_chat_template_file,
)

log = get_logger(__name__)

#: Signature of the injectable GGUF metadata reader. Positional so tests can
#: substitute a plain function without mirroring ``read_meta``'s keyword-only
#: ``shard_paths`` parameter.
MetaReader = Callable[[Path, "Sequence[Path] | None"], GgufMeta]

#: ``<base>-00003-of-00007`` as written by ``llama-gguf-split``.
_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})$")

#: The ``mmproj`` token plus the separators glued to it, so the token can be
#: excised and the remaining name compared against a base model's name.
_MMPROJ_TOKEN_RE = re.compile(r"(?P<pre>[-._ ])?mmproj(?P<post>[-._ ])?", re.IGNORECASE)

#: Trailing ``-GGUF`` on a HuggingFace repo directory is packaging noise, not
#: part of the model's name; strip it when deriving the short alias.
_REPO_SUFFIX_RE = re.compile(r"[-_.]g+uf+$", re.IGNORECASE)

_EMBEDDING_NAME_RE = re.compile(r"embedding|embeddings|-embed\b|_embed\b|\bembed-", re.IGNORECASE)
_RERANK_NAME_RE = re.compile(r"rerank", re.IGNORECASE)

#: Architectures that are embedding-only regardless of what the filename says.
_EMBEDDING_ARCHS: frozenset[str] = frozenset(
    {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "gte", "roberta", "xlm-roberta"}
)

#: Minimum shared-prefix length (absolute, and as a fraction of the base name)
#: before an mmproj is considered to belong to a base model. Low enough to
#: catch ``<base>.mmproj-f16`` and high enough that ``mmproj-F32`` never
#: accidentally latches onto a model beginning with "F".
_MIN_PREFIX_CHARS = 4
_MIN_PREFIX_FRACTION = 0.25

_SKIP_DIR_PREFIXES = (".", "__")

#: Download debris next to a model file: a partial transfer, and a wrong file
#: the downloader moved aside (``<file>.corrupt-<stamp>``, never deleted by it).
PART_SUFFIX = ".part"
CORRUPT_MARKER = ".corrupt-"
#: The exact tail the downloader's quarantine appends (``.corrupt-YYYYmmdd-HHMMSS``,
#: plus ``-n`` when that second is taken). Anchored: a file that merely contains
#: ``.corrupt-`` in its name is somebody's file, not debris.
CORRUPT_TAIL_RE = re.compile(r"\.corrupt-\d{8}-\d{6}(?:-\d+)?")


def base_stem(file_name: str) -> str:
    """A GGUF file name without its extension and without any shard suffix.

    ``Model-Q8_0-00001-of-00003.gguf`` -> ``Model-Q8_0``. The last segment of
    every model id (see :func:`model_id_for`).
    """
    stem = Path(file_name).stem
    shard = _SHARD_RE.match(stem)
    return shard.group("base") if shard is not None else stem


def model_id_for(model_dir: Path, path: Path, stem: str | None = None) -> str:
    """The registry id of the model whose (first) file is ``path``.

    The path relative to the model directory, POSIX-separated, with the
    extension and any shard suffix stripped: ``publisher/repo/Model-Q8_0``.
    See the module docstring for why this, and not a hash, is the id. Shared
    by the scanner and by the downloader, which reports the id a download will
    have before its first byte arrives -- one rule, so the two cannot drift.
    """
    try:
        rel = path.relative_to(model_dir)
    except ValueError:  # pragma: no cover - callers guarantee containment
        rel = Path(path.name)
    return "/".join([*rel.parts[:-1], stem if stem is not None else base_stem(path.name)])


@dataclass(slots=True)
class ModelDeletion:
    """What :meth:`Registry.delete_model_detailed` did, file by file.

    ``targets`` are the model's own files (what a dry run lists). With files
    deleted, ``removed`` holds every path that is gone -- model files, download
    debris, emptied folders -- and ``failed`` every path that could not be
    removed with the reason. Nothing is ever reported removed that is still
    there.
    """

    model_id: str
    targets: list[Path] = field(default_factory=list)
    removed: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)
    files_deleted: bool = False
    #: The virtual copies that went with their base.
    copies_removed: list[str] = field(default_factory=list)
    #: The same model under another library folder: it stays, and so do the
    #: settings, notes and virtual copies (D100).
    other_copy: Path | None = None

    @property
    def ok(self) -> bool:
        return not self.failed


class ScanStoppedError(RuntimeError):
    """A scan gave up because the server is stopping; nothing of it was kept."""


@dataclass(slots=True)
class ScanResult:
    """Outcome of one :meth:`Registry.scan`."""

    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    #: Models whose file is still on disk but failed to parse this time, so the
    #: previous record was kept instead of being dropped. See
    #: :meth:`Registry.scan`.
    stale: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def total(self) -> int:
        return len(self.added) + self.unchanged


@dataclass(slots=True)
class _Entry:
    """One GGUF file on disk, classified and with its metadata resolved."""

    model_id: str
    stem: str
    path: Path
    model_dir: Path
    shards: list[Path]
    size_bytes: int
    mtime: float
    meta: GgufMeta
    publisher: str | None
    repo: str | None


def _default_meta_reader(path: Path, shard_paths: Sequence[Path] | None = None) -> GgufMeta:
    """Adapter around :func:`gguf.read_meta`'s keyword-only shard parameter."""
    return gguf.read_meta(path, shard_paths=shard_paths)


def _common_prefix_len(left: str, right: str) -> int:
    left_cf, right_cf = left.casefold(), right.casefold()
    limit = min(len(left_cf), len(right_cf))
    index = 0
    while index < limit and left_cf[index] == right_cf[index]:
        index += 1
    return index


def _mmproj_core(stem: str) -> str:
    """``stem`` with the ``mmproj`` token (and one glued separator) removed."""
    match = _MMPROJ_TOKEN_RE.search(stem)
    if match is None:
        return stem
    before = stem[: match.start()]
    after = stem[match.end() :]
    if before and after:
        separator = match.group("pre") or match.group("post") or "-"
        return f"{before}{separator}{after}"
    return before or after


def _file_size(path: Path | None) -> int:
    """Size of a file, or 0 when absent.

    The projector size is captured at scan time so the planner never touches
    the filesystem while deciding placement.
    """
    if path is None:
        return 0
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _cache_key(path: Path) -> str:
    """SQLite key for one file's parsed metadata: the path plus a parser version.

    ``(mtime, size)`` already guards the *file* side of the cache. The parser
    side had no guard at all: after this module learns to read a new GGUF key,
    every already-registered model would keep serving metadata parsed without
    it -- forever, since nothing about the file changed. That is a silent
    failure of exactly the kind the planner cannot survive (a Qwen3.5 charged 4x
    its real KV, with no sign anything was stale). Folding
    :data:`gguf.META_FORMAT_VERSION` into the key means a bump invalidates every
    row at once, and the next ordinary ``scan()`` re-reads the headers.

    Rows under an older key are not in ``cache_keep``, so ``prune_cache`` drops
    them at the end of that same scan; the cache does not grow a version's worth
    of dead rows.
    """
    return f"{path}#meta{gguf.META_FORMAT_VERSION}"


def _is_under(path: Path, root: Path) -> bool:
    """Whether ``path`` lies under ``root``; neither has to exist or be readable.

    Compared as written first: ``resolve`` raises on a drive that dropped off
    the bus (WinError 433), and that is the case this is asked about most.
    """
    if Path(os.path.normcase(path)).is_relative_to(Path(os.path.normcase(root))):
        return True
    try:
        return path.resolve(strict=False).is_relative_to(root.resolve(strict=False))
    except (OSError, ValueError):
        return False


def _better_copy(first: _Entry, second: _Entry) -> tuple[_Entry, _Entry]:
    """``(the copy to use, the other)`` of one model found under two library folders.

    The first folder's, as always, unless that one is cut short and the second is
    not: while a model is being copied between drives, the unfinished file has a
    readable header and used to hide the good one (D100). Read only for duplicates.
    """

    def whole(entry: _Entry) -> bool:
        return all(structural_problem(path) is None for path in entry.shards)

    if not whole(first) and whole(second):
        return second, first
    return first, second


def _root_over(path: Path, roots: Sequence[Path]) -> Path | None:
    """The first of ``roots`` that ``path`` lies under, or ``None``."""
    return next((root for root in roots if _is_under(path, root)), None)


def _exists(path: Path) -> bool:
    """Whether ``path`` is there; "cannot tell" (a device error) counts as there."""
    try:
        return path.exists()
    except OSError:
        return True


def _attachments_from(model_id: str, rows: Any) -> list[AdapterAttachment]:
    """The adapter attachments of a stored virtual model, skipping unreadable ones.

    This runs inside every scan: one torn row must not take the whole index with it.
    """
    out: list[AdapterAttachment] = []
    for row in rows if isinstance(rows, list) else []:
        try:
            out.append(AdapterAttachment.model_validate(row))
        except ValidationError as exc:
            log.warning("registry.attachment_invalid", model_id=model_id, error=str(exc))
    return out


def _unavailable_reason(folder: Path) -> str:
    return (
        f"model directory {folder} is not available right now; rescan the library once it is back"
    )


def _newest_mtime(paths: Sequence[Path], *, fallback: float) -> float:
    """Newest mtime across a logical model's files.

    A multi-part download finishes on its LAST shard, so keying recency off
    shard 1 would rank a just-downloaded 2-part model by when its first part
    landed. Taking the max is what makes "recently downloaded" honest.
    """
    newest = fallback
    for path in paths:
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def _id_conflict(model_id: str, holder_id: str, what: str) -> BadRequestError:
    """409 ``model_id_conflict``: the new virtual id collides with *holder_id*."""
    return BadRequestError(
        f"id {model_id!r} collides with {what} ({holder_id!r})",
        param="id",
        code="model_id_conflict",
        status_code=409,
        details={"colliding_model_id": holder_id, "id": model_id},
    )


class Registry:
    """In-memory model index backed by the filesystem and SQLite.

    Thread-safety: the record/alias maps are guarded by a re-entrant lock
    because :meth:`scan` runs on a worker thread while the HTTP API reads
    :meth:`all`/:meth:`resolve` concurrently. The lock is held only around map
    mutation -- never across filesystem or GGUF parsing work.
    """

    def __init__(
        self,
        config: Config,
        db: Database,
        *,
        meta_reader: MetaReader | None = None,
    ) -> None:
        self._config = config
        self._db = db
        self._meta_reader: MetaReader = meta_reader or _default_meta_reader
        self._lock = threading.RLock()
        #: One scan at a time (D100). Two overlapping scans used to commit in
        #: whichever order they finished, so a slow one that had walked the
        #: disk *before* a download landed could take the new model out again.
        self._scan_lock = threading.Lock()
        #: Set by :meth:`stop_scan`: the scan under way ends at the next file.
        self._stop_scan = threading.Event()
        #: Ids deleted while a scan was running; that scan must not re-enter them.
        self._deleted_in_scan: set[str] = set()
        self._models: dict[str, ModelRecord] = {}
        self._model_defaults: list[ModelDefault] | None = None
        #: Asks for the cards of this machine; set by the server. Without it a default
        #: made for certain cards does not apply.
        self.read_cards: Callable[[], Sequence[tuple[int, str]]] | None = None
        self._cards: list[tuple[int, str]] = []
        self._followed: dict[str, ModelDefault] = {}
        self._aliases: dict[str, str] = {}
        self._adapters: dict[str, AdapterRecord] = {}
        self._adapters_loaded = False
        self._last_scan_at: float | None = None
        #: The alias collisions already warned about, as ``(kept, dropped,
        #: aliases)``. See :meth:`_rebuild_aliases` (D69 §16).
        self._alias_collisions_warned: set[tuple[str, str, tuple[str, ...]]] = set()
        #: Instance records GPU leases created (D91), by id: in memory only,
        #: re-entered into the index after every scan while their base stands.
        self._ephemeral: dict[str, ModelRecord] = {}

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan(self, *, force: bool = False) -> ScanResult:
        """Walk the model directories and rebuild the index.

        One bad file never aborts the scan: parse failures land in
        :attr:`ScanResult.errors`, because a library of forty models must not
        become unusable because one download truncated.

        **A parse failure does not remove a known model.** If the file is still
        on disk, the record from the previous scan is carried over and marked
        ``stale``. A model that disappears from the catalogue and comes back
        minutes later is one of the worst failure modes there is: the load
        fails with "model not found", the client's saved model id looks wrong,
        and by the time anyone investigates the file parses fine again. Files
        genuinely get locked mid-write, by antivirus, or by a sync client, so
        the transient case is the common one. Only a model whose file is gone
        is dropped.

        ``force=True`` re-parses every file (ignoring the metadata cache) but
        keeps the same stickiness: forcing a re-read is how a user fixes bad
        cached metadata, and it should not double as "delete anything that
        happens to be locked right now". Removal is
        :meth:`delete_model`'s job, which is explicit.
        """
        with self._scan_lock:
            with self._lock:
                self._deleted_in_scan.clear()
            return self._scan(force=force)

    def stop_scan(self, *, timeout_s: float = 10.0) -> bool:
        """End a scan that is under way, for a server that stops; ``True`` when none is left.

        It gives up between two files and before it writes its result, so the index and
        the database keep what the last finished scan left. A later scan runs normally.
        """
        self._stop_scan.set()
        try:
            if not self._scan_lock.acquire(timeout=timeout_s):
                return False
            self._scan_lock.release()
            return True
        finally:
            self._stop_scan.clear()

    def _refuse_if_stopping(self) -> None:
        if self._stop_scan.is_set():
            raise ScanStoppedError("the library scan was stopped because the server is stopping")

    def _scan(self, *, force: bool) -> ScanResult:
        """The body of :meth:`scan`. Caller holds the scan lock."""
        started = time.perf_counter()
        result = ScanResult()

        files, missing = self._walk()
        entries, mmprojs, adapters, cache_keep, failures = self._classify(
            files, result, force=force
        )
        # Looked at again after the parse: a drive that dropped half-way through
        # makes every later file "not there", and that is not a removal.
        missing += [
            root
            for root in map(Path, self._config.model_dirs())
            if root not in missing and not dir_available(root)
        ]
        self._refuse_if_stopping()
        self._refresh_cards()
        remembered = self._entries_from_cache(missing, cache_keep) if missing else {}
        pairs = self._pair_mmproj(entries, mmprojs)

        records: dict[str, ModelRecord] = {}
        for entry in entries.values():
            records[entry.model_id] = self._build_record(entry, pairs.get(entry.model_id))

        self._ensure_adapters()
        with self._lock:
            # Read under the lock: a settings save that landed between this read
            # and the swap below used to be undone in memory until the next scan.
            saved_settings = self._db.all_model_settings()
            for model_id in self._deleted_in_scan & set(records):
                if not _exists(Path(records[model_id].path)):
                    del records[model_id]
            previous = self._models
            self._carry_over_stale(previous, records, failures, result)
            self._carry_over_unreachable(previous, records, missing, result)
            self._add_remembered(remembered, records, missing, result)
            adapters += self._unreachable_adapters(adapters, missing)
            for model_id, record in records.items():
                old = previous.get(model_id)
                if old is not None and not old.is_virtual:
                    # added_at/last_used_at are session facts, not file facts:
                    # a re-scan must not make every model look brand new.
                    record.added_at = old.added_at
                    record.last_used_at = old.last_used_at
                record.settings = self._settings_from(model_id, saved_settings)
            result.added = sorted(k for k in records if k not in previous)
            result.removed = sorted(
                k for k, v in previous.items() if k not in records and not v.is_virtual
            )
            result.unchanged = sum(1 for k in records if k in previous)

            self._models = records
            self._adapters = {a.id: a for a in adapters}
            self._adapters_loaded = True
            self._load_virtual_models(saved_settings)
            self._restore_ephemeral()
            self._rebuild_aliases()
            self._last_scan_at = time.time()

        for adapter in adapters:
            try:
                self._db.save_adapter(adapter.model_dump())
            except (sqlite3.Error, OverflowError) as exc:
                # The row is a cache of what this scan just found; losing it
                # must not fail a scan whose index is already in place.
                log.warning("registry.adapter_not_saved", adapter_id=adapter.id, error=str(exc))
        self._db.prune_cache(cache_keep)

        result.duration_s = time.perf_counter() - started
        log.info(
            "registry.scan",
            models=len(records),
            adapters=len(adapters),
            added=len(result.added),
            removed=len(result.removed),
            errors=len(result.errors),
            stale=len(result.stale),
            duration_s=round(result.duration_s, 3),
            force=force,
        )
        return result

    def _carry_over_stale(
        self,
        previous: dict[str, ModelRecord],
        records: dict[str, ModelRecord],
        failures: dict[str, tuple[Path, str]],
        result: ScanResult,
    ) -> None:
        """Keep known models whose file still exists but would not parse.

        Caller holds the lock. A failure for a model we have never seen is left
        alone -- there is nothing to carry over, and it stays in
        ``result.errors`` exactly as before.
        """
        for model_id, (path, error) in failures.items():
            if model_id in records:
                continue
            old = previous.get(model_id)
            if old is None or old.is_virtual:
                continue
            try:
                still_there = path.exists()
            except OSError:  # pragma: no cover - unreadable mount
                still_there = True
            if not still_there:
                continue
            old.stale = True
            old.stale_reason = error
            records[model_id] = old
            result.stale.append(model_id)
            log.warning(
                "registry.kept_stale_record",
                model_id=model_id,
                path=str(path),
                error=error,
                hint=(
                    "the file is still on disk but could not be read this scan; "
                    "keeping the previously indexed model rather than removing it"
                ),
            )

    def _carry_over_unreachable(
        self,
        previous: dict[str, ModelRecord],
        records: dict[str, ModelRecord],
        missing_roots: Sequence[Path],
        result: ScanResult,
    ) -> None:
        """Keep every known model whose root directory is not there right now.

        Caller holds the lock. This is the "unreachable, not removed"
        distinction: a model is *removed* only when its root was walked and
        the file was not in it. A model under a root that could not be walked
        at all is carried over as ``stale`` with a reason naming the root, so
        the index, ``/v1/models`` and the TTL sweeper all keep treating it as
        the model it still is until the drive comes back.
        """
        if not missing_roots:
            return
        roots = [Path(root) for root in missing_roots]
        for model_id, old in previous.items():
            if model_id in records or old.is_virtual:
                continue
            under = _root_over(Path(old.path), roots)
            if under is None:
                continue
            old.stale = True
            old.stale_reason = _unavailable_reason(under)
            records[model_id] = old
            result.stale.append(model_id)
        if any(r.stale and "not available" in (r.stale_reason or "") for r in records.values()):
            log.warning(
                "registry.model_dir_unreachable",
                roots=[str(r) for r in roots],
                hint=(
                    "the models under it are kept in the index as stale rather than "
                    "removed; they return when the directory is reachable again"
                ),
            )

    def _entries_from_cache(
        self, missing: Sequence[Path], cache_keep: list[str]
    ) -> dict[str, ModelRecord]:
        """Records for the models under ``missing``, from the metadata cache (D100).

        :meth:`_carry_over_unreachable` keeps what this process already knew. A
        process that *starts* while a drive is away knows nothing, so every
        model on it answered ``model_not_found`` -- to clients that have the id
        saved, and with nothing saying the drive was the reason. The cache still
        has each header as it was parsed last, which is all a record needs.

        Also extends ``cache_keep`` with those rows: pruning them (they were not
        seen this time) threw the only copy away and made the next scan re-read
        the whole drive. A split model's size is the parsed tensor total, as the
        other shards cannot be measured; the next real scan corrects it.
        """
        suffix = f"#meta{gguf.META_FORMAT_VERSION}"
        roots = [Path(d) for d in self._config.model_dirs()]
        bases: dict[str, _Entry] = {}
        mmprojs: dict[str, _Entry] = {}
        for row in self._db.cached_meta_rows():
            key = str(row["path"])
            if not key.endswith(suffix):
                continue
            path = Path(key[: -len(suffix)])
            if _root_over(path, missing) is None:
                continue
            cache_keep.append(key)
            model_dir = _root_over(path, roots)
            if model_dir is None:
                continue
            try:
                meta = GgufMeta.model_validate(row["meta"])
            except ValidationError:
                continue
            size = int(row["size_bytes"])
            shards = [path]
            shard = _SHARD_RE.match(path.stem)
            if shard is not None:
                if int(shard.group("index")) != 1:
                    continue
                total = shard.group("total")
                shards = [
                    path.with_name(f"{shard.group('base')}-{i:05d}-of-{total}{path.suffix}")
                    for i in range(1, int(total) + 1)
                ]
                size = max(size, int(meta.tensor_bytes or 0))
            stem = base_stem(path.name)
            publisher, repo = self._publisher_repo(model_dir, path)
            entry = _Entry(
                model_id=self._model_id(model_dir, path, stem),
                stem=stem,
                path=path,
                model_dir=model_dir,
                shards=shards,
                size_bytes=size,
                mtime=float(row["mtime"]),
                meta=meta,
                publisher=publisher,
                repo=repo,
            )
            if meta.is_adapter or gguf.is_mtp_draft(meta):
                continue
            if self._is_mmproj(entry):
                mmprojs[str(path)] = entry
            else:
                bases.setdefault(entry.model_id, entry)
        pairs = self._pair_mmproj(bases, mmprojs)
        sizes = {entry.path: entry.size_bytes for entry in mmprojs.values()}
        records: dict[str, ModelRecord] = {}
        for entry in bases.values():
            mmproj = pairs.get(entry.model_id)
            record = self._build_record(entry, mmproj)
            if mmproj is not None:
                record.mmproj_bytes = sizes.get(mmproj, 0)
            records[entry.model_id] = record
        return records

    def _add_remembered(
        self,
        remembered: dict[str, ModelRecord],
        records: dict[str, ModelRecord],
        missing: Sequence[Path],
        result: ScanResult,
    ) -> None:
        """Enter the cache-built records nothing better exists for. Caller holds the lock."""
        for model_id, record in remembered.items():
            if model_id in records:
                continue
            under = _root_over(Path(record.path), missing)
            record.stale = True
            record.stale_reason = _unavailable_reason(under or Path(record.path).parent)
            records[model_id] = record
            result.stale.append(model_id)

    def _unreachable_adapters(
        self, found: Sequence[AdapterRecord], missing: Sequence[Path]
    ) -> list[AdapterRecord]:
        """Known adapters under a directory that is away: kept, like the models beside them."""
        ids = {adapter.id for adapter in found}
        return [
            adapter
            for adapter in self._adapters.values()
            if adapter.id not in ids and _root_over(Path(adapter.path), missing) is not None
        ]

    def reconcile(self) -> ScanResult:
        """Startup alias for :meth:`scan`."""
        return self.scan()

    # --- walk ---------------------------------------------------------

    def _walk(self) -> tuple[list[tuple[Path, Path]], list[Path]]:
        """``(found, missing_roots)``: every GGUF under the roots, and the roots
        that were not there to walk.

        Symlinks are followed (people keep models on a second drive and link
        them in) but every directory's real path is remembered so a loop
        terminates instead of recursing forever.

        A root that is not a directory right now -- a second drive that has
        not mounted yet, a network share that dropped -- is reported rather
        than silently skipped, because "removed" and "unreachable" are
        different facts: the models under it are still there, and dropping
        them from the index (which is what an empty walk used to mean) would
        make a serving model disappear from ``/v1/models`` and, on Linux, could
        talk a sweeper into unloading everything on that drive.

        The same goes for a *folder* that cannot be listed (an I/O or permission
        error, or the drive dropping mid-walk): ``os.walk`` skips it in silence,
        so it is reported here and the models known under it are kept (D100).
        """
        found: list[tuple[Path, Path]] = []
        missing: list[Path] = []
        seen_dirs: set[str] = set()
        seen_files: set[str] = set()

        def unreadable(exc: OSError) -> None:
            if isinstance(exc, FileNotFoundError) or exc.filename is None:
                # Deleted while it was being walked: gone, not unreachable.
                return
            log.warning("registry.folder_unreadable", path=str(exc.filename), error=str(exc))
            missing.append(Path(exc.filename))

        for model_dir in self._config.model_dirs():
            root = Path(model_dir)
            if not dir_available(root):
                log.warning("registry.model_dir_missing", path=str(root))
                missing.append(root)
                continue
            for dirpath, dirnames, filenames in os.walk(root, onerror=unreadable, followlinks=True):
                try:
                    real = str(Path(dirpath).resolve())
                except OSError as exc:
                    log.warning("registry.folder_unreadable", path=dirpath, error=str(exc))
                    missing.append(Path(dirpath))
                    dirnames[:] = []
                    continue
                if real in seen_dirs:
                    dirnames[:] = []
                    continue
                seen_dirs.add(real)
                # Dot/dunder dirs are tool caches (.cache/huggingface, .git,
                # __pycache__): never a model library, often huge.
                dirnames[:] = sorted(d for d in dirnames if not d.startswith(_SKIP_DIR_PREFIXES))
                for filename in sorted(filenames):
                    if not filename.lower().endswith(".gguf"):
                        continue
                    path = Path(dirpath) / filename
                    key = str(path).casefold()
                    if key in seen_files:
                        continue
                    seen_files.add(key)
                    found.append((root, path))
        return found, missing

    # --- classification -----------------------------------------------

    def _classify(
        self,
        files: Sequence[tuple[Path, Path]],
        result: ScanResult,
        *,
        force: bool,
    ) -> tuple[
        dict[str, _Entry],
        dict[str, _Entry],
        list[AdapterRecord],
        list[str],
        dict[str, tuple[Path, str]],
    ]:
        """Split discovered files into base models, mmprojs and adapters.

        The fifth element maps ``model_id -> (path, error)`` for files that
        could not be parsed, which is what lets :meth:`scan` keep a known model
        instead of dropping it (see that method's docstring).
        """
        bases: dict[str, _Entry] = {}
        mmprojs: dict[str, _Entry] = {}
        adapters: list[AdapterRecord] = []
        cache_keep: list[str] = []
        failures: dict[str, tuple[Path, str]] = {}

        for model_dir, path in files:
            self._refuse_if_stopping()
            cache_keep.append(_cache_key(path))
            stem = path.stem
            shard = _SHARD_RE.match(stem)
            base_stem = stem
            shards = [path]
            if shard is not None:
                if int(shard.group("index")) != 1:
                    # Only shard 1 becomes a record; the rest are its files.
                    continue
                base_stem = shard.group("base")

            model_id = self._model_id(model_dir, path, base_stem)
            try:
                if shard is not None:
                    missing = self._missing_shards(path, base_stem, int(shard.group("total")))
                    if missing:
                        result.errors.append(
                            (
                                model_id,
                                f"incomplete multi-part model, missing: {', '.join(missing)}",
                            )
                        )
                        continue
                    shards = gguf.shard_paths_for(path)
                stat = path.stat()
                meta = self._meta_for(path, shards, force=force)
                size_bytes = sum(s.stat().st_size for s in shards)
            except Exception as exc:  # noqa: BLE001 - one bad file never aborts the scan
                message = f"{type(exc).__name__}: {exc}"
                result.errors.append((model_id, message))
                # Recorded (not just logged) so scan() can decide whether this
                # is a transient read failure over a file that is still there.
                failures[model_id] = (path, message)
                log.warning("registry.parse_failed", model_id=model_id, error=str(exc))
                continue

            publisher, repo = self._publisher_repo(model_dir, path)
            entry = _Entry(
                model_id=model_id,
                stem=base_stem,
                path=path,
                model_dir=model_dir,
                shards=shards,
                size_bytes=size_bytes,
                mtime=_newest_mtime(shards, fallback=stat.st_mtime),
                meta=meta,
                publisher=publisher,
                repo=repo,
            )

            if meta.is_adapter:
                adapters.append(self._build_adapter(entry))
                continue
            if self._is_mmproj(entry):
                # By path, not id: with a model copied to two drives the second
                # projector took the first one's place, and the model beside the
                # first lost its vision (D100).
                mmprojs[str(path)] = entry
                continue
            if gguf.is_mtp_draft(meta):
                # An MTP-only draft head (D74) cannot serve on its own: it is
                # attached to the model it drafts for via mtp_draft_file, and a
                # library row for it would only be a model that crashes on load.
                log.debug("registry.mtp_head_skipped", model_id=model_id, path=str(path))
                continue
            if model_id in bases:
                chosen, unused = _better_copy(bases[model_id], entry)
                result.errors.append(
                    (
                        model_id,
                        f"duplicate model id across model directories: using {chosen.path}, "
                        f"not {unused.path}",
                    )
                )
                log.warning(
                    "registry.duplicate_id",
                    model_id=model_id,
                    path=str(unused.path),
                    using=str(chosen.path),
                )
                bases[model_id] = chosen
                continue
            bases[model_id] = entry

        return bases, mmprojs, adapters, cache_keep, failures

    def _is_mmproj(self, entry: _Entry) -> bool:
        """A projector, not a loadable model.

        Metadata is authoritative (``clip.*`` keys / vision-only tensors); the
        filename heuristic only rescues files whose metadata is thin. Filename
        alone would misfire on single-file multimodal models that happen to
        mention mmproj in their repo name.
        """
        if entry.meta.is_mmproj:
            return True
        return gguf.looks_like_mmproj(entry.path) and entry.meta.has_vision_tensors

    def _missing_shards(self, path: Path, base: str, total: int) -> list[str]:
        """Shard filenames implied by ``path``'s name that are absent on disk."""
        missing: list[str] = []
        for index in range(1, total + 1):
            name = f"{base}-{index:05d}-of-{total:05d}{path.suffix}"
            if not path.with_name(name).is_file():
                missing.append(name)
        return missing

    # --- ids ----------------------------------------------------------

    def _model_id(self, model_dir: Path, path: Path, base_stem: str) -> str:
        """Path relative to the model dir, POSIX-separated, extension stripped.

        Delegates to :func:`model_id_for`, the one copy of the rule.
        """
        return model_id_for(model_dir, path, base_stem)

    def _publisher_repo(self, model_dir: Path, path: Path) -> tuple[str | None, str | None]:
        """``publisher/repo/file.gguf`` is the LM Studio layout; adapt to depth."""
        try:
            rel = path.relative_to(model_dir)
        except ValueError:  # pragma: no cover
            return None, None
        dirs = rel.parts[:-1]
        repo = dirs[-1] if dirs else None
        publisher = dirs[-2] if len(dirs) >= 2 else None
        return publisher, repo

    # --- metadata + cache ---------------------------------------------

    def _meta_for(self, path: Path, shards: Sequence[Path], *, force: bool) -> GgufMeta:
        """Parsed metadata, served from the SQLite cache when the file is unchanged."""
        stat = path.stat()
        key = _cache_key(path)
        if not force:
            cached = self._db.get_cached_meta(key, stat.st_mtime, stat.st_size)
            if cached is not None:
                try:
                    return GgufMeta.model_validate(cached)
                except ValidationError:
                    # A cache row written by an older schema: re-parse instead
                    # of failing the whole scan.
                    log.warning("registry.cache_row_invalid", path=key)
        meta = self._meta_reader(path, list(shards) if len(shards) > 1 else None)
        self._db.put_cached_meta(key, stat.st_mtime, stat.st_size, meta.model_dump(mode="json"))
        return meta

    # --- mmproj pairing -----------------------------------------------

    def _pair_mmproj(self, bases: dict[str, _Entry], mmprojs: dict[str, _Entry]) -> dict[str, Path]:
        """Map base model id -> projector path.

        Rules, strongest first (see the module docstring for the why):

        a. the projector's name *is* the base name with an ``mmproj`` token
           inserted -- an exact match once the token is excised;
        b. the longest shared prefix between the token-excised projector name
           and the base name, above a length threshold;
        c. the directory contains exactly one projector and exactly one base
           model, so pairing is unambiguous even with unrelated names
           (``mmproj-F32.gguf``);
        d. otherwise unpaired -- logged at INFO, never guessed.
        """
        by_dir_base: dict[Path, list[_Entry]] = {}
        by_dir_proj: dict[Path, list[_Entry]] = {}
        for entry in bases.values():
            by_dir_base.setdefault(entry.path.parent, []).append(entry)
        for entry in mmprojs.values():
            by_dir_proj.setdefault(entry.path.parent, []).append(entry)

        pairs: dict[str, Path] = {}
        for directory, candidates in by_dir_proj.items():
            local_bases = by_dir_base.get(directory, [])
            if not local_bases:
                log.info("registry.mmproj_orphan", dir=str(directory), count=len(candidates))
                continue
            cores = {c.model_id: _mmproj_core(c.stem) for c in candidates}
            for base in local_bases:
                chosen = self._choose_mmproj(base, candidates, cores)
                if chosen is None and len(candidates) == 1 and len(local_bases) == 1:
                    chosen = candidates[0]
                    log.info(
                        "registry.mmproj_paired",
                        model_id=base.model_id,
                        mmproj=chosen.path.name,
                        rule="sole-candidate",
                    )
                if chosen is None:
                    log.info(
                        "registry.mmproj_unpaired",
                        model_id=base.model_id,
                        candidates=[c.path.name for c in candidates],
                    )
                    continue
                pairs[base.model_id] = chosen.path
        return pairs

    def _choose_mmproj(
        self, base: _Entry, candidates: Sequence[_Entry], cores: dict[str, str]
    ) -> _Entry | None:
        for candidate in candidates:
            if cores[candidate.model_id].casefold() == base.stem.casefold():
                log.info(
                    "registry.mmproj_paired",
                    model_id=base.model_id,
                    mmproj=candidate.path.name,
                    rule="exact",
                )
                return candidate
        best: _Entry | None = None
        best_score = 0
        threshold = max(_MIN_PREFIX_CHARS, int(len(base.stem) * _MIN_PREFIX_FRACTION))
        for candidate in candidates:
            score = _common_prefix_len(cores[candidate.model_id], base.stem)
            if score >= threshold and score > best_score:
                best, best_score = candidate, score
        if best is not None:
            log.info(
                "registry.mmproj_paired",
                model_id=base.model_id,
                mmproj=best.path.name,
                rule="prefix",
                score=best_score,
            )
        return best

    # --- record construction ------------------------------------------

    def _build_record(self, entry: _Entry, mmproj: Path | None) -> ModelRecord:
        meta = entry.meta
        kind = self._detect_kind(entry)
        capabilities = ModelCapabilities(
            vision=mmproj is not None or meta.has_vision_tensors,
            embedding=kind == "embedding",
            tools=meta.supports_tools,
            thinking=meta.supports_thinking,
            multi_part=len(entry.shards) > 1,
        )
        return ModelRecord(
            id=entry.model_id,
            name=entry.stem,
            kind=kind,
            path=entry.path,
            shards=list(entry.shards),
            mmproj_path=mmproj,
            mmproj_bytes=_file_size(mmproj),
            size_bytes=entry.size_bytes,
            quant=meta.quant_label,
            publisher=entry.publisher,
            repo=entry.repo,
            architecture=meta.architecture,
            capabilities=capabilities,
            meta=meta,
            mtime=entry.mtime,
            # Stable across rescans: `added_at` surfaces as OpenAI's `created`,
            # and a value that changed every scan would make clients think the
            # model was replaced. Defaulting it to now() did exactly that.
            added_at=entry.mtime,
        )

    def _detect_kind(self, entry: _Entry) -> ModelKind:
        """Embedding/rerank models take a different llama-server flag set, so
        mis-classifying one produces a server that answers nothing useful."""
        haystack = f"{entry.stem} {entry.repo or ''} {entry.publisher or ''}"
        if _RERANK_NAME_RE.search(haystack) or "rerank" in entry.meta.architecture.lower():
            return "rerank"
        meta_says = bool(entry.meta.extra.get("embedding")) or bool(
            entry.meta.extra.get("is_embedding")
        )
        if meta_says or entry.meta.architecture.lower() in _EMBEDDING_ARCHS:
            return "embedding"
        if _EMBEDDING_NAME_RE.search(haystack):
            return "embedding"
        return "chat"

    def _build_adapter(self, entry: _Entry) -> AdapterRecord:
        rank = entry.meta.extra.get("adapter_rank")
        return AdapterRecord(
            id=entry.model_id,
            name=entry.stem,
            path=entry.path,
            size_bytes=entry.size_bytes,
            base_architecture=entry.meta.architecture or None,
            base_model_hint=(
                str(entry.meta.extra["base_model"])
                if entry.meta.extra.get("base_model") is not None
                else None
            ),
            publisher=entry.publisher,
            repo=entry.repo,
            n_layer=entry.meta.n_layer or None,
            rank=int(rank) if isinstance(rank, int) else None,
        )

    # --- settings hydration -------------------------------------------

    def _settings_from(self, model_id: str, saved: dict[str, dict[str, Any]]) -> ModelSettings:
        payload = saved.get(model_id)
        if payload is None:
            default = find_default(self.model_defaults(), model_id, self._cards)  # D115
            if default is None:
                self._followed.pop(model_id, None)
                return ModelSettings()
            self._followed[model_id] = default
            return ModelSettings.model_validate(default.settings)
        self._followed.pop(model_id, None)
        try:
            return ModelSettings.model_validate(payload)
        except ValidationError as exc:
            # One field this build cannot read (written by a newer build, or by
            # hand) used to reset every other one with it, and the next save
            # made that permanent. Drop the named fields, keep the rest (D100).
            bad = {str(err["loc"][0]) for err in exc.errors() if err.get("loc")}
            log.warning(
                "registry.settings_invalid",
                model_id=model_id,
                ignored_fields=sorted(bad),
                error=str(exc),
            )
            try:
                return ModelSettings.model_validate(
                    {key: value for key, value in payload.items() if key not in bad}
                )
            except ValidationError:
                return ModelSettings()

    # ------------------------------------------------------------------
    # Aliases
    # ------------------------------------------------------------------

    def _alias_candidates(self, record: ModelRecord) -> list[str]:
        stem = record.name
        if record.ephemeral:
            # D91: an instance a lease created is reachable by its full id only.
            return []
        if record.is_virtual:
            # B.9 / F-1: a virtual (copy, persona) is reachable by its full id
            # and its own name only. It copies publisher/repo from its base for
            # display, and registering the repo-level forms too let a copy that
            # sorted first steal ``repo`` and ``publisher/repo`` from the base.
            return [stem.lower()] if stem else []
        aliases = [stem]
        if record.publisher:
            aliases.append(f"{record.publisher}/{stem}")
        if record.repo:
            aliases.append(f"{record.repo}/{stem}")
            # The HuggingFace repo name as people paste it -- suffix and all
            # ("Qwen2.5-0.5B-Instruct-GGUF"), with and without the publisher --
            # and the trimmed form ("Qwen2.5-0.5B-Instruct"). Only the trimmed
            # one was registered, so the string an agent copies straight off
            # the model page 404'd while its abbreviation resolved.
            aliases.append(record.repo)
            if record.publisher:
                aliases.append(f"{record.publisher}/{record.repo}")
            trimmed = _REPO_SUFFIX_RE.sub("", record.repo)
            if trimmed and trimmed != record.repo:
                aliases.append(trimmed)
                if record.publisher:
                    aliases.append(f"{record.publisher}/{trimmed}")
        return [a.lower() for a in aliases if a]

    def _rebuild_aliases(self) -> None:
        """Full ids first, then short forms -- so a short alias can never
        shadow another model's canonical id. First writer wins; the loser is
        logged, never silently dropped.

        A collision is a fact about the library, not an event, so it is said
        once per state per process (D69 §16): one WARNING per colliding pair
        naming every alias the two share, when that set is new. Every rescan
        rebuilds this map, and the same Dark-Scarlett IQ4_XS/Q5_K_M pair used
        to log the same three lines each time (92 between 2026-09-13 and
        09-22). Repeats go to DEBUG; a collision that goes away and comes back
        is warned again.
        """
        aliases: dict[str, str] = {}
        collisions: dict[tuple[str, str], set[str]] = {}
        for model_id in sorted(self._models):
            aliases[model_id.lower()] = model_id
        # Real models first, virtuals second: whatever a virtual's name stem
        # would shadow stays with the model that owned it.
        ordered = sorted(self._models, key=lambda i: (self._models[i].is_virtual, i))
        for model_id in ordered:
            record = self._models[model_id]
            for alias in self._alias_candidates(record):
                owner = aliases.get(alias)
                if owner is None:
                    aliases[alias] = model_id
                elif owner != model_id:
                    collisions.setdefault((owner, model_id), set()).add(alias)
        self._aliases = aliases
        current = {
            (kept, dropped, tuple(sorted(names))) for (kept, dropped), names in collisions.items()
        }
        for kept, dropped, names in sorted(current):
            seen = (kept, dropped, names) in self._alias_collisions_warned
            (log.debug if seen else log.warning)(
                "registry.alias_collision",
                aliases=list(names),
                kept=kept,
                dropped=dropped,
                detail=(
                    "these short names resolve to the kept model; the dropped one is "
                    "still reachable by its full id"
                ),
            )
        self._alias_collisions_warned = current

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def all(self, *, include_ephemeral: bool = False) -> list[ModelRecord]:
        """Every record, sorted by id; lease instances (D91) only when asked for.

        The library listings, the catalog, the pin reconciler and the GUI read
        this and see the models the operator owns; a lease's ``<model>:<n>``
        copies are the lease's, listed by ``/v1/models`` and the lease views.
        """
        with self._lock:
            return sorted(
                (r for r in self._models.values() if include_ephemeral or not r.ephemeral),
                key=lambda r: r.id,
            )

    def get(self, model_id: str) -> ModelRecord | None:
        with self._lock:
            return self._models.get(model_id)

    def resolve(self, name: str) -> ModelRecord | None:
        """Look up by exact id first, then by any registered alias."""
        key = name.strip()
        with self._lock:
            record = self._models.get(key)
            if record is not None:
                return record
            model_id = self._aliases.get(key.lower())
            return self._models.get(model_id) if model_id else None

    def known_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._models)

    def openai_list(self) -> list[dict[str, Any]]:
        return [record.openai_dict() for record in self.all(include_ephemeral=True)]

    # ------------------------------------------------------------------
    # Lease instances (D91)
    # ------------------------------------------------------------------

    def name_holder(self, name: str) -> str | None:
        """The id of the record ``name`` already is or resolves to, else ``None``.

        An instance id must collide with nothing: not an id, not an alias.
        """
        record = self.resolve(name)
        return record.id if record is not None else None

    def add_ephemeral(self, record: ModelRecord) -> ModelRecord:
        """Enter a lease instance's record (D91). Refused when the id is taken."""
        if not record.ephemeral:
            raise ValueError("add_ephemeral takes an ephemeral record")
        with self._lock:
            holder = self._models.get(record.id)
            if holder is None:
                owner = self._aliases.get(record.id.lower())
                holder = self._models.get(owner) if owner else None
            if holder is not None and holder.id != record.id:
                raise _id_conflict(record.id, holder.id, "an existing model name or alias")
            if holder is not None and not holder.ephemeral:
                raise _id_conflict(record.id, holder.id, "an existing model")
            # D91: never silently replace another lease's instance -- two grants
            # racing for one id must not end with one record and two owners.
            standing = self._ephemeral.get(record.id) or holder
            if standing is not None and standing.lease_id != record.lease_id:
                raise BadRequestError(
                    f"the instance id {record.id!r} is held by lease {standing.lease_id}; an "
                    f"instance belongs to one lease",
                    param="id",
                    code="instance_id_conflict",
                    status_code=409,
                    details={"id": record.id, "lease_id": standing.lease_id},
                )
            self._ephemeral[record.id] = record
            self._models[record.id] = record
            self._rebuild_aliases()
        return record

    def drop_ephemeral(self, model_id: str) -> ModelRecord | None:
        """Take a lease instance's record out (its lease ended, or its creation rolled back)."""
        with self._lock:
            record = self._ephemeral.pop(model_id, None)
            current = self._models.get(model_id)
            if current is not None and current.ephemeral:
                self._models.pop(model_id, None)
                self._rebuild_aliases()
            return record or current

    def ephemeral_records(self) -> list[ModelRecord]:
        with self._lock:
            return sorted(self._ephemeral.values(), key=lambda r: r.id)

    def _restore_ephemeral(self) -> None:
        """Re-enter the lease instances after a scan rebuilt the index. Caller holds the lock.

        An instance whose base left the library stays out of the index (and so
        cannot serve) until the base comes back; its id never shadows a real
        record that appeared under the same name meanwhile.
        """
        for model_id, record in self._ephemeral.items():
            if model_id in self._models:
                continue
            if record.base_model_id not in self._models:
                continue
            self._models[model_id] = record

    @property
    def last_scan_at(self) -> float | None:
        return self._last_scan_at

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def model_defaults(self) -> list[ModelDefault]:
        """The curated defaults (D115), read once until one changes."""
        if self._model_defaults is None:
            try:
                self._model_defaults = read_defaults(self._db)
            except sqlite3.Error as exc:  # no default is no reason to have no library
                log.warning("registry.model_defaults_unreadable", error=str(exc))
                return list(shipped_defaults())
        return self._model_defaults

    def cards(self) -> list[tuple[int, str]]:
        """``(CUDA index, name)`` of every card, as of the last scan or change of a default."""
        return list(self._cards)

    def followed_default(self, model_id: str) -> ModelDefault | None:
        """The curated default this model launches with; ``None`` once it has saved settings."""
        return self._followed.get(model_id)

    def preferred_placement(self, record: ModelRecord) -> dict[str, Any]:
        """Where a followed default wants the model (D115); empty = no wish.

        Only for the registry's own settings: a load that names cards, or was narrowed to
        some, works on a copy and is not steered.
        """
        default = self._followed.get(record.id)
        own = self.get(record.id)
        if default is None or own is None or own.settings is not record.settings:
            return {}
        return default.placement(self._cards) or {}

    def without_default_shape(self, record: ModelRecord) -> ModelRecord:
        """``record`` without the cache type and slots its curated default names (D115).

        A recommended load chooses those itself. What somebody saved binds it; a default
        does not.
        """
        if self._followed.get(record.id) is None:
            return record
        names = ("kv_cache_type", "kv_cache_type_v", "parallel")
        settings = record.settings.model_copy(update=dict.fromkeys(names))
        return record.model_copy(update={"settings": settings})

    def _refresh_cards(self) -> None:
        if self.read_cards is None:
            return
        try:
            self._cards = list(self.read_cards())
        except Exception as exc:  # noqa: BLE001 - keep the cards that were known
            log.warning("registry.cards_unreadable", error=str(exc))

    def defaults_changed(self) -> None:
        """Give every model that follows a default the current one, from its next load."""
        self._refresh_cards()  # before the lock: it asks the driver
        with self._lock:
            self._model_defaults = None
            saved = self._db.all_model_settings()
            for model_id, record in self._models.items():
                if model_id not in saved and not record.is_virtual and not record.ephemeral:
                    record.settings = self._settings_from(model_id, saved)

    def use_default(self, model_id: str, default: ModelDefault) -> None:
        """Give up what is saved for the fields a default of this model names (D115)."""
        entries = defaults_for(self.model_defaults(), model_id)
        named = {name for e in entries for name in (*e.settings, *(e.placement(self._cards) or {}))}
        blank = ModelSettings()
        with self._lock:
            record = self._models[model_id]
            rest = record.settings.model_copy(update={name: getattr(blank, name) for name in named})
            if rest == blank and find_default(entries, model_id, self._cards) is default:
                self._db.delete_model_settings(model_id)
                record.settings = self._settings_from(model_id, {})
                return
        where = default.placement(self._cards) or {}
        merged = {**rest.model_dump(mode="json"), **default.settings, **where}
        self.save_settings(model_id, ModelSettings.model_validate(merged))

    def get_settings(self, model_id: str) -> ModelSettings:
        with self._lock:
            record = self._models.get(model_id)
        if record is not None:
            return record.settings
        payload = self._db.get_model_settings(model_id)
        return self._settings_from(model_id, {} if payload is None else {model_id: payload})

    def save_settings(self, model_id: str, settings: ModelSettings) -> ModelRecord:
        """Persist per-model settings and update the live record.

        Re-validated through pydantic rather than trusted: this is reachable
        from the HTTP API. ``None`` fields are persisted *as null*, never
        back-filled with the global defaults -- "Auto" must stay a decision
        deferred to load time, when the planner can see actual free VRAM.

        Three checks that pydantic deliberately does not carry run here as
        well: the chat template file must still exist, ``parallel`` may not be
        *moved into* conflict with ``max_parallel_cap``, and a preset-only
        virtual model may not be given a ``priority`` that nothing would ever
        read. All three would be wrong as model validators -- see the comments
        below.
        """
        record = self.get(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=self.known_ids())
        if record.ephemeral:
            # D91: parity with the base is the server's guarantee, and an
            # instance's shape lives with its lease -- it has no settings row.
            raise BadRequestError(
                f"{model_id!r} is an instance of lease {record.lease_id}: its settings are a copy "
                f"of {record.base_model_id!r}'s and are not saved on their own. Change the base "
                f"model's settings, or take a new lease with instances[].launch.",
                param="model_id",
                code="unsupported",
                details={"model_id": model_id, "lease_id": record.lease_id},
            )
        validated = self._validate_settings(record, settings)
        return self._persist_settings(record, validated)

    def _validate_settings(self, record: ModelRecord, settings: ModelSettings) -> ModelSettings:
        """The save-time checks of :meth:`save_settings`, with no side effect.

        Split out so ``create_virtual_model`` can run exactly the same checks on
        a record that is not registered yet (a refused create must leave
        nothing behind).
        """
        model_id = record.id
        try:
            validated = ModelSettings.model_validate(settings.model_dump())
        except ValidationError as exc:
            raise BadRequestError(f"invalid settings: {exc}", param="settings") from exc

        # Filesystem checks live here rather than in a pydantic validator so a
        # template file deleted *after* it was saved cannot make the stored row
        # invalid and silently reset the model to defaults. Save time is the
        # moment the user can act on it, so that is where it is enforced -- and
        # doing it in the registry covers every save path (HTTP, MCP, GUI, CLI)
        # rather than one route.
        try:
            validated.chat_template_file = validate_chat_template_file(validated.chat_template_file)
        except ValueError as exc:
            raise BadRequestError(str(exc), param="chat_template_file") from exc

        # An MTP draft head is checked against THIS model's geometry (D74), and
        # only when the save changes it, so a head deleted later cannot brick
        # unrelated edits of the row.
        if validated.mtp_draft_file is not None:
            if validated.draft_model_id:
                raise BadRequestError(
                    "mtp_draft_file and draft_model_id are exclusive: a launch has one draft",
                    param="mtp_draft_file",
                )
            if validated.mtp_draft_file != record.settings.mtp_draft_file:
                try:
                    validated.mtp_draft_file = gguf.validate_mtp_draft_file(
                        validated.mtp_draft_file, record.meta
                    )
                except ValueError as exc:
                    raise BadRequestError(str(exc), param="mtp_draft_file") from exc

        # The parallel/cap cross-check lives here rather than in a pydantic
        # model_validator for the same reason as the filesystem check above,
        # only sharper: ``_settings_from`` falls back to ``ModelSettings()``
        # when hydration raises, so a legacy row that violated a cap added
        # later would not merely fail to load -- it would silently reset all
        # 46 fields of that model to defaults on every scan. Save time is the
        # only place this can be enforced without that risk (D48).
        #
        # And only when this save CHANGES one of the two numbers. A row that
        # already carried the conflict (hydrated from before the cap was a
        # ceiling, or written by an older build) must stay editable: refusing
        # every save of it bricked unrelated edits -- a ttl, a pin, the GUI
        # A/B helper's save-and-restore round-trip -- for a conflict this
        # caller neither created nor asserted. Touch either field and it is an
        # assertion again, and it is refused.
        cap = validated.max_parallel_cap
        stored = record.settings
        asserts_the_pair = (
            validated.parallel != stored.parallel
            or validated.max_parallel_cap != stored.max_parallel_cap
        )
        if (
            asserts_the_pair
            and validated.parallel is not None
            and cap is not None
            and validated.parallel > cap
        ):
            raise BadRequestError(
                f"parallel ({validated.parallel}) is above this model's "
                f"max_parallel_cap ({cap}). Since the cap became a hard ceiling "
                f"rather than an estimator hint, the two cannot both be saved: "
                f"raise the cap or lower the slot count.",
                param="settings",
                # The machine-readable twin of the load path's refusal, which
                # has carried both numbers since D48.
                details={"max_parallel_cap": int(cap), "parallel": int(validated.parallel)},
            )

        # A standing tier on a preset-only virtual model is inert, not merely
        # unusual: such a model serves on its BASE's instance, and every tier
        # read -- the planner's candidacy, the TTL arithmetic, the effective
        # tier the API reports -- resolves the serving record, so the persona's
        # own row is never consulted. Storing it would show the user a saved
        # value that does nothing. Refused only while the submitted row would
        # STILL share the base: the test mirrors ``_NON_LAUNCH_SETTINGS`` in
        # core/manager.py (``priority`` is the one field normalised out of the
        # sharing comparison), so a persona with any launch override of its own
        # keeps the field -- it gets its own instance, where its own row is
        # what ``_settings_priority`` reads.
        if (
            validated.priority is not None
            and record.is_virtual
            and record.base_model_id is not None
            and validated.model_copy(update={"priority": None}) == ModelSettings()
        ):
            raise BadRequestError(
                f"a tier on '{model_id}' would be ignored -- the shared instance is "
                f"'{record.base_model_id}'s; set priority on '{record.base_model_id}', "
                f"or give '{model_id}' its own launch overrides first.",
                param="priority",
                details={"model_id": model_id, "base_model_id": record.base_model_id},
            )

        return validated

    def _persist_settings(self, record: ModelRecord, validated: ModelSettings) -> ModelRecord:
        model_id = record.id
        self._db.save_model_settings(model_id, validated.model_dump(mode="json"))
        if record.is_virtual and record.base_model_id is not None:
            self._db.save_virtual_model(
                model_id,
                record.base_model_id,
                record.name,
                [a.model_dump() for a in validated.adapters],
                # The preset rides in the same row; dropping it here would make
                # any settings save silently erase the persona.
                preset=(
                    record.preset.model_dump(exclude_none=True)
                    if record.preset is not None
                    else None
                ),
            )
        with self._lock:
            live = self._models.get(model_id)
            if live is not None:
                live.settings = validated
                self._followed.pop(model_id, None)  # D115
                record = live
        return record

    def touch(self, model_id: str) -> None:
        with self._lock:
            record = self._models.get(model_id)
            if record is not None:
                record.last_used_at = time.time()

    # ------------------------------------------------------------------
    # Adapters
    # ------------------------------------------------------------------

    def _ensure_adapters(self) -> None:
        """Hydrate adapters from SQLite on first read (never in ``__init__``)."""
        with self._lock:
            if self._adapters_loaded:
                return
            loaded: dict[str, AdapterRecord] = {}
            for row in self._db.list_adapters():
                payload = {k: v for k, v in row.items() if k != "added_at"}
                try:
                    record = AdapterRecord.model_validate(payload)
                except ValidationError:  # pragma: no cover - defensive
                    continue
                loaded[record.id] = record
            self._adapters = loaded
            self._adapters_loaded = True

    def scan_adapters(self) -> list[AdapterRecord]:
        """Re-walk the model directories for GGUF LoRA adapters."""
        self.scan()
        return self.adapters()

    def adapters(self) -> list[AdapterRecord]:
        self._ensure_adapters()
        with self._lock:
            return sorted(self._adapters.values(), key=lambda a: a.id)

    def get_adapter(self, adapter_id: str) -> AdapterRecord | None:
        self._ensure_adapters()
        with self._lock:
            return self._adapters.get(adapter_id)

    def delete_adapter(self, adapter_id: str, *, delete_file: bool = False) -> None:
        record = self.get_adapter(adapter_id)
        if record is None:
            raise BadRequestError(f"unknown adapter: {adapter_id!r}", param="adapter_id")
        if delete_file:
            path = self._deletable([record.path])[0]
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                reason = f"{type(exc).__name__}: {exc.strerror or exc}"
                raise BadRequestError(
                    f"adapter {adapter_id!r} was not deleted: {reason}",
                    param="adapter_id",
                    code="delete_incomplete",
                    status_code=500,
                    details={
                        "adapter_id": adapter_id,
                        "removed": [],
                        "failed": [{"path": str(path), "reason": reason}],
                    },
                ) from exc
        self._db.delete_adapter(adapter_id)
        with self._lock:
            self._adapters.pop(adapter_id, None)
        log.info("registry.adapter_deleted", adapter_id=adapter_id, deleted_file=delete_file)

    # ------------------------------------------------------------------
    # Virtual models
    # ------------------------------------------------------------------

    def _load_virtual_models(self, saved_settings: dict[str, dict[str, Any]]) -> None:
        """Rebuild virtual records from SQLite. Caller holds the lock."""
        for row in self._db.list_virtual_models():
            model_id = str(row["id"])
            base = self._models.get(str(row["base_model_id"]))
            if base is None:
                log.warning(
                    "registry.virtual_base_missing",
                    model_id=model_id,
                    base_model_id=row["base_model_id"],
                )
                continue
            attachments = _attachments_from(model_id, row.get("adapters"))
            settings = self._settings_from(model_id, saved_settings)
            settings = settings.model_copy(update={"adapters": attachments})
            self._models[model_id] = self._virtual_record(
                model_id,
                str(row["name"] or model_id),
                base,
                settings,
                row.get("created_at"),
                preset=self._preset_from(model_id, row.get("preset")),
            )

    def _preset_from(self, model_id: str, payload: Any) -> VirtualPreset | None:
        """Validate a stored preset payload; an invalid one degrades to None.

        Degrading (with a warning) rather than raising keeps a hand-edited or
        older-schema row from making the whole virtual model disappear -- the
        model still resolves and serves, just without its preset.
        """
        if not isinstance(payload, dict) or not payload:
            return None
        try:
            preset = VirtualPreset.model_validate(payload)
        except ValidationError as exc:
            log.warning("registry.preset_invalid", model_id=model_id, error=str(exc))
            return None
        return None if preset.is_empty() else preset

    def _virtual_record(
        self,
        model_id: str,
        name: str,
        base: ModelRecord,
        settings: ModelSettings,
        created_at: Any = None,
        *,
        preset: VirtualPreset | None = None,
    ) -> ModelRecord:
        return ModelRecord(
            id=model_id,
            name=name,
            kind=base.kind,
            path=base.path,
            shards=list(base.shards),
            mmproj_path=base.mmproj_path,
            # The planner sizes the projector from this; without it a copy with
            # its own instance was planned as if the projector weighed nothing.
            mmproj_bytes=base.mmproj_bytes,
            size_bytes=base.size_bytes,
            quant=base.quant,
            publisher=base.publisher,
            repo=base.repo,
            architecture=base.architecture,
            capabilities=base.capabilities.model_copy(),
            meta=base.meta,
            settings=settings,
            is_virtual=True,
            base_model_id=base.id,
            preset=preset,
            added_at=float(created_at) if isinstance(created_at, int | float) else time.time(),
            mtime=base.mtime,
            stale=base.stale,
            stale_reason=base.stale_reason,
        )

    def create_virtual_model(
        self,
        *,
        id: str,
        base_model_id: str,
        name: str | None,
        adapters: list[AdapterAttachment],
        preset: VirtualPreset | None = None,
        settings: ModelSettings | None = None,
    ) -> ModelRecord:
        """Register a base + adapter-set (+ optional preset) as its own model name.

        ``settings`` carries the launch fields (ctx, KV types, devices, tier,
        pin, ttl, ...). They are validated with the same checks as a settings
        save BEFORE anything is written, so a refused create leaves no record
        and no settings row behind.
        """
        model_id = id.strip()
        if not model_id:
            raise BadRequestError("virtual model id must not be empty", param="id")
        existing = self.get(model_id)
        if existing is not None and not existing.is_virtual:
            raise _id_conflict(model_id, existing.id, "an existing model")
        if existing is None:
            # F-1: a new id may not equal any existing id or alias (short
            # names included); the colliding model is named in the message.
            holder = self.resolve(model_id)
            if holder is not None:
                raise _id_conflict(model_id, holder.id, "an existing model name or alias")
        base = self.get(base_model_id)
        if base is None or base.is_virtual:
            raise BadRequestError(f"unknown base model: {base_model_id!r}", param="base_model_id")
        for attachment in adapters:
            if self.get_adapter(attachment.adapter_id) is None:
                raise BadRequestError(
                    f"unknown adapter: {attachment.adapter_id!r}", param="adapters"
                )

        if preset is not None and preset.is_empty():
            preset = None
        display = name or model_id
        validated: ModelSettings | None = None
        if settings is not None:
            # The candidate carries default settings, so every field the caller
            # names counts as an assertion (the parallel/cap pair, the MTP head).
            candidate = self._virtual_record(
                model_id, display, base, ModelSettings(adapters=list(adapters)), preset=preset
            )
            validated = self._validate_settings(
                candidate, settings.model_copy(update={"adapters": list(adapters)})
            )
        if existing is None:
            # A new virtual id starts from defaults: a row left behind by an
            # earlier record of the same id must not be inherited (A-16).
            self._db.delete_model_settings(model_id)
            ModelNotes(self._db).forget([model_id])
        self._db.save_virtual_model(
            model_id,
            base.id,
            display,
            [a.model_dump() for a in adapters],
            preset=preset.model_dump(exclude_none=True) if preset is not None else None,
        )
        if validated is not None:
            self._db.save_model_settings(model_id, validated.model_dump(mode="json"))
            current = validated
        else:
            current = self._settings_from(model_id, self._db.all_model_settings())
        current = current.model_copy(update={"adapters": list(adapters)})
        record = self._virtual_record(model_id, display, base, current, preset=preset)
        with self._lock:
            self._models[model_id] = record
            self._rebuild_aliases()
        log.info(
            "registry.virtual_created",
            model_id=model_id,
            base_model_id=base.id,
            adapters=len(adapters),
            has_preset=preset is not None,
        )
        return record

    def delete_virtual_model(self, model_id: str) -> None:
        record = self.get(model_id)
        if record is None or not record.is_virtual:
            raise BadRequestError(f"{model_id!r} is not a virtual model", param="model_id")
        if record.ephemeral:
            raise BadRequestError(
                f"{model_id!r} is an instance of lease {record.lease_id}; it ends with its lease "
                f"(DELETE /api/leases/{record.lease_id}), never on its own",
                param="model_id",
                code="unsupported",
                details={"model_id": model_id, "lease_id": record.lease_id},
            )
        self._db.delete_virtual_model(model_id)
        self._db.delete_model_settings(model_id)
        ModelNotes(self._db).forget([model_id])
        with self._lock:
            self._models.pop(model_id, None)
            self._rebuild_aliases()
        log.info("registry.virtual_deleted", model_id=model_id)

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def _assert_inside_model_dirs(self, paths: Iterable[Path]) -> list[Path]:
        """Resolve and verify containment. Raises on any escape attempt.

        Model ids come from the filesystem, but virtual-model ids and adapter
        ids come from the API; a symlink or a crafted record must never let a
        delete reach outside the configured library roots.
        """
        roots: list[Path] = []
        for model_dir in self._config.model_dirs():
            try:
                roots.append(Path(model_dir).resolve())
            except OSError:  # pragma: no cover
                continue
        checked: list[Path] = []
        for path in paths:
            try:
                resolved = Path(path).resolve()
            except OSError as exc:  # pragma: no cover
                raise BadRequestError(f"cannot resolve {path}: {exc}") from exc
            if not any(resolved.is_relative_to(root) for root in roots):
                raise BadRequestError(
                    f"refusing to touch {resolved}: outside the configured model directories",
                    param="model_id",
                )
            checked.append(resolved)
        return checked

    def _lost_shards(self, record: ModelRecord) -> list[Path]:
        """The shards of a split model that are gone for good, so the rest may be deleted.

        Empty when all are there, when all are gone, and when a missing one is under
        another library folder: then the model is being moved. Without this the only
        advice was to rescan, which drops an incomplete model from the index, and its
        remaining shards could not be deleted here any more (D100).
        """
        lost = [path for path in record.shards if not _exists(path)]
        if not lost or len(lost) == len(record.shards):
            return []
        folders = [Path(folder) for folder in self._config.model_dirs()]
        home = _root_over(record.path, folders)
        if any(folder != home and not dir_available(folder) for folder in folders):
            return []  # they may be there
        return [] if any(self.copy_elsewhere(path) for path in record.shards) else lost

    def _deletable(self, paths: Iterable[Path]) -> list[Path]:
        """The paths a delete may unlink for ``paths``, each checked for containment.

        Differs from :meth:`_assert_inside_model_dirs` in two ways (D100). A file
        that is itself a **symlink** comes back as the link, not its target:
        unlinking the target took the weights of whichever model really owns
        them and left this link dangling. And a path under a library folder that
        is not reachable is refused up front (409 ``library_unavailable``), as is
        a file that is not where the last scan saw it (409 ``model_files_moved``):
        every unlink would have "succeeded" on a file that is merely elsewhere.
        """
        checked: list[Path] = []
        for path in map(Path, paths):
            root = _root_over(path, [Path(d) for d in self._config.model_dirs()])
            if root is not None and not dir_available(root):
                raise BadRequestError(
                    f"{path.name} is in {root}, which is not available right now; nothing was "
                    "deleted. Reconnect the drive (or remove the model without its files)",
                    param="model_id",
                    code="library_unavailable",
                    status_code=409,
                    details={"root": str(root), "path": str(path)},
                )
            if not os.path.lexists(path):
                raise BadRequestError(
                    f"{path.name} is not where the last scan found it ({path.parent}); it was "
                    "moved or deleted meanwhile. Nothing was changed. Rescan the library "
                    "(POST /api/models/scan), then delete again",
                    param="model_id",
                    code="model_files_moved",
                    status_code=409,
                    details={"path": str(path)},
                )
            if path.is_symlink():
                folder = self._assert_inside_model_dirs([path.parent])[0]
                checked.append(folder / path.name)
            else:
                checked.extend(self._assert_inside_model_dirs([path]))
        return checked

    def delete_model(self, model_id: str, *, delete_files: bool = False) -> list[Path]:
        """Remove a model from the registry, optionally deleting its files.

        Returns the model's own files -- what a dry run would remove. For what
        a delete actually did (a file Windows kept locked is *not* removed),
        use :meth:`delete_model_detailed`; every server surface does.
        """
        return self.delete_model_detailed(model_id, delete_files=delete_files).targets

    def delete_model_detailed(
        self,
        model_id: str,
        *,
        delete_files: bool = False,
        keep: Callable[[Path], bool] | None = None,
    ) -> ModelDeletion:
        """Remove a model from the registry and report, path by path, what happened.

        With ``delete_files`` the model's shards and its own projector are
        unlinked, then its download debris (``<file>.part`` and
        ``<file>.corrupt-*`` beside each of them), then the ``publisher/repo``
        and ``publisher`` folders if that left them empty -- never a model
        directory root, never a folder with anything else in it, and every
        path checked to be inside a configured model directory first.

        ``keep`` (a path -> bool predicate) protects debris something else
        still owns: the downloader passes "a live download row writes this
        ``.part``". An unlink that fails is reported in ``failed`` with its
        reason instead of being logged and counted as removed, which is how a
        file Windows held open used to be reported as deleted.

        The caller is responsible for checking that the model is not loaded and
        not leased.

        When none of the model's own files could be removed, nothing else is
        dropped either: it is still whole, and stays listed as it was. When the
        same model is also under another library folder (copied there, or being
        moved), its settings, note and virtual copies stay for that copy, which
        the next scan lists (D100).
        """
        record = self.get(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=self.known_ids())

        if record.is_virtual:
            self.delete_virtual_model(model_id)
            return ModelDeletion(model_id=model_id, files_deleted=delete_files)

        lost = self._lost_shards(record) if delete_files else []
        targets = [path for path in record.shards if path not in lost] or [record.path]
        weights = len(targets)
        if record.mmproj_path is not None:
            wanted_by = self.projector_wanted_by(record) if delete_files else None
            if wanted_by is not None:
                log.info(
                    "registry.projector_kept",
                    model_id=model_id,
                    projector=record.mmproj_path.name,
                    wanted_by=wanted_by,
                )
            elif not self._mmproj_shared(model_id, record.mmproj_path):
                targets.append(record.mmproj_path)
        if delete_files:
            resolved = self._deletable(targets)
        else:
            # Nothing on disk is touched, so a drive that cannot even be asked
            # about does not stand in the way of forgetting the model.
            away = [Path(d) for d in self._config.model_dirs() if not dir_available(d)]
            resolved = [p for p in targets if _root_over(p, away) is not None]
            resolved += self._assert_inside_model_dirs(p for p in targets if p not in resolved)
        outcome = ModelDeletion(model_id=model_id, targets=resolved, files_deleted=delete_files)

        if delete_files:
            for path in resolved[:weights]:
                self._unlink_into(outcome, path, required=True)
            if not outcome.removed:
                # Nor do the projector and the debris: what is here is a whole model.
                log.warning("registry.model_not_deleted", model_id=model_id, files=len(resolved))
                return outcome
            for path in resolved[weights:]:
                self._unlink_into(outcome, path, required=True)
            for path in self._debris_for([*resolved, *lost]):
                if keep is not None and keep(path):
                    continue
                self._unlink_into(outcome, path)
            self._prune_empty_parents(outcome, resolved)
            outcome.other_copy = self.copy_elsewhere(record.path)

        keep_rows = outcome.other_copy is not None
        with self._lock:
            self._deleted_in_scan.add(model_id)
            self._models.pop(model_id, None)
            for virtual_id, virtual in list(self._models.items()):
                if virtual.ephemeral:
                    # D91: a lease instance is its lease's; it leaves the index
                    # with its base and comes back if the base does.
                    if virtual.base_model_id == model_id:
                        self._models.pop(virtual_id, None)
                    continue
                if virtual.is_virtual and virtual.base_model_id == model_id:
                    self._models.pop(virtual_id, None)
                    if keep_rows:
                        continue
                    outcome.copies_removed.append(virtual_id)
                    self._db.delete_virtual_model(virtual_id)
                    # The copy's settings row goes with it: a later copy with
                    # the same id must not inherit a stale device_override.
                    self._db.delete_model_settings(virtual_id)
                    ModelNotes(self._db).forget([virtual_id])
            self._rebuild_aliases()
        if not keep_rows:
            self._db.delete_model_settings(model_id)
            if delete_files:
                # Only with the files: without them the next scan lists the model
                # again, and what the owner wrote about it still holds (D100).
                ModelNotes(self._db).forget([model_id])
        log.info(
            "registry.model_deleted",
            model_id=model_id,
            files=len(resolved),
            deleted_files=delete_files,
            removed=len(outcome.removed),
            failed=len(outcome.failed),
        )
        return outcome

    def copy_elsewhere(self, path: Path) -> Path | None:
        """The same file under another library folder, or ``None``.

        A folder that is away cannot be looked into; there the metadata cache
        answers, which remembers what the last scan of it found.
        """
        folders = [Path(folder) for folder in self._config.model_dirs()]
        home = _root_over(path, folders)
        if home is None or not path.is_relative_to(home):
            return None
        relative = path.relative_to(home)
        cached: set[str] | None = None
        for folder in folders:
            twin = folder / relative
            if folder == home or twin == path:
                continue
            if dir_available(folder):
                if os.path.lexists(twin):
                    return twin
                continue
            if cached is None:
                cached = {str(row["path"]) for row in self._db.cached_meta_rows()}
            if _cache_key(twin) in cached:
                return twin
        return None

    def _unlink_into(self, outcome: ModelDeletion, path: Path, *, required: bool = False) -> None:
        """Unlink one file, recording it as removed or failed -- never both.

        ``required``: a file that is not there is a failure too. It was there a
        moment ago, so its drive went away or something is moving it.
        """
        try:
            path.unlink()
        except FileNotFoundError:
            if required:
                log.warning("registry.delete_vanished", path=str(path))
                outcome.failed.append((path, "it is not there any more: moved, or its drive left"))
            return
        except OSError as exc:
            reason = f"{type(exc).__name__}: {exc.strerror or exc}"
            log.warning("registry.delete_failed", path=str(path), error=reason)
            outcome.failed.append((path, reason))
            return
        outcome.removed.append(path)

    def _debris_for(self, files: Sequence[Path]) -> list[Path]:
        """``<file>.part`` and ``<file>.corrupt-*`` beside each of ``files``, contained."""
        found: list[Path] = []
        for path in files:
            candidates = [path.with_name(path.name + PART_SUFFIX)]
            with contextlib.suppress(OSError):
                candidates.extend(
                    sibling
                    for sibling in path.parent.iterdir()
                    if sibling.name.startswith(path.name + CORRUPT_MARKER)
                    and CORRUPT_TAIL_RE.fullmatch(sibling.name[len(path.name) :])
                )
            for candidate in candidates:
                if candidate.is_symlink() or not candidate.is_file():
                    continue
                found.extend(self._assert_inside_model_dirs([candidate]))
        return sorted(set(found))

    def _prune_empty_parents(self, outcome: ModelDeletion, files: Sequence[Path]) -> None:
        """Remove the emptied ``publisher/repo`` and ``publisher`` folders.

        At most two levels above the files and never a configured model
        directory itself: ``rmdir`` only succeeds on an empty folder, so
        anything else a user keeps there survives by construction.
        """
        roots: set[Path] = set()
        for model_dir in self._config.model_dirs():
            try:
                roots.add(Path(model_dir).resolve())
            except OSError:  # pragma: no cover
                continue
        seen: set[Path] = set()
        for path in files:
            folder = path.parent
            for _level in range(2):
                if folder in seen or folder in roots:
                    break
                if not any(folder.is_relative_to(root) for root in roots):
                    break
                seen.add(folder)
                try:
                    if any(folder.iterdir()):
                        break
                    folder.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    outcome.failed.append((folder, f"{type(exc).__name__}: {exc.strerror or exc}"))
                    break
                else:
                    outcome.removed.append(folder)
                folder = folder.parent

    def _mmproj_shared(self, model_id: str, mmproj: Path) -> bool:
        with self._lock:
            return any(
                other.mmproj_path == mmproj and other.id != model_id and not other.is_virtual
                for other in self._models.values()
            )

    def projector_wanted_by(self, record: ModelRecord) -> str | None:
        """What keeps ``record``'s projector when the model is deleted: an id or a file name.

        Another listed model that uses it, or a file beside it that is in no list
        yet: a quant with a shard missing (half moved, or still downloading) would
        come back without its vision. Adapters, MTP heads and listed models that do
        not use this projector do not count. Reads the header of each such file.
        """
        mmproj = record.mmproj_path
        if mmproj is None:
            return None
        with self._lock:
            others = [r for r in self._models.values() if not r.is_virtual and r.id != record.id]
            known = {path_key(p) for r in others for p in (*r.shards, r.path)}
            known |= {path_key(adapter.path) for adapter in self._adapters.values()}
        for other in others:
            if other.mmproj_path == mmproj:
                return other.id
        known |= {path_key(path) for path in (*record.shards, record.path, mmproj)}
        try:
            beside = sorted(mmproj.parent.iterdir())
        except OSError:
            return mmproj.parent.name  # cannot tell: a kept file can still be deleted
        for path in beside:
            partial = path.name.lower().endswith(PART_SUFFIX)
            model = path.with_name(path.name[: -len(PART_SUFFIX)]) if partial else path
            if model.suffix.lower() != ".gguf" or path_key(model) in known:
                continue
            if gguf.looks_like_mmproj(model) or gguf.looks_like_auxiliary_gguf(model.name):
                continue
            try:
                # Never through the metadata cache: what lies here is in no list because
                # it is not complete. Shard 1 read alone and cached would count only its
                # own tensors, and go on doing so once the other shards arrive, since its
                # own size and time do not change: the planner would then place the whole
                # model by the weight of its first shard.
                meta = self._meta_reader(path, None)
            except Exception:  # noqa: BLE001 - unreadable, so it may well be a cut-off model
                return path.name
            if not (meta.is_adapter or meta.is_mmproj or gguf.is_mtp_draft(meta)):
                return path.name
        return None

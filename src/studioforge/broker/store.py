# SPDX-License-Identifier: MIT-0
"""The broker's state on disk (``schema.sql``), so that leases and places survive a restart.

Takes an open :mod:`sqlite3` connection; opening, locking between processes and migrations are the
server's business. Each save is one transaction and writes only what changed.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from studioforge.broker.model import AuditNote, Decision

AUDIT_KEEP_S = 180 * 86400.0
AUDIT_KEEP_LINES = 20_000
AUDIT_LINE_MAX = 16_384
DECISIONS_KEEP = 5_000
SCHEMA = Path(__file__).with_name("schema.sql")
_LISTS = {"leases": "lease", "requests": "request", "overrides": "override"}


class StoreError(Exception):
    """The state could not be written. Memory stays the truth; nobody may be promised a place."""


def _audit_line(note: AuditNote) -> str:
    row = {"actor": note.actor, "action": note.action, "target": note.target[:500]}
    line = json.dumps({**row, "old": note.old, "new": note.new})
    if len(line) > AUDIT_LINE_MAX:
        line = json.dumps({**row, "old": None, "new": {"too_long": len(line)}})
    return line


def _decision_line(decision: Decision) -> dict[str, Any]:
    """As the API shows it. Empty fields are left out."""
    row: dict[str, Any] = {
        "kind": decision.kind,
        "rule": decision.rule,
        "tenant": decision.tenant,
        "priority": decision.priority,
        "request_id": decision.request_id,
        "lease_id": decision.lease_id,
        "devices": list(decision.devices),
        "displaced": list(decision.displaced),
        **decision.detail,
    }
    return {k: v for k, v in row.items() if v not in (None, [], "")}


class BrokerStore:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection
        self._written: dict[tuple[str, str], str] = {}
        #: A save failed: what is on disk is not known, and everything there is replaced next time.
        self._unsure = False

    def create(self) -> None:
        """Make the tables (the server's migration does this in production)."""
        with self._db:
            self._db.executescript(SCHEMA.read_text(encoding="utf-8"))

    def save(self, snapshot: Mapping[str, Any]) -> None:
        """Write a snapshot of :meth:`Broker.snapshot`. Raises :class:`StoreError`."""
        fresh: dict[tuple[str, str], str] = {}
        meta = {k: v for k, v in snapshot.items() if k not in _LISTS}
        for name, value in meta.items():
            fresh[("meta", name)] = json.dumps(value, sort_keys=True)
        for name, kind in _LISTS.items():
            for row in snapshot[name]:
                fresh[(kind, row["id"])] = json.dumps(row, sort_keys=True)
        changed = [
            (k, i, body) for (k, i), body in fresh.items() if self._written.get((k, i)) != body
        ]
        gone = [key for key in self._written if key not in fresh]
        try:
            with self._db:
                if self._unsure:
                    self._db.execute("DELETE FROM broker_items")
                self._db.executemany(
                    "INSERT INTO broker_items (kind, id, body) VALUES (?, ?, ?) "
                    "ON CONFLICT (kind, id) DO UPDATE SET body = excluded.body",
                    changed,
                )
                self._db.executemany("DELETE FROM broker_items WHERE kind = ? AND id = ?", gone)
        except sqlite3.Error as exc:
            self._written, self._unsure = {}, True
            raise StoreError(type(exc).__name__) from exc
        self._written, self._unsure = fresh, False

    def check(self) -> None:
        """Can it be written right now? Raises :class:`StoreError`; changes nothing."""
        try:
            with self._db:
                self._db.execute("UPDATE broker_items SET id = id WHERE kind = 'meta'")
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc

    def load(self) -> dict[str, Any] | None:
        """The last snapshot, or ``None`` when there is none (or it cannot be read)."""
        try:
            rows = self._db.execute("SELECT kind, id, body FROM broker_items").fetchall()
            read = [(str(k), str(i), str(body)) for k, i, body in rows]
            out: dict[str, Any] = {name: [] for name in _LISTS}
            by_kind = {kind: name for name, kind in _LISTS.items()}
            for kind, item_id, body in sorted(read):
                if kind == "meta":
                    out[item_id] = json.loads(body)
                elif kind in by_kind:
                    out[by_kind[kind]].append(json.loads(body))
        except (sqlite3.Error, ValueError) as exc:
            raise StoreError(type(exc).__name__) from exc
        self._written = {(k, i): body for k, i, body in read}
        return out if "version" in out else None

    # -- the audit log ---------------------------------------------------------------------

    def add_audit(self, notes: Iterable[AuditNote], wall: float) -> None:
        """Append lines; drop those older than ``AUDIT_KEEP_S`` or beyond ``AUDIT_KEEP_LINES``."""
        rows = [
            (
                wall,
                note.tenant,
                _audit_line(note),
            )
            for note in notes
        ]
        try:
            with self._db:
                self._db.executemany(
                    "INSERT INTO broker_audit (at, tenant, line) VALUES (?, ?, ?)", rows
                )
                self._db.execute("DELETE FROM broker_audit WHERE at < ?", (wall - AUDIT_KEEP_S,))
                self._db.execute(
                    "DELETE FROM broker_audit WHERE id <= (SELECT MAX(id) FROM broker_audit) - ?",
                    (AUDIT_KEEP_LINES,),
                )
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc

    def audit(
        self,
        limit: int,
        *,
        since: float | None = None,
        cursor: int | None = None,
        tenants: Iterable[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int | None]:
        """``(lines, next cursor)``, newest first. ``tenants``: only lines of these."""
        where = ["1 = 1"]
        values: list[float | str] = []
        if since is not None:
            where.append("at >= ?")
            values.append(since)
        if cursor is not None:
            where.append("id < ?")
            values.append(cursor)
        if tenants is not None:
            names = list(tenants)
            where.append(f"tenant IN ({', '.join('?' * len(names))})")
            values += names
        query = "SELECT id, at, tenant, line FROM broker_audit WHERE "
        query += " AND ".join(where) + " ORDER BY id DESC LIMIT ?"
        try:
            rows = self._db.execute(query, (*values, limit + 1)).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc
        lines = [
            {"id": row[0], "at": row[1], "tenant": row[2], **json.loads(row[3])}
            for row in rows[:limit]
        ]
        return lines, lines[-1]["id"] if len(rows) > limit else None

    # -- decisions -------------------------------------------------------------------------

    def add_decisions(self, decisions: Iterable[Decision], wall: float) -> None:
        rows = [(wall, d.tenant, json.dumps(_decision_line(d))) for d in decisions]
        try:
            with self._db:
                self._db.executemany(
                    "INSERT INTO broker_decisions (at, tenant, line) VALUES (?, ?, ?)", rows
                )
                self._db.execute(
                    "DELETE FROM broker_decisions WHERE id <= "
                    "(SELECT MAX(id) FROM broker_decisions) - ?",
                    (DECISIONS_KEEP,),
                )
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc

    def decisions(self, limit: int, *, before: int | None = None) -> list[dict[str, Any]]:
        """Newest first; ``before``: only older ones than this id."""
        try:
            rows = self._db.execute(
                "SELECT id, at, line FROM broker_decisions WHERE id < ? ORDER BY id DESC LIMIT ?",
                (before if before is not None else 1 << 62, limit),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc
        return [{"id": row[0], "at": round(row[1], 3), **json.loads(row[2])} for row in rows]

    # -- the last run ----------------------------------------------------------------------

    def note_run(self, mode: str, wall: float, *, clean: bool) -> None:
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO broker_run (id, mode, clean, at) VALUES (1, ?, ?, ?) "
                    "ON CONFLICT (id) DO UPDATE SET mode = excluded.mode, "
                    "clean = excluded.clean, at = excluded.at",
                    (mode, int(clean), wall),
                )
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc

    def last_run(self) -> tuple[str, bool] | None:
        """``(mode, did it end in good order)`` of the run before this one."""
        try:
            row = self._db.execute("SELECT mode, clean FROM broker_run WHERE id = 1").fetchone()
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc
        return None if row is None else (str(row[0]), bool(row[1]))

    # -- the policy ----------------------------------------------------------------------

    def save_policy(self, document: Mapping[str, Any], rotations: Mapping[str, str]) -> None:
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO broker_policy (id, document, rotations) VALUES (1, ?, ?) "
                    "ON CONFLICT (id) DO UPDATE SET document = excluded.document, "
                    "rotations = excluded.rotations",
                    (json.dumps(document), json.dumps(rotations)),
                )
        except sqlite3.Error as exc:
            raise StoreError(type(exc).__name__) from exc

    def load_policy(self) -> tuple[dict[str, Any], dict[str, str]] | None:
        try:
            row = self._db.execute(
                "SELECT document, rotations FROM broker_policy WHERE id = 1"
            ).fetchone()
            return None if row is None else (json.loads(row[0]), json.loads(row[1]))
        except (sqlite3.Error, ValueError) as exc:
            raise StoreError(type(exc).__name__) from exc

"""Tags and a free-text note per model, as written by the owner (D100).

Stored in the registry database under the model's id, so they survive rescans,
restarts and an unplugged drive like the saved settings do. They are kept apart
from :class:`~studioforge.types.ModelSettings` on purpose: nothing here reaches
a launch, so saving a tag never reloads a model, never gives a virtual copy "its
own settings" (and so its own server), and never shows up as an override.

These are the owner's words. The capability tags the model gate derives
("vision", "uncensored", D52) are a different thing and are not mixed in.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final

from studioforge.db import Database
from studioforge.errors import BadRequestError
from studioforge.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "MAX_NOTE_CHARS",
    "MAX_TAGS",
    "MAX_TAG_CHARS",
    "ModelNote",
    "ModelNotes",
    "clean_tags",
    "has_tags",
    "parse_tag_filter",
]

MAX_TAGS: Final = 32
MAX_TAG_CHARS: Final = 40
MAX_NOTE_CHARS: Final = 4000


@dataclass(frozen=True, slots=True)
class ModelNote:
    tags: tuple[str, ...] = ()
    note: str = ""
    updated_at: float | None = None

    @property
    def empty(self) -> bool:
        return not self.tags and not self.note

    def to_dict(self) -> dict[str, Any]:
        return {"tags": list(self.tags), "note": self.note, "updated_at": self.updated_at}


def clean_tags(values: Iterable[Any]) -> tuple[str, ...]:
    """Tags as stored: trimmed, lower case, no duplicates, sorted.

    Lower case because a tag exists to be filtered by, and "Coding" beside
    "coding" is two half-lists. A comma separates tags in the CLI, the URL and
    the panel, so it cannot be part of one.
    """
    out: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise BadRequestError("tags must be strings", param="tags")
        tag = " ".join(value.split()).lower()
        if not tag:
            continue
        if "," in tag or not tag.isprintable():
            raise BadRequestError(
                f"tag {value!r} may not contain a comma or a control character", param="tags"
            )
        if len(tag) > MAX_TAG_CHARS:
            raise BadRequestError(
                f"tag {tag[:20]!r}... is longer than {MAX_TAG_CHARS} characters", param="tags"
            )
        out.add(tag)
    if len(out) > MAX_TAGS:
        raise BadRequestError(f"a model can have at most {MAX_TAGS} tags", param="tags")
    return tuple(sorted(out))


def clean_note(value: Any) -> str:
    if not isinstance(value, str):
        raise BadRequestError("note must be a string", param="note")
    text = value.replace("\r\n", "\n").strip()
    if len(text) > MAX_NOTE_CHARS:
        raise BadRequestError(
            f"the note is {len(text)} characters; the limit is {MAX_NOTE_CHARS}", param="note"
        )
    return text


def parse_tag_filter(values: Iterable[str] | None) -> tuple[str, ...]:
    """The tags of ``?tag=a&tag=b,c`` (or ``--tag``), cleaned; all of them must match."""
    return clean_tags(part for value in values or () for part in value.split(","))


def has_tags(note: ModelNote | None, wanted: Iterable[str]) -> bool:
    have = set(note.tags) if note is not None else set()
    return all(tag in have for tag in wanted)


class ModelNotes:
    """The ``model_notes`` table. Holds no state of its own; safe from any thread."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def all(self) -> dict[str, ModelNote]:
        return {
            str(row["model_id"]): _from_row(row)
            for row in self._db.query("SELECT * FROM model_notes")
        }

    def get(self, model_id: str) -> ModelNote:
        rows = self._db.query("SELECT * FROM model_notes WHERE model_id = ?", (model_id,))
        return _from_row(rows[0]) if rows else ModelNote()

    def save(self, model_id: str, *, tags: Iterable[Any], note: Any) -> ModelNote:
        """Replace both. Nothing left to say means no row."""
        saved = ModelNote(clean_tags(tags), clean_note(note), time.time())
        if saved.empty:
            self.forget([model_id])
            return ModelNote()
        self._db.execute_write(
            "INSERT INTO model_notes (model_id, tags_json, note, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (model_id) DO UPDATE SET tags_json = excluded.tags_json, "
            "note = excluded.note, updated_at = excluded.updated_at",
            (model_id, json.dumps(list(saved.tags)), saved.note, saved.updated_at),
        )
        log.info("model_notes.saved", model_id=model_id, tags=len(saved.tags))
        return saved

    def change(
        self,
        model_id: str,
        *,
        tags: Iterable[Any] | None = None,
        add_tags: Iterable[Any] = (),
        remove_tags: Iterable[Any] = (),
        note: Any = None,
    ) -> ModelNote:
        """Change only what is named: ``None`` leaves the tags or the note as they are."""
        current = self.get(model_id)
        base = set(current.tags if tags is None else clean_tags(tags))
        merged = (base | set(clean_tags(add_tags))) - set(clean_tags(remove_tags))
        return self.save(model_id, tags=merged, note=current.note if note is None else note)

    def forget(self, model_ids: Iterable[str]) -> None:
        for model_id in model_ids:
            self._db.execute_write("DELETE FROM model_notes WHERE model_id = ?", (model_id,))

    def tag_counts(self, model_ids: Iterable[str]) -> dict[str, int]:
        """How many of ``model_ids`` carry each tag, most used first."""
        known = set(model_ids)
        counts = Counter(
            tag for model_id, note in self.all().items() if model_id in known for tag in note.tags
        )
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _from_row(row: dict[str, Any]) -> ModelNote:
    try:
        tags = json.loads(row["tags_json"])
    except (TypeError, ValueError):
        tags = []
    return ModelNote(
        tuple(str(tag) for tag in tags) if isinstance(tags, list) else (),
        str(row["note"] or ""),
        float(row["updated_at"]),
    )

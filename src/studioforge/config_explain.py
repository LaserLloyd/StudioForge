"""Plain words for what is wrong in a ``config.yaml`` (D102).

For each problem: the key, the value that was found, what is allowed and the
line it is on; for a key nothing reads, the key that was probably meant; for a
YAML error, where it is. Everything here is derived from the
:class:`studioforge.config.Config` model, so a new setting is explained without
being listed. Secret values are never repeated.

Imported lazily by ``config.py`` on the paths that need it (this module imports
``config``).
"""

from __future__ import annotations

import difflib
import functools
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from studioforge.config import SECRET_CONFIG_PATHS, Config
from studioforge.settings_schema import (
    _collect_metadata,
    _strip_annotated,
    _type_name,
    _union_members,
)

_VALUE_LIMIT = 80
_DEPTH_LIMIT = 16
_SECRET_LEAVES = ("api_key", "token", "pin", "secret", "password")
_SECRET_KEYS = frozenset(f"{section}.{name}" for section, name in SECRET_CONFIG_PATHS)
#: Sections that hold a secret: a scalar written where the section belongs is not repeated.
_SECRET_SECTIONS = frozenset(section for section, _name in SECRET_CONFIG_PATHS)
_BOUNDS = (("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<="))


# ---------------------------------------------------------------------------
# The shape of the model
# ---------------------------------------------------------------------------


def _shape(annotation: Any) -> tuple[str, type[BaseModel] | None]:
    """``("section" | "list" | "dict", model)`` for containers of settings, else ``("leaf", None)``.

    ``list``/``dict`` with no model are plain values: ``("list", None)`` / ``("dict", None)``.
    """
    base, _ = _strip_annotated(annotation)
    members = _union_members(base)
    if members is not None:
        present = [m for m in members if m is not type(None)]
        return _shape(present[0]) if len(present) == 1 else ("leaf", None)
    if isinstance(base, type) and issubclass(base, BaseModel):
        return "section", base
    origin = get_origin(base)
    if origin in (list, dict):
        args = get_args(base)
        item = _strip_annotated(args[-1])[0] if args else None
        is_model = isinstance(item, type) and issubclass(item, BaseModel)
        return ("list" if origin is list else "dict"), (item if is_model else None)
    return "leaf", None


def _fields(model: type[BaseModel]) -> dict[str, tuple[str, FieldInfo]]:
    """Every spelling a file may use -> ``(the key as save() writes it, field)``."""
    out: dict[str, tuple[str, FieldInfo]] = {}
    for name, info in model.model_fields.items():
        if info.exclude or name in Config.UNPERSISTED_KEYS:
            continue
        written = info.serialization_alias or info.alias or name
        for spelling in (name, info.alias, info.serialization_alias):
            if spelling:
                out[spelling] = (written, info)
    return out


def section_paths() -> frozenset[str]:
    """Dotted paths that are sections (mappings of settings, not free-form maps)."""

    def walk(model: type[BaseModel], prefix: str) -> Iterator[str]:
        for written, info in dict(_fields(model).values()).items():
            kind, sub = _shape(info.annotation)
            if kind == "section" and sub is not None:
                yield prefix + written
                yield from walk(sub, f"{prefix}{written}.")

    return frozenset(walk(Config, ""))


@functools.cache
def _all_keys() -> tuple[str, ...]:
    def walk(model: type[BaseModel], prefix: str) -> Iterator[str]:
        for written, info in dict(_fields(model).values()).items():
            yield prefix + written
            kind, sub = _shape(info.annotation)
            if kind == "section" and sub is not None:
                yield from walk(sub, f"{prefix}{written}.")

    return tuple(walk(Config, ""))


def suggest_key(dotted: str) -> str | None:
    """The setting a mistyped or misplaced ``dotted`` key probably meant."""
    keys = _all_keys()
    parent, _, leaf = dotted.rpartition(".")
    siblings = [k.rpartition(".")[2] for k in keys if k.rpartition(".")[0] == parent]
    close = difflib.get_close_matches(leaf, siblings, n=1, cutoff=0.6)
    if close:
        return f"{parent}.{close[0]}" if parent else close[0]
    elsewhere = [k for k in keys if k.rpartition(".")[2] == leaf and k != dotted]
    if len(elsewhere) == 1:
        return elsewhere[0]
    close = difflib.get_close_matches(dotted, keys, n=1, cutoff=0.75)
    return close[0] if close else None


def unknown_key_text(dotted: str) -> str:
    meant = suggest_key(dotted)
    hint = f" (did you mean {meant}?)" if meant else ""
    return f"not a setting this version reads, so it is ignored{hint}"


def unknown_keys(raw: Mapping[Any, Any]) -> list[str]:
    """Dotted keys in a loaded file that no setting declares, at any depth."""

    def walk(model: type[BaseModel], data: Mapping[Any, Any], prefix: str) -> Iterator[str]:
        fields = _fields(model)
        for key, value in data.items():
            name = str(key)
            if model is Config and name == "data_dir":
                continue
            entry = fields.get(name)
            if entry is None:
                yield prefix + name
                continue
            kind, sub = _shape(entry[1].annotation)
            if sub is None:
                continue
            if kind == "section" and isinstance(value, Mapping):
                yield from walk(sub, value, f"{prefix}{name}.")
            elif kind in ("list", "dict") and isinstance(value, (list, Mapping)):
                items = value.items() if isinstance(value, Mapping) else enumerate(value)
                for index, item in items:
                    if isinstance(item, Mapping):
                        yield from walk(sub, item, f"{prefix}{name}.{index}.")

    return sorted(walk(Config, raw, ""))


def drop_empty_entries(raw: Mapping[Any, Any]) -> dict[Any, Any]:
    """``raw`` without the sections, lists and maps that were left empty.

    Commenting out every key under ``server:`` leaves YAML ``null``, which the
    model refuses; the person meant "the defaults".
    """

    def walk(model: type[BaseModel], data: Mapping[Any, Any]) -> dict[Any, Any]:
        fields = _fields(model)
        out: dict[Any, Any] = {}
        for key, value in data.items():
            entry = fields.get(str(key))
            if entry is not None:
                kind, sub = _shape(entry[1].annotation)
                if value is None and kind != "leaf" and not _optional(entry[1].annotation):
                    continue
                if kind == "section" and sub is not None and isinstance(value, Mapping):
                    value = walk(sub, value)
            out[key] = value
        return out

    return walk(Config, raw)


def _optional(annotation: Any) -> bool:
    members = _union_members(_strip_annotated(annotation)[0])
    return members is not None and type(None) in members


# ---------------------------------------------------------------------------
# Where things are in the file
# ---------------------------------------------------------------------------


@dataclass
class FileMap:
    """Line numbers of the keys in one YAML text, and the keys written twice."""

    lines: dict[str, int] = field(default_factory=dict)
    duplicates: list[tuple[str, int]] = field(default_factory=list)


def map_file(text: str) -> FileMap:
    """Never raises: a text that cannot be composed has no line numbers."""
    found = FileMap()

    def walk(node: Any, prefix: str, depth: int) -> None:
        if depth > _DEPTH_LIMIT:
            return
        if isinstance(node, yaml.MappingNode):
            seen: set[str] = set()
            for key_node, value_node in node.value:
                name = str(getattr(key_node, "value", ""))
                dotted = f"{prefix}{name}"
                line = key_node.start_mark.line + 1
                if name in seen and name != "<<":
                    found.duplicates.append((dotted, line))
                seen.add(name)
                found.lines[dotted] = line
                walk(value_node, f"{dotted}.", depth + 1)
        elif isinstance(node, yaml.SequenceNode):
            for index, item in enumerate(node.value):
                found.lines[f"{prefix}{index}"] = item.start_mark.line + 1
                walk(item, f"{prefix}{index}.", depth + 1)

    try:
        walk(yaml.compose(text, Loader=yaml.SafeLoader), "", 0)
    except (yaml.YAMLError, RecursionError, ValueError):
        return FileMap()
    return found


def yaml_problem(exc: yaml.YAMLError) -> str:
    """``line 4, column 3: mapping values are not allowed here`` without the context dump."""
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None)
    if mark is None or not problem:
        return str(exc)
    return f"line {mark.line + 1}, column {mark.column + 1}: {problem}"


# ---------------------------------------------------------------------------
# Explaining a validation error
# ---------------------------------------------------------------------------


def _locate(loc: Sequence[Any]) -> tuple[str, str, FieldInfo | None]:
    """A pydantic ``loc`` -> ``(dotted key, "section" | "leaf" | "item", field)``.

    Parts pydantic adds for union branches (``int``, ``literal['auto']``) are
    dropped, so both branches of one bad value are reported under its key.
    """
    model: type[BaseModel] | None = Config
    parts: list[str] = []
    kind, info = "section", None
    pending: str | None = None  # a container awaiting an index or map key
    for raw in loc:
        part = str(raw)
        if pending is not None:
            if pending == "list" and not part.isdigit():
                break
            parts.append(part)
            pending = None
            if model is None:
                kind = "item"
                break
            kind = "section"
            continue
        if model is None:
            break
        entry = _fields(model).get(part)
        if entry is None:
            # An unknown name under a section: report the section.
            break
        written, info = entry
        parts.append(written)
        shape, sub = _shape(info.annotation)
        model = sub
        kind = "section" if shape == "section" else "leaf"
        if shape in ("list", "dict"):
            pending = shape
    return ".".join(parts) or "(root)", kind, info


def allowed_text(info: FieldInfo) -> str:
    """``int, >= 1, <= 65535`` or ``one of 'DEBUG', 'INFO'``: what the field accepts."""
    annotation = info.annotation
    constraints, choices = _collect_metadata(annotation, info)
    kind = _type_name(annotation)
    if choices:
        listed = ", ".join(repr(c) for c in choices)
        others = [part for part in kind.split(" | ") if not part.startswith('"')]
        others = [part for part in others if part != "null"]
        text = f"one of {listed}" + (f", or {' | '.join(others)}" if others else "")
    else:
        text = kind.replace(" | null", " or empty")
    bounds = [f"{sign} {constraints[name]}" for name, sign in _BOUNDS if name in constraints]
    if "min_length" in constraints:
        bounds.append(f"at least {constraints['min_length']} characters")
    return ", ".join([text, *bounds])


def _is_secret(key: str) -> bool:
    leaf = key.rpartition(".")[2]
    return key in _SECRET_KEYS or leaf.endswith(_SECRET_LEAVES)


def _shown(value: Any) -> str | None:
    if value is None:
        return "nothing (null)"
    if not isinstance(value, (str, int, float, bool, list)):
        return None
    if isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        return None
    text = repr(value)
    return text if len(text) <= _VALUE_LIMIT else f"{text[: _VALUE_LIMIT - 3]}..."


def problems(exc: BaseException, lines: Mapping[str, int] | None = None) -> list[tuple[str, str]]:
    """``(key, reason)`` per bad key of a pydantic ``ValidationError``.

    ``lines`` (from :func:`map_file`) adds the line number; a key the file does
    not name but an ``SF_`` variable does is attributed to the variable.
    """
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return []
    messages: dict[str, list[str]] = {}
    details: dict[str, list[str]] = {}
    for item in errors():
        key, kind, info = _locate(item.get("loc", ()))
        message = str(item.get("msg", "")).removeprefix("Value error, ")
        bucket = messages.setdefault(key, [])
        if message not in bucket:
            bucket.append(message)
        if key in details:
            continue
        extra: list[str] = []
        value = item.get("input")
        hidden = _is_secret(key) or (kind == "section" and key in _SECRET_SECTIONS)
        if key != "(root)" and not isinstance(value, dict):
            shown = "a value that is not repeated (secret)" if hidden else _shown(value)
            if shown is not None:
                extra.append(f"got {shown}")
                if kind == "section":
                    extra.append("allowed: a mapping of settings (key: value lines)")
                elif info is not None:
                    extra.append(f"allowed: {allowed_text(info)}")
        if lines is not None and key != "(root)":
            line = _line_of(key, lines)
            if line is not None:
                extra.append(f"line {line}")
        variable = "SF_" + key.replace(".", "__").upper()
        if variable in os.environ and (lines is None or key not in lines):
            extra.append(f"from the environment variable {variable}")
        details[key] = extra
    return [
        (key, " or ".join(found) + (f" [{'; '.join(details[key])}]" if details[key] else ""))
        for key, found in messages.items()
    ]


def _line_of(key: str, lines: Mapping[str, int]) -> int | None:
    while key:
        if key in lines:
            return lines[key]
        key = key.rpartition(".")[0]
    return None

"""What a dead ``llama-server`` means, in words a person can act on (D99).

A child that dies says two things: an exit code and its last lines of output.
Neither is readable as it stands -- ``3221226505`` is ``0xC0000409``, and the one
line that matters sits under twenty about tokenizer overrides. This module turns
the pair into a :class:`LoadFailure`: one plain summary, the usual cause when the
output names one, what to do next, and the few output lines that carry the reason.

Pure functions over a code and a list of lines: no process, no log, no config.
The supervisor builds the failure, the manager decides whether a crash is worth a
second attempt (:func:`is_crash_exit`), and every surface renders the same words.

Two audiences, one rule (D55): :attr:`LoadFailure.summary`, ``cause`` and
``next_step`` are StudioForge's own words and may appear on an open listing. The
engine's lines (:attr:`LoadFailure.output`) may name paths and go only where the
model's log itself may go.
"""

from __future__ import annotations

import re
import signal
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

#: Windows NTSTATUS values a crashing llama-server actually exits with, by name
#: (D64, CR-7). ``asyncio`` reports them as large positive integers --
#: ``3221226505`` is ``0xC0000409`` -- which nobody recognises in a log line.
WINDOWS_EXIT_STATUS: dict[int, str] = {
    0x80000003: "STATUS_BREAKPOINT",
    0xC0000005: "STATUS_ACCESS_VIOLATION",
    0xC0000006: "STATUS_IN_PAGE_ERROR",
    0xC0000017: "STATUS_NO_MEMORY",
    0xC000001D: "STATUS_ILLEGAL_INSTRUCTION",
    0xC000007B: "STATUS_INVALID_IMAGE_FORMAT",
    0xC0000094: "STATUS_INTEGER_DIVIDE_BY_ZERO",
    0xC00000FD: "STATUS_STACK_OVERFLOW",
    0xC000012D: "STATUS_COMMITMENT_LIMIT",
    0xC0000135: "STATUS_DLL_NOT_FOUND",
    0xC0000139: "STATUS_ENTRYPOINT_NOT_FOUND",
    0xC000013A: "STATUS_CONTROL_C_EXIT",
    0xC0000142: "STATUS_DLL_INIT_FAILED",
    0xC0000374: "STATUS_HEAP_CORRUPTION",
    0xC0000409: "STATUS_STACK_BUFFER_OVERRUN",
    0xE06D7363: "MSVC_CPP_EXCEPTION",
}

#: The same codes in words. ``0xC0000409`` is named "stack buffer overrun", but
#: it is what the Microsoft runtime exits with for *any* ``abort()``, which is
#: how llama.cpp ends on a failed ``GGML_ASSERT``; saying "buffer overrun" sends
#: the reader looking for the wrong thing.
_WINDOWS_WORDS: dict[int, str] = {
    0x80000003: "the engine stopped itself at a debug check",
    0xC0000005: "the engine touched memory it does not own",
    0xC0000006: "a file the engine was reading could not be read from disk",
    0xC0000017: "the computer ran out of memory",
    0xC000001D: "this engine build uses an instruction this CPU does not have",
    0xC000007B: "an engine file is damaged or of the wrong kind",
    0xC0000094: "the engine divided by zero",
    0xC00000FD: "the engine ran out of stack",
    0xC000012D: "the computer ran out of memory (RAM plus page file)",
    0xC0000135: "a library (DLL) the engine needs is missing",
    0xC0000139: "a library (DLL) the engine needs is the wrong version",
    0xC000013A: "it was interrupted with Ctrl+C",
    0xC0000142: "a library (DLL) the engine needs could not start",
    0xC0000374: "the engine corrupted its own memory",
    0xC0000409: "the engine aborted itself, usually after a failed internal check",
    0xE06D7363: "the engine hit an error it did not handle",
}

_SIGNAL_WORDS: dict[str, str] = {
    "SIGABRT": "the engine aborted itself, usually after a failed internal check",
    "SIGBUS": "the engine could not read memory or a mapped file",
    "SIGFPE": "the engine made an invalid calculation",
    "SIGILL": "this engine build uses an instruction this CPU does not have",
    "SIGINT": "it was interrupted with Ctrl+C",
    "SIGKILL": "it was killed from outside, often by the system when memory runs out",
    "SIGSEGV": "the engine touched memory it does not own",
    "SIGTERM": "it was asked to stop",
    "SIGTRAP": "the engine stopped itself at a debug check",
}

#: Abnormal ends that a second identical launch cannot change, or that somebody
#: chose: a missing or damaged library, a CPU without the instruction, Ctrl+C.
_NOT_A_CRASH: frozenset[int] = frozenset(
    {0xC000001D, 0xC000007B, 0xC0000135, 0xC0000139, 0xC000013A}
)
#: The signals that mean "the program broke", as opposed to "it was told to go".
#: SIGKILL is left out on purpose: the out-of-memory killer and a person's
#: ``kill -9`` look the same, and neither wants the process straight back.
_CRASH_SIGNALS: frozenset[str] = frozenset({"SIGABRT", "SIGBUS", "SIGFPE", "SIGSEGV", "SIGTRAP"})


def _signal_name(code: int) -> str | None:
    if code >= 0:
        return None
    with suppress(ValueError):
        return signal.Signals(-code).name
    return None


def describe_exit_code(code: int | None) -> dict[str, Any]:
    """The ``model_exited`` fields for an exit code, readable on both platforms (D64).

    ``None`` is said out loud (``exit_code_unavailable: true``) rather than
    omitted. A negative code is a POSIX signal (``signal: "SIGKILL"``); a code at
    or above ``0x80000000`` is a Windows NTSTATUS (``exit_code_hex`` and, when
    known, ``exit_status``).
    """
    if code is None:
        return {"exit_code": None, "exit_code_unavailable": True}
    fields: dict[str, Any] = {"exit_code": code}
    if code < 0:
        name = _signal_name(code)
        if name is not None:
            fields["signal"] = name
    elif code >= 0x80000000:
        fields["exit_code_hex"] = f"0x{code & 0xFFFFFFFF:08X}"
        status = WINDOWS_EXIT_STATUS.get(code & 0xFFFFFFFF)
        if status is not None:
            fields["exit_status"] = status
    return fields


def exit_code_words(code: int | None) -> str | None:
    """``"0xC0000409: the engine aborted itself, ..."``; ``None`` for a plain exit code."""
    if code is None:
        return None
    if code < 0:
        name = _signal_name(code)
        if name is None:
            return f"signal {-code}"
        words = _SIGNAL_WORDS.get(name)
        return f"{name}: {words}" if words else name
    if code >= 0x80000000:
        value = code & 0xFFFFFFFF
        words = _WINDOWS_WORDS.get(value, "the engine crashed")
        return f"0x{value:08X}: {words}"
    return None


def is_crash_exit(code: int | None, output: Sequence[str] = ()) -> bool:
    """Whether the process broke, rather than reporting an error or being stopped.

    An exit code of 1 is llama-server saying no and is never a crash. ``abort()``
    can also end a Windows process with a plain ``3``, so a failed ``GGML_ASSERT``
    in the output counts whatever the (nonzero) code is.
    """
    if code is None or code == 0:
        return False
    if code < 0:
        return _signal_name(code) in _CRASH_SIGNALS
    if code >= 0x80000000:
        return (code & 0xFFFFFFFF) not in _NOT_A_CRASH
    return any("ggml_assert" in line.lower() or "ggml_abort" in line.lower() for line in output)


# ---------------------------------------------------------------------------
# Reading the output
# ---------------------------------------------------------------------------

#: llama.cpp's own level letter: ``0.26.721.808 E srv  server_run_i: ...``.
_LEVEL_ERROR = re.compile(r"^\s*[\d.]+\s+E\s")
_LEVEL_QUIET = re.compile(r"^\s*[\d.]+\s+[DIW]\s")
_LOOKS_LIKE_A_REASON = re.compile(
    r"ggml_assert|ggml_abort|\berror\b|\bfailed\b|\bfailure\b|\bexception\b|\babort|\bfatal\b"
    r"|out of memory|bad_alloc|cannot |could ?n[o']t |unable to |not found|unknown argument"
    r"|\binvalid\b|no such file|does not exist",
    re.IGNORECASE,
)

#: How many output lines a summary quotes, and how much of each.
MAX_OUTPUT_LINES = 4
_MAX_LINE = 400


def relevant_lines(output: Sequence[str], limit: int = MAX_OUTPUT_LINES) -> list[str]:
    """The lines of a dead child's output that say why, oldest first.

    Error lines, without the warnings and progress around them. When there are
    more than ``limit``, the first is kept (the root cause is usually the first
    complaint) with the last ones. When nothing looks like an error, the very
    last line: where the engine had got to.
    """
    found: list[str] = []
    for raw in output:
        line = str(raw).strip()
        if not line or line in found:
            continue
        if _LEVEL_ERROR.match(line) or (
            _LOOKS_LIKE_A_REASON.search(line) and not _LEVEL_QUIET.match(line)
        ):
            found.append(line)
    if not found:
        last = next((str(line).strip() for line in reversed(output) if str(line).strip()), None)
        return [last[:_MAX_LINE]] if last else []
    if len(found) > limit:
        found = [found[0], *found[-(limit - 1) :]] if limit > 1 else found[:1]
    return [line[:_MAX_LINE] for line in found]


_DRIVE_GONE = (
    "The drive holding the model or the engine stopped answering.",
    "Check that the drive is connected and healthy, then load it again.",
)
_NO_HOST_MEMORY = (
    "The computer itself, not the graphics card, most likely ran short of memory (RAM plus page "
    "file).",
    "Close a program that uses a lot of memory, or unload another model, then load it again.",
)

#: ``(pattern, cause, next step)``, first match wins. Only what the output
#: *names*; a crash that says nothing gets no guess.
_CAUSES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"unknown (?:model )?architecture|unsupported model architecture"
            r"|unknown pre-tokenizer",
            re.IGNORECASE,
        ),
        "This engine build does not know this kind of model.",
        "Install a newer engine build (Settings > Engines).",
    ),
    (
        # Before the launch settings: Windows words a vanished drive as
        # "read error: Invalid argument".
        re.compile(
            r"read error|input/output error|device (?:is )?not (?:ready|connected)", re.IGNORECASE
        ),
        *_DRIVE_GONE,
    ),
    (
        re.compile(
            r"unknown argument|unrecognized argument|invalid argument"
            r"|error while handling argument",
            re.IGNORECASE,
        ),
        "The engine refused one of the launch settings.",
        "Correct the setting or extra flag it names in the model's settings, then load it again.",
    ),
    (
        re.compile(r"failed to open gguf|no such file|does not exist", re.IGNORECASE),
        "A file the model needs could not be opened.",
        "Check that the model's drive is connected and the file is there, then rescan and load it "
        "again.",
    ),
    (
        re.compile(
            r"cudamalloc|cuda error: out of memory|erroroutofdevicememory"
            r"|failed to allocate (?:cuda|rocm|vulkan|metal)"
            r"|(?:cuda|rocm|vulkan|metal)\w*alloc_buffer|out of memory",
            re.IGNORECASE,
        ),
        "The graphics card ran out of memory.",
        "Unload another model or close the program holding the card, or load this one with a "
        "smaller context.",
    ),
    (
        # ggml_backend_sched_new asserts on the result of a plain malloc: the
        # 2026-12-22 crash. Nothing to do with VRAM.
        re.compile(
            r"sched->context_buffer != null|bad_alloc|cannot allocate memory"
            r"|failed to allocate (?:cpu|buffer of size)",
            re.IGNORECASE,
        ),
        *_NO_HOST_MEMORY,
    ),
    (
        re.compile(
            r"couldn'?t bind|failed to bind|address already in use|bind.*server socket",
            re.IGNORECASE,
        ),
        "Another program took the port the engine was given.",
        "Load it again; it gets another port.",
    ),
)

_BROKEN_INSTALL = (
    "The engine's own files are incomplete.",
    "Reinstall the engine (Settings > Engines, or `studioforge engine --update`); if it still "
    "fails, install the current Microsoft Visual C++ runtime.",
)

_CAUSE_BY_CODE: dict[int, tuple[str, str]] = {
    0xC0000006: _DRIVE_GONE,
    0xC0000017: _NO_HOST_MEMORY,
    0xC000012D: _NO_HOST_MEMORY,
    0xC000001D: (
        "This engine build does not run on this CPU.",
        "Install another engine build (Settings > Engines).",
    ),
    0xC000007B: _BROKEN_INSTALL,
    0xC0000135: _BROKEN_INSTALL,
    0xC0000139: _BROKEN_INSTALL,
}

#: What to do when nothing in the output names a cause.
_NEXT_AFTER_CRASH = (
    "Load it again; if it keeps crashing, try a smaller context or another engine build "
    "(Settings > Engines)."
)
_NEXT_AFTER_EXIT = "Read the model's log for the engine's own words."


def cause_and_next_step(code: int | None, output: Sequence[str]) -> tuple[str | None, str]:
    """The usual cause (``None`` when nothing names one) and what to do about it."""
    blob = "\n".join(str(line) for line in output)
    for pattern, cause, step in _CAUSES:
        if pattern.search(blob):
            return cause, step
    if code is not None and code >= 0x80000000:
        by_code = _CAUSE_BY_CODE.get(code & 0xFFFFFFFF)
        if by_code is not None:
            return by_code
    return None, _NEXT_AFTER_CRASH if is_crash_exit(code, output) else _NEXT_AFTER_EXIT


# ---------------------------------------------------------------------------
# The failure itself
# ---------------------------------------------------------------------------

_RETRIED = "StudioForge tried twice with the same settings and it failed both times."


@dataclass
class LoadFailure:
    """One child that did not come up, or went down, told once for every surface."""

    model_id: str
    #: ``"exited with code 3221226505 during startup"``: what happened, no reason.
    what: str
    #: ``startup`` (never became ready), ``running`` (was serving) or ``restart``.
    phase: str
    exit_code: int | None = None
    #: The child's last lines, for the full message.
    tail: list[str] = field(default_factory=list)
    #: Something the supervisor itself knows (a port held by another server).
    note: str | None = None
    #: Where the whole output is, for the case where none was captured.
    log_path: str | None = None
    #: This was the second attempt; the first ended the same way.
    retried: bool = False
    at: float = field(default_factory=time.time)
    #: Set when a later launch of the same model worked.
    recovered_at: float | None = None

    @property
    def output(self) -> list[str]:
        """The few engine lines that carry the reason (may name paths: D55)."""
        return relevant_lines(self.tail)

    @property
    def cause(self) -> str | None:
        return cause_and_next_step(self.exit_code, self.tail)[0]

    @property
    def next_step(self) -> str:
        return cause_and_next_step(self.exit_code, self.tail)[1]

    @property
    def crashed(self) -> bool:
        return is_crash_exit(self.exit_code, self.tail)

    @property
    def summary(self) -> str:
        """One line, StudioForge's words only: what happened, why, what to do next."""
        words = exit_code_words(self.exit_code)
        text = f"llama-server for '{self.model_id}' {self.what}"
        text += f" ({words})." if words else "."
        if self.note:
            text += f" {self.note}"
        if self.retried:
            text += f" {_RETRIED}"
        if self.cause:
            text += f" {self.cause}"
        return f"{text} {self.next_step}"

    def text(self) -> str:
        """The whole message: the summary, then the child's last lines."""
        if self.tail:
            return f"{self.summary} Last output:\n" + "\n".join(self.tail)
        return f"{self.summary} No output captured; see {self.log_path}."

    def details(self) -> dict[str, Any]:
        """The additive ``error.studioforge`` keys beside ``exit_code``/``stderr``/``argv``."""
        return {
            "exit_reason": exit_code_words(self.exit_code),
            "cause": self.cause,
            "next_step": self.next_step,
            "relevant_output": self.output,
            "retried": self.retried,
        }

    def to_dict(self) -> dict[str, Any]:
        """For the model-log surfaces (route, Logs tab, ``sfctl logs``)."""
        return {
            "at": self.at,
            "phase": self.phase,
            "exit_code": self.exit_code,
            "exit_reason": exit_code_words(self.exit_code),
            "summary": self.summary,
            "cause": self.cause,
            "next_step": self.next_step,
            "output": self.output,
            "retried": self.retried,
            "recovered_at": self.recovered_at,
        }


def mark_retried(error: Any) -> None:
    """Say on a ``ModelLoadError`` that this was the second attempt (D99).

    Rebuilds the message from the error's :class:`LoadFailure`; an error that
    carries none keeps its text and gains the sentence on its first line.
    """
    error.details["retried"] = True
    failure = getattr(error, "failure", None)
    if isinstance(failure, LoadFailure):
        failure.retried = True
        error.message = failure.text()
    else:
        head, sep, rest = error.message.partition(" Last output:\n")
        error.message = f"{head} {_RETRIED}{sep}{rest}"
    error.args = (error.message,)


def short_failure_text(message: str | None) -> str:
    """A failure message cut to its first line plus the engine lines that matter.

    For a card with room for a few lines: the message itself ends with thirty
    lines of output, of which the first 400 characters are the start-up banner.
    """
    head, _sep, rest = str(message or "").partition(" Last output:\n")
    lines = relevant_lines(rest.splitlines()) if rest else []
    return "\n".join([head.strip(), *lines]).strip()

"""The Chat tab's conversation model.

The Chat tab used to keep a flat ``history`` list of OpenAI dicts, which made
every per-message action (edit, delete, regenerate, copy) an index juggling act
inside element callbacks. This module owns the conversation as a list of
:class:`ChatMessage` blocks with stable ids instead, and derives everything the
tab needs from it -- the request ``messages``, the "Copy all" transcript, which
blocks may be regenerated -- as plain functions that are testable without
NiceGUI, a GPU or a model.

Nothing here is written to disk: a conversation lives in memory, for one browser tab.

Two invariants are load-bearing and covered by tests:

* **Text stays text.** What the model and the reader wrote is kept as it came and goes to the
  page as data; ThemeForge's ``markdown`` part draws it there and is what makes it safe.
* **Only real turns are context.** Failed assistant turns, empty placeholders
  and the model's reasoning never travel back to the model.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from studioforge.gui import state as st

USER: Final = "user"
ASSISTANT: Final = "assistant"


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class ChatMessage:
    """One block of the conversation.

    ``content`` is always the raw Markdown source, never rendered HTML, so that
    "Copy raw" and edits round-trip exactly what the model or user wrote. For an
    assistant turn it holds the *answer* only; the thinking lives in
    ``reasoning`` because it is shown apart and must never be sent back.

    ``raw`` and ``raw_reasoning`` are the two fields of the stream as the engine sent them. The
    page draws those, so that it finds the reasoning in the text by itself; an edit drops them.
    """

    id: str
    role: str
    content: str
    reasoning: str = ""
    raw: str = ""
    raw_reasoning: str = ""
    thought_s: float | None = None
    thought_tokens: int | None = None
    images: list[str] = field(default_factory=list)
    model: str | None = None
    metrics: Any = None
    status: str = ""
    failed: bool = False
    error: str = ""
    created_at: float = field(default_factory=time.time)
    edited: bool = False

    @property
    def drawn(self) -> tuple[str, str]:
        """``(text, reasoning)`` for the page to draw."""
        if self.raw or self.raw_reasoning:
            return self.raw, self.raw_reasoning
        return self.content, self.reasoning

    @property
    def in_context(self) -> bool:
        """Whether this turn is sent to the model as history.

        A failed or errored reply is noise the model would imitate, and a blank
        assistant turn (a placeholder, or a stop before the first token) is an
        empty message some chat templates reject outright.
        """
        if self.role != ASSISTANT:
            return True
        return not self.failed and bool(self.content.strip())


class Conversation:
    """An ordered, in-memory list of :class:`ChatMessage` blocks."""

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    def __len__(self) -> int:
        return len(self.messages)

    # -- lookup ---------------------------------------------------------------

    def get(self, message_id: str) -> ChatMessage | None:
        for message in self.messages:
            if message.id == message_id:
                return message
        return None

    def index(self, message_id: str) -> int:
        """Position of ``message_id``, or ``-1`` when it is not (or no longer) here."""
        for position, message in enumerate(self.messages):
            if message.id == message_id:
                return position
        return -1

    def _last(self, role: str) -> ChatMessage | None:
        for message in reversed(self.messages):
            if message.role == role:
                return message
        return None

    def last_assistant(self) -> ChatMessage | None:
        return self._last(ASSISTANT)

    def last_user(self) -> ChatMessage | None:
        return self._last(USER)

    # -- mutation -------------------------------------------------------------

    def add_user(self, text: str, images: Sequence[str] = ()) -> ChatMessage:
        message = ChatMessage(id=_new_id(), role=USER, content=text, images=list(images))
        self.messages.append(message)
        return message

    def add_assistant(self, model: str | None) -> ChatMessage:
        """An empty reply block the stream fills in; ``status`` starts as ``"streaming"``."""
        message = ChatMessage(
            id=_new_id(), role=ASSISTANT, content="", model=model, status="streaming"
        )
        self.messages.append(message)
        return message

    def edit(self, message_id: str, content: str) -> bool:
        """Replace a block's raw text; ``False`` when absent or nothing changed.

        An unchanged save is not an edit, so it must not earn the "edited" mark.
        """
        message = self.get(message_id)
        if message is None or message.content == content:
            return False
        message.content = content
        message.raw = message.raw_reasoning = ""
        message.edited = True
        return True

    def delete(self, message_id: str) -> bool:
        position = self.index(message_id)
        if position == -1:
            return False
        del self.messages[position]
        return True

    def truncate_after(self, message_id: str) -> list[ChatMessage]:
        """Drop every block after ``message_id`` and return them (``[]`` when absent)."""
        position = self.index(message_id)
        if position == -1:
            return []
        dropped = self.messages[position + 1 :]
        del self.messages[position + 1 :]
        return dropped

    def clear(self) -> None:
        self.messages.clear()

    # -- regenerate -----------------------------------------------------------

    def can_regenerate(self, message_id: str) -> bool:
        """Whether a regenerate / retry button belongs on this block.

        An assistant block qualifies only when it is the *last block of all* and
        a user turn precedes it: regenerating truncates after the question it
        answers, so an earlier reply would silently take later turns with it.
        A user block qualifies as a "retry" when it is the last user turn and
        nothing after it is context -- no reply yet, or only failed or blank
        ones (which the retry replaces).
        """
        position = self.index(message_id)
        if position == -1:
            return False
        message = self.messages[position]
        if message.role == ASSISTANT:
            if position != len(self.messages) - 1:
                return False
            # Everything between the question and this reply goes too, so it
            # must be nothing worth keeping (a failed or blank reply). A real
            # answer sitting there (its question deleted) would vanish.
            for earlier in reversed(self.messages[:position]):
                if earlier.role == USER:
                    return True
                if earlier.in_context:
                    return False
            return False
        if message.role == USER:
            return all(
                m.role == ASSISTANT and not m.in_context for m in self.messages[position + 1 :]
            )
        return False

    def regenerate_point(self, message_id: str) -> ChatMessage | None:
        """The user turn a regenerate answers, or ``None`` when it is not allowed.

        The caller truncates after this block and streams a fresh reply to it.
        """
        if not self.can_regenerate(message_id):
            return None
        position = self.index(message_id)
        for message in reversed(self.messages[: position + 1]):
            if message.role == USER:
                return message
        return None

    # -- derivations ----------------------------------------------------------

    def request_messages(
        self, *, system: str | None, keep_history: bool, upto: str | None = None
    ) -> list[dict[str, Any]]:
        """OpenAI ``messages`` for a request answering the turn ``upto``.

        ``upto`` defaults to the last user turn. An assistant id is accepted and
        resolves to the user turn before it, which is what a regenerate means.
        Consecutive user turns (left by a delete or a failed reply) are sent as
        they are: merging them would put words in the user's mouth.

        Raises ``ValueError`` when there is no user turn to answer -- sending a
        request without one is a bug in the caller, not something to paper over.
        """
        if upto is None:
            target = self.last_user()
        else:
            position = self.index(upto)
            target = None
            if position != -1:
                target = next(
                    (m for m in reversed(self.messages[: position + 1]) if m.role == USER), None
                )
        if target is None:
            raise ValueError("no user message to answer")

        out: list[dict[str, Any]] = []
        if system is not None and system.strip():
            out.append({"role": "system", "content": system})
        end = self.index(target.id)
        turns = self.messages[: end + 1] if keep_history else [target]
        for message in turns:
            if not message.in_context:
                continue
            if message.role == USER:
                content = st.build_chat_content(message.content, message.images)
                out.append({"role": USER, "content": content})
            else:
                out.append({"role": ASSISTANT, "content": message.content})
        return out

    def as_markdown(self) -> str:
        """The whole transcript as Markdown, for "Copy all".

        Reasoning is left out (it is scaffolding, not the conversation), blank
        placeholders are skipped, and failed turns stay in but are marked so a
        pasted transcript does not pass an error off as an answer.
        """
        blocks: list[str] = []
        for message in self.messages:
            if message.role == USER:
                header = "**You:**"
            else:
                if not message.failed and not message.content.strip():
                    continue
                header = f"**{message.model or 'Assistant'}:**"
            parts = [header]
            if message.failed:
                note = message.status.strip()
                plain = not note or note.lower() == "failed"
                parts.append("_(failed)_" if plain else f"_(failed: {note})_")
            if message.content.strip():
                parts.append(message.content.strip())
            if message.images:
                count = len(message.images)
                parts.append(f"[{count} image{'s' if count != 1 else ''}]")
            blocks.append("\n\n".join(parts))
        return "\n\n---\n\n".join(blocks)

"""The Chat tab's conversation model.

Pure Python (no NiceGUI, no GPU, no model): the block operations, what a
request sends, the "Copy all" transcript. How the text is drawn, and that nothing
in it can run, is ThemeForge's part ``markdown`` and tested there.
"""

from __future__ import annotations

import pytest

from studioforge.gui.chat_conversation import (
    ChatMessage,
    Conversation,
)

IMG = "data:image/png;base64,AAAA"


def _chat(*turns: str) -> tuple[Conversation, list[ChatMessage]]:
    """A conversation from alternating texts: user, assistant, user, ..."""
    convo = Conversation()
    made: list[ChatMessage] = []
    for position, text in enumerate(turns):
        if position % 2 == 0:
            made.append(convo.add_user(text))
        else:
            reply = convo.add_assistant("m1")
            reply.content, reply.status = text, ""
            made.append(reply)
    return convo, made


# -- blocks -------------------------------------------------------------------


def test_add_user_and_assistant_defaults() -> None:
    convo = Conversation()
    user = convo.add_user("hi", [IMG])
    reply = convo.add_assistant("qwen")
    assert len(convo) == 2
    assert (user.role, user.content, user.images) == ("user", "hi", [IMG])
    assert (reply.role, reply.content, reply.model, reply.status) == (
        "assistant",
        "",
        "qwen",
        "streaming",
    )
    assert not reply.failed and not reply.edited and reply.reasoning == ""
    assert user.id != reply.id and len(user.id) == 12
    assert convo.get(user.id) is user and convo.index(reply.id) == 1
    assert convo.get("nope") is None and convo.index("nope") == -1


def test_add_user_copies_images() -> None:
    images = [IMG]
    user = Conversation().add_user("x", images)
    images.append("other")
    assert user.images == [IMG]


def test_edit_sets_flag_only_on_change() -> None:
    convo, (user,) = _chat("hello")
    assert convo.edit(user.id, "hello") is False
    assert user.edited is False
    assert convo.edit(user.id, "hello there") is True
    assert (user.content, user.edited) == ("hello there", True)
    assert convo.edit("missing", "x") is False


def test_delete_truncate_clear() -> None:
    convo, (u1, a1, u2, a2) = _chat("q1", "a1", "q2", "a2")
    assert convo.delete(a1.id) is True
    assert convo.delete(a1.id) is False
    assert [m.id for m in convo.messages] == [u1.id, u2.id, a2.id]
    assert convo.truncate_after("missing") == []
    dropped = convo.truncate_after(u1.id)
    assert [m.id for m in dropped] == [u2.id, a2.id]
    assert [m.id for m in convo.messages] == [u1.id]
    assert convo.truncate_after(u1.id) == []
    convo.clear()
    assert len(convo) == 0 and convo.last_user() is None and convo.last_assistant() is None


def test_last_user_and_last_assistant() -> None:
    convo, (_u1, a1, u2) = _chat("q1", "a1", "q2")
    assert convo.last_user() is u2
    assert convo.last_assistant() is a1


# -- regenerate ---------------------------------------------------------------


def test_regenerate_last_assistant() -> None:
    convo, (u1, a1, u2, a2) = _chat("q1", "a1", "q2", "a2")
    assert convo.can_regenerate(a2.id) is True
    assert convo.regenerate_point(a2.id) is u2
    # An earlier reply would drag later turns away with it.
    assert convo.can_regenerate(a1.id) is False
    assert convo.regenerate_point(a1.id) is None
    # A user turn that already has a real answer is not a retry.
    assert convo.can_regenerate(u2.id) is False
    assert convo.can_regenerate(u1.id) is False


def test_regenerate_assistant_needs_a_preceding_user() -> None:
    convo, (u1, a1) = _chat("q1", "a1")
    convo.delete(u1.id)
    assert convo.can_regenerate(a1.id) is False


def test_regenerate_assistant_not_last_after_trailing_user() -> None:
    convo, (_u1, a1, u2) = _chat("q1", "a1", "q2")
    assert convo.can_regenerate(a1.id) is False
    assert convo.can_regenerate(u2.id) is True
    assert convo.regenerate_point(u2.id) is u2


def test_retry_user_after_failed_or_blank_reply() -> None:
    convo, (_u1, _a1, u2) = _chat("q1", "a1", "q2")
    failed = convo.add_assistant("m1")
    failed.failed, failed.status = True, "error: boom"
    assert convo.can_regenerate(u2.id) is True
    assert convo.regenerate_point(u2.id) is u2
    assert convo.can_regenerate(failed.id) is True
    assert convo.regenerate_point(failed.id) is u2
    failed.failed, failed.content = False, "real answer"
    assert convo.can_regenerate(u2.id) is False


def test_retry_user_after_stop_before_first_token() -> None:
    convo, (u1,) = _chat("q1")
    blank = convo.add_assistant("m1")
    blank.status = "stopped"
    assert convo.can_regenerate(u1.id) is True


def test_regenerate_empty_and_unknown() -> None:
    convo = Conversation()
    assert convo.can_regenerate("x") is False
    assert convo.regenerate_point("x") is None


# -- request messages ---------------------------------------------------------


def test_request_messages_system_blank_vs_set() -> None:
    convo, _ = _chat("q1")
    assert convo.request_messages(system="   ", keep_history=True) == [
        {"role": "user", "content": "q1"}
    ]
    assert convo.request_messages(system=None, keep_history=True) == [
        {"role": "user", "content": "q1"}
    ]
    assert convo.request_messages(system="be brief", keep_history=True)[0] == {
        "role": "system",
        "content": "be brief",
    }


def test_request_messages_history_and_single_turn() -> None:
    convo, _ = _chat("q1", "a1", "q2")
    assert convo.request_messages(system="S", keep_history=True) == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    assert convo.request_messages(system="S", keep_history=False) == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q2"},
    ]


def test_request_messages_skips_failed_blank_and_reasoning() -> None:
    convo, (_u1, a1, _u2) = _chat("q1", "a1", "q2")
    a1.reasoning = "secret thoughts"
    failed = convo.add_assistant("m1")
    failed.failed, failed.content = True, "partial garbage"
    convo.add_user("q3")
    convo.add_assistant("m1")  # the streaming placeholder for q3
    sent = convo.request_messages(system=None, keep_history=True)
    assert sent == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "user", "content": "q3"},
    ]
    assert "secret thoughts" not in repr(sent)
    assert all("reasoning" not in m for m in sent)


def test_request_messages_images_become_content_parts() -> None:
    convo = Conversation()
    convo.add_user("what is this", [IMG])
    (turn,) = convo.request_messages(system=None, keep_history=True)
    assert turn["content"] == [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": IMG}},
    ]


def test_request_messages_upto_in_the_middle() -> None:
    convo, (u1, a1, u2, a2) = _chat("q1", "a1", "q2", "a2")
    convo.add_user("q3")
    assert convo.request_messages(system=None, keep_history=True, upto=u2.id) == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    # An assistant id means "the question it answered".
    assert convo.request_messages(system=None, keep_history=True, upto=a2.id)[-1] == {
        "role": "user",
        "content": "q2",
    }
    assert convo.request_messages(system=None, keep_history=False, upto=u1.id) == [
        {"role": "user", "content": "q1"}
    ]
    assert a1.content == "a1"


def test_request_messages_without_a_user_turn_raises() -> None:
    with pytest.raises(ValueError):
        Conversation().request_messages(system="S", keep_history=True)
    convo, _ = _chat("q1")
    with pytest.raises(ValueError):
        convo.request_messages(system=None, keep_history=True, upto="missing")


# -- transcript ---------------------------------------------------------------


def test_as_markdown() -> None:
    convo = Conversation()
    convo.add_user("look", [IMG, IMG])
    reply = convo.add_assistant("qwen3")
    reply.content, reply.reasoning, reply.status = "It is a cat.", "hmm thinking", ""
    convo.add_user("and this?", [IMG])
    failed = convo.add_assistant(None)
    failed.failed, failed.status = True, "error: HTTP 500"
    convo.add_assistant(None)  # blank placeholder is skipped
    text = convo.as_markdown()
    assert text == (
        "**You:**\n\nlook\n\n[2 images]"
        "\n\n---\n\n**qwen3:**\n\nIt is a cat."
        "\n\n---\n\n**You:**\n\nand this?\n\n[1 image]"
        "\n\n---\n\n**Assistant:**\n\n_(failed: error: HTTP 500)_"
    )
    assert "hmm thinking" not in text
    assert Conversation().as_markdown() == ""


# -- what the page draws -------------------------------------------------------


def test_the_page_gets_what_the_engine_sent_until_somebody_edits_it() -> None:
    convo = Conversation()
    convo.add_user("hi")
    reply = convo.add_assistant("m")
    reply.raw, reply.content, reply.reasoning = "<think>hm</think>**Hi**", "**Hi**", "hm"
    assert reply.drawn == ("<think>hm</think>**Hi**", "")
    convo.edit(reply.id, "Hello")
    assert reply.drawn == ("Hello", "hm")


# -- review regressions -------------------------------------------------------


def test_regenerate_never_drops_a_real_answer_between_question_and_reply() -> None:
    # u1's second answer is left after its question was deleted; regenerating
    # the last reply truncates after u1 and would silently take a1 with it.
    convo, (u1, a1, u2, a2) = _chat("q1", "a1", "q2", "a2")
    convo.delete(u2.id)
    assert convo.can_regenerate(a2.id) is False
    assert convo.regenerate_point(a2.id) is None
    # A failed or blank reply in between is what a regenerate replaces.
    a1.failed = True
    assert convo.can_regenerate(a2.id) is True
    assert convo.regenerate_point(a2.id) is u1
    a1.failed, a1.content = False, "   "
    assert convo.can_regenerate(a2.id) is True

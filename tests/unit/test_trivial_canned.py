"""Trivial-turn canned fast path: single-turn pure greetings/acks get a
template reply without touching the model (non-LLM handoff 2027-01-01).
Must never fire on multi-turn conversations — trivial replies there are
often answers to assistant questions."""
import pytest

from forge.engine.forge_server import (
    ChatCompletionRequest, ChatMessage, ForgeServer)


@pytest.fixture()
def srv():
    return ForgeServer.__new__(ForgeServer)


def _req(msgs, with_tools=False):
    r = ChatCompletionRequest(model="x", messages=msgs)
    if with_tools:
        object.__setattr__(r, "tools", [{"type": "function"}])
    return r


def test_greeting_hits(srv):
    r = srv._trivial_canned(_req([ChatMessage(role="user", content="hi")]))
    assert r is not None
    assert r["choices"][0]["message"]["content"]
    assert r["usage"]["total_tokens"] == 0


def test_thanks_and_morning_hit(srv):
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="thanks")])) is not None
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="good morning!")])) is not None


def test_multi_turn_never_hits(srv):
    msgs = [ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content="hello"),
            ChatMessage(role="user", content="yes")]
    assert srv._trivial_canned(_req(msgs)) is None


def test_tools_never_hit(srv):
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="hi")], with_tools=True)) is None


def test_substantive_misses(srv):
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="fix my code")])) is None
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="hi can you help me")])) is None


def test_non_user_role_misses(srv):
    assert srv._trivial_canned(_req([ChatMessage(role="assistant", content="hi")])) is None


def test_overlong_misses(srv):
    assert srv._trivial_canned(_req([ChatMessage(role="user", content="hi " + "x" * 100)])) is None

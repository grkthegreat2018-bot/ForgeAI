"""A14: frozen capability probe + status/history wiring tests."""

from __future__ import annotations

from unittest.mock import MagicMock

from forge.self_play.infinite_loop import _CAPABILITY_PROBE, InfiniteSelfPlayLoop, LoopConfig


def _loop(enabled: bool = True) -> InfiniteSelfPlayLoop:
    loop = InfiniteSelfPlayLoop("dummy_ckpt", LoopConfig(capability_probe=enabled))
    return loop


def test_probe_scores_frozen_set_with_mock_engine():
    loop = _loop()
    engine = MagicMock()
    # Return the expected answer for whichever probe item is asked —
    # inspect the prompt to echo the gold string back.
    answers = {q["prompt"]: q["answer"] for q in _CAPABILITY_PROBE}
    engine.generate.side_effect = lambda prompt, **kw: answers[prompt]
    loop._engine = engine

    result = loop._capability_probe()

    assert result["n"] == len(_CAPABILITY_PROBE) == 8
    assert result["correct"] == 8
    assert result["score"] == 1.0


def test_probe_counts_wrong_answers():
    loop = _loop()
    engine = MagicMock()
    engine.generate.return_value = "I don't know."
    loop._engine = engine

    result = loop._capability_probe()

    assert result["correct"] == 0
    assert result["score"] == 0.0


def test_probe_disabled_returns_none():
    loop = _loop(enabled=False)
    loop._engine = MagicMock()
    assert loop._capability_probe() is None


def test_probe_no_engine_returns_none():
    loop = _loop()
    loop._engine = None
    assert loop._capability_probe() is None


# ── editor probe (Gödel-guard) ───────────────────────────────────────

VALID_PROPOSAL = (
    "# Task: double each element\n"
    "def solve(xs):\n"
    "    return [x * 2 for x in xs]\n"
    "# solve([1, 2]) == [2, 4]\n"
    "# solve([3]) == [6]\n"
    "# solve([]) == []\n"
)


def test_editor_probe_scores_parseable_proposals():
    loop = _loop()
    engine = MagicMock()
    engine.generate.return_value = VALID_PROPOSAL
    loop._engine = engine

    result = loop._editor_probe()

    assert result["n"] == 4
    assert result["valid"] == 4
    assert result["score"] == 1.0
    assert len(result["details"]) == 4


def test_editor_probe_counts_unparseable_output():
    loop = _loop()
    engine = MagicMock()
    engine.generate.return_value = "I cannot propose a task today."
    loop._engine = engine

    result = loop._editor_probe()

    assert result["valid"] == 0
    assert result["score"] == 0.0


def test_editor_probe_mixed_output_tracks_fraction():
    loop = _loop()
    engine = MagicMock()
    outputs = iter([VALID_PROPOSAL, "junk", VALID_PROPOSAL, "more junk"])
    engine.generate.side_effect = lambda prompt, **kw: next(outputs)
    loop._engine = engine

    result = loop._editor_probe()

    assert result["valid"] == 2
    assert result["score"] == 0.5


def test_editor_probe_disabled_returns_none():
    loop = _loop(enabled=False)
    loop._engine = MagicMock()
    assert loop._editor_probe() is None


def test_editor_probe_no_engine_returns_none():
    loop = _loop()
    loop._engine = None
    assert loop._editor_probe() is None

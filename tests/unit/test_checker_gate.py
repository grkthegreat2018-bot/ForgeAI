"""Checker judge gating: random-init LLM judge must not boot without a
trained checkpoint (FORGE_CHECKER_CKPT). Overnight audit 2026-12-31:
random-init generations never parse, so the judge contributed nothing
while burning boot time + memory + dead per-check generations."""
import os

import pytest


@pytest.fixture()
def checker(monkeypatch):
    monkeypatch.delenv("FORGE_CHECKER_CKPT", raising=False)
    from forge.evolution.checker_model import SharedCheckerModel
    return SharedCheckerModel()


def test_no_checkpoint_skips_model_build(checker):
    assert checker._model is None
    assert checker._model_failed is True


def test_fastpath_empty_answer_zero(checker):
    assert checker.check("q", "", "42") == 0.0


def test_fastpath_numeric_ground_truth(checker):
    assert checker.check("what is 6*7?", "the answer is 42 exactly", "42") == 100.0


def test_heuristic_still_scores_open_ended(checker):
    s = checker.check("explain recursion",
                      "recursion is when a function calls itself",
                      "explain what recursion is")
    assert 0.0 <= s <= 100.0


def test_batch_path_fastpath():
    from forge.evolution.checker_model import _exact_match_fastpath
    assert _exact_match_fastpath("", "42") == 0.0
    assert _exact_match_fastpath("it is 42", "42") == 100.0
    assert _exact_match_fastpath("some long answer without truth", "") is None

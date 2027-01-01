"""Mechanical judge summaries (non-LLM handoff 2027-01-01): win/fail
insights are AST-diff + error-class digests instead of LLM generations.
The content feeds back into proposer prompts, so density matters."""
from forge.evolution.code_evolve import CodeEvolve


def test_win_summary_loop_vectorization():
    old = "def f(x):\n    for i in range(3):\n        x = x + 1\n    return x\n"
    new = "def f(x):\n    return x + 3\n"
    s = CodeEvolve._mech_win_summary(old, new, 0.01, "lat")
    assert "+0.0100" in s
    assert "loops 1->0" in s


def test_win_summary_callee_diff():
    old = "def f(x):\n    return torch.zeros_like(x)\n"
    new = "def f(x):\n    return torch.exp(x)\n"
    s = CodeEvolve._mech_win_summary(old, new, 0.5, "loss")
    assert "exp" in s
    assert "zeros_like" in s


def test_win_summary_syntax_broken_doesnt_crash():
    s = CodeEvolve._mech_win_summary("def f(:", "def f(x):\n    return x\n", 0.1, "m")
    assert isinstance(s, str) and len(s) < 300


def test_fail_summary_classes():
    assert "undefined-name" in CodeEvolve._mech_fail_summary("t", "NameError: x")
    assert "shape" in CodeEvolve._mech_fail_summary("t", "dimension mismatch")
    assert "timeout" in CodeEvolve._mech_fail_summary("t", "timed out")
    assert "syntax" in CodeEvolve._mech_fail_summary("t", "SyntaxError")
    assert "OOM" in CodeEvolve._mech_fail_summary("t", "CUDA out of memory")
    assert len(CodeEvolve._mech_fail_summary("s", "something weird")) < 300

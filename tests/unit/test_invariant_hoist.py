"""Tests for _InvariantHoist (forge/evolution/mutator.py) — loop-invariant
code motion op added overnight 2026-12-31. CPU-only."""

from __future__ import annotations

import ast
import textwrap

import torch

from forge.evolution.mutator import _InvariantHoist


def _xform(src: str, rank: int = 0) -> tuple[str, bool]:
    tree = ast.parse(textwrap.dedent(src))
    t = _InvariantHoist(rank)
    out = ast.unparse(ast.fix_missing_locations(t.visit(tree)))
    return out, t.changed


def test_hoists_invariant_pure_call():
    out, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(4)
            for i in range(4):
                scale = torch.sqrt(torch.sum(x * x))
                s = s + x[i] * scale
            return s
    """)
    assert changed
    assert "_ih0 = torch.sqrt(torch.sum(x * x))" in out
    assert out.index("_ih0 = torch.sqrt") < out.index("for i in range")
    compile(out, "<t>", "exec")


def test_semantics_preserved():
    src = """
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(4)
            for i in range(4):
                scale = torch.sqrt(torch.sum(x * x))
                s = s + x[i] * scale
            return s
    """
    out, changed = _xform(src)
    assert changed
    g1: dict = {}
    exec(compile(textwrap.dedent(src), "<o>", "exec"), g1)
    g2: dict = {}
    exec(compile(out, "<m>", "exec"), g2)
    torch.manual_seed(0)
    x = torch.randn(8)
    assert torch.allclose(g1["k"](x), g2["k"](x), atol=1e-6)


def test_loop_var_dependent_not_hoisted():
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(4)
            for i in range(4):
                v = torch.exp(torch.tensor(float(i)))
                s = s + v
            return s
    """)
    assert not changed


def test_in_loop_assigned_not_hoisted():
    # torch.exp(s) depends on s, reassigned every iteration — hoisting
    # would freeze the value at iteration-zero semantics.
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(4)
            for i in range(4):
                s = s + x[i]
                v = torch.exp(s)
            return v
    """)
    assert not changed


def test_constructor_not_hoisted():
    # torch.tensor(...) creates a fresh tensor per iteration; sharing
    # one across iterations breaks in-place-mutation semantics.
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(4)
            for i in range(4):
                scale = torch.sqrt(torch.tensor(8.0))
                s = s + x[i] * scale
            return s
    """)
    assert not changed


def test_nested_loop_hoists_inner_only():
    # w[i] varies with the outer loop but is invariant within the inner
    # — correct LICM places the hoist between the two loops.
    src = """
        import torch

        def k(w: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(2)
            for i in range(2):
                for j in range(3):
                    v = torch.sqrt(torch.sum(w[i] * w[i]))
                    s = s + v
            return s
    """
    out, changed = _xform(src)
    assert changed
    hoist_pos = out.index("_ih0 =")
    outer_pos = out.index("for i in range")
    inner_pos = out.index("for j in range")
    assert outer_pos < hoist_pos < inner_pos
    g1: dict = {}
    exec(compile(textwrap.dedent(src), "<o>", "exec"), g1)
    g2: dict = {}
    exec(compile(out, "<m>", "exec"), g2)
    w = torch.randn(2, 4)
    assert torch.allclose(g1["k"](w), g2["k"](w), atol=1e-5)


def test_zero_iteration_safe_shape():
    # Hoisting evaluates the expr even when the loop never runs — pure
    # exprs make that waste-free, and the in-loop assignment staying put
    # keeps binding semantics identical.
    src = """
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            for i in range(0):
                scale = torch.sqrt(torch.sum(x))
            return 1.0
    """
    out, changed = _xform(src)
    assert changed
    compile(out, "<t>", "exec")
    g: dict = {}
    exec(compile(out, "<m>", "exec"), g)
    assert g["k"](torch.ones(3)) == 1.0

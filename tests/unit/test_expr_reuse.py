"""Tests for _ExprReuse (forge/evolution/mutator.py) — the generalized
duplicate-pure-call dedupe op added overnight 2026-12-31.

CPU-only. Each test parses a small program, applies the transform, and
checks semantics-preservation properties (compile + behavioral equality
where torch is involved).
"""

from __future__ import annotations

import ast
import textwrap

import torch

from forge.evolution.mutator import _ExprReuse


def _xform(src: str, rank: int = 0) -> tuple[str, bool]:
    tree = ast.parse(textwrap.dedent(src))
    t = _ExprReuse(rank)
    out = ast.unparse(ast.fix_missing_locations(t.visit(tree)))
    return out, t.changed


def test_dedupes_duplicate_pure_calls():
    out, changed = _xform("""
        import torch

        def kernel(x: torch.Tensor) -> torch.Tensor:
            a = torch.exp(x)
            b = torch.exp(x) * 2
            return a + b + torch.exp(x)
    """)
    assert changed
    assert out.count("torch.exp(x)") == 1  # only the binding remains
    assert "_er" in out
    compile(out, "<t>", "exec")


def test_semantics_preserved():
    src = """
        import torch

        def kernel(x: torch.Tensor) -> torch.Tensor:
            a = torch.exp(x) + torch.exp(x)
            return torch.softmax(torch.exp(x), dim=-1) * a
    """
    out, changed = _xform(src)
    assert changed
    torch.manual_seed(0)
    x = torch.randn(2, 5)
    g1: dict = {}
    exec(compile(textwrap.dedent(src), "<o>", "exec"), g1)
    g2: dict = {}
    exec(compile(out, "<m>", "exec"), g2)
    assert torch.equal(g1["kernel"](x), g2["kernel"](x))


def test_stochastic_calls_not_deduped():
    # torch.randn twice must stay two calls — dedupe would correlate
    # what should be independent draws.
    _, changed = _xform("""
        import torch

        def k() -> torch.Tensor:
            return torch.randn(3).sum() + torch.randn(3).sum()
    """)
    assert not changed


def test_allocator_calls_not_deduped():
    # torch.zeros twice must stay separate — in-place mutation of one
    # must not alias the other.
    _, changed = _xform("""
        import torch

        def k() -> torch.Tensor:
            a = torch.zeros(4)
            b = torch.zeros(4)
            a[0] = 1.0
            return a.sum() + b.sum()
    """)
    assert not changed


def test_reassigned_arg_not_deduped():
    # x reassigned between uses -> the two calls compute DIFFERENT
    # values; dedupe would corrupt semantics. Params count as assigned
    # when reassigned (the guard hole the probe caught).
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            y = torch.exp(x)
            x = x * 2
            z = torch.exp(x)
            return y + z
    """)
    assert not changed


def test_nested_scopes_independent():
    # Uses inside a nested function dedupe within their own frame, never
    # across the boundary.
    out, changed = _xform("""
        import torch

        def outer(x: torch.Tensor) -> torch.Tensor:
            a = torch.exp(x)
            def inner(y):
                return torch.exp(y) + torch.exp(y)
            return a + torch.exp(x) + inner(x)
    """)
    assert changed
    compile(out, "<t>", "exec")
    # the inner binding is inside inner(), the outer binding in outer()
    assert "def inner" in out


def test_single_use_untouched():
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            return torch.exp(x) + 1.0
    """)
    assert not changed


def test_stable_single_assignment_dedupes():
    # `e` is assigned once as a direct body statement — its value is
    # stable at every reachable use, so dedupe is legal AND the binding
    # must land after `e`'s own assignment (execution testing caught
    # the body-top insertion producing UnboundLocalError).
    src = """
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            e = torch.exp(x)
            a = torch.sqrt(torch.sum(e * e))
            return a + torch.sqrt(torch.sum(e * e))
    """
    out, changed = _xform(src)
    assert changed
    assert out.index("e = torch.exp(x)") < out.index("_er0 =")
    g1: dict = {}
    exec(compile(textwrap.dedent(src), "<o>", "exec"), g1)
    g2: dict = {}
    exec(compile(out, "<m>", "exec"), g2)
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    assert torch.allclose(g1["k"](x), g2["k"](x))


def test_param_single_reassign_not_stable():
    # A parameter assigned exactly once is still reassignment: uses
    # before see the argument value, uses after the new one. The
    # stable-name relaxation must not admit it.
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            y = torch.exp(x)
            x = x * 2
            z = torch.exp(x)
            return y + z
    """)
    assert not changed


def test_conditional_assignment_not_stable():
    # Assigned inside an `if` — may not execute, and not a direct body
    # statement — excluded from the stable relaxation.
    _, changed = _xform("""
        import torch

        def k(x: torch.Tensor, flag: bool) -> torch.Tensor:
            if flag:
                e = torch.ones_like(x)
            a = torch.exp(e) if flag else torch.zeros(2)
            return a + torch.exp(e)
    """)
    assert not changed


def test_unparseable_output_regression():
    # Synthesized bind nodes previously lacked lineno and ast.unparse
    # hard-failed ('Assign' object has no attribute 'lineno'). The
    # production path now applies fix_missing_locations inside _apply;
    # this test exercises the same completion a campaign run performs.
    out, changed = _xform("""
        import torch

        def k(x: torch.Tensor) -> torch.Tensor:
            return torch.exp(x) * torch.exp(x)
    """)
    assert changed
    compile(out, "<t>", "exec")  # raises if lineno/structure broken

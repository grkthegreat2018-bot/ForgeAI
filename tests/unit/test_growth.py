"""Net2Net growth bit-exactness tests (forge/model/growth.py).

Verifies function preservation: pre/post-growth logits must match on identical
inputs. Depth growth is exact even in bf16 (adding zero). FFN width growth is
exact in fp32 (w·a = w/2·a + w/2·a), small rounding noise in bf16.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from forge.model.growth import (clone_zero_block, grow_ffn_width,
                                insert_identity_blocks)


class _TinyBlock(nn.Module):
    """Minimal pre-norm residual block mimicking ModularBlock structure."""

    def __init__(self, d=32, hidden=48):
        super().__init__()
        self.layer_idx = 0
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

        class Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(d, d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                return self.o_proj(torch.relu(self.q_proj(x)))

        class FFN(nn.Module):
            def __init__(self):
                super().__init__()
                self.w_gate = nn.Linear(d, hidden, bias=False)
                self.w_up = nn.Linear(d, hidden, bias=False)
                self.w_down = nn.Linear(hidden, d, bias=False)

            def forward(self, x):
                return self.w_down(torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x))

        self.attn = Attn()
        self.ffn = FFN()

    def forward(self, x):
        return x + self.attn(self.ln1(x)) + self.ffn(self.ln2(x))


class _TinyModel(nn.Module):
    def __init__(self, nblocks=3, d=32, hidden=48):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(d, hidden) for _ in range(nblocks)])


def _rand_model(seed=0):
    torch.manual_seed(seed)
    m = _TinyModel()
    for p in m.parameters():
        nn.init.normal_(p, std=0.1)
    return m


class TestDepthGrowth:
    def test_zero_block_is_identity(self):
        b = _TinyBlock()
        for p in b.parameters():
            nn.init.normal_(p, std=0.1)
        clone = clone_zero_block(b)
        x = torch.randn(2, 5, 32)
        out = clone(x)
        assert torch.equal(out, x), "zero-init block must be exact identity"

    def test_insert_preserves_function(self):
        m = _rand_model()
        x = torch.randn(2, 5, 32)
        ref = torch.cat([b(x if i == 0 else ref) for i, b in enumerate([])], dim=0) if False else None
        # manual forward through blocks
        def fwd(model, x):
            for b in model.blocks:
                x = b(x)
            return x
        before = fwd(m, x.clone())
        insert_identity_blocks(m, [1])
        after = fwd(m, x.clone())
        assert torch.equal(before, after), "depth insertion must be bit-exact"
        assert len(m.blocks) == 4

    def test_layer_idx_reindexed(self):
        m = _rand_model()
        insert_identity_blocks(m, [0, 2])
        idxs = [b.layer_idx for b in m.blocks]
        assert idxs == list(range(len(m.blocks))), f"bad reindex: {idxs}"

    def test_clone_has_nonzero_internals(self):
        """Identity output but nonzero internals — gradients flow immediately."""
        b = _TinyBlock()
        for p in b.parameters():
            nn.init.normal_(p, std=0.1)
        clone = clone_zero_block(b)
        assert clone.attn.q_proj.weight.abs().sum() > 0, "q_proj should stay nonzero"
        assert clone.attn.o_proj.weight.abs().sum() == 0, "o_proj must be zeroed"
        assert clone.ffn.w_down.weight.abs().sum() == 0, "w_down must be zeroed"
        assert clone.ffn.w_gate.weight.abs().sum() > 0, "w_gate should stay nonzero"


class TestFFNWidthGrowth:
    def test_width_growth_exact_fp32(self):
        torch.manual_seed(0)

        class FFN(nn.Module):
            def __init__(self, d=32, hidden=48):
                super().__init__()
                self.w_gate = nn.Linear(d, hidden, bias=False)
                self.w_up = nn.Linear(d, hidden, bias=False)
                self.w_down = nn.Linear(hidden, d, bias=False)

            def forward(self, x):
                return self.w_down(torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x))

        ffn = FFN()
        for p in ffn.parameters():
            nn.init.normal_(p, std=0.1)
        x = torch.randn(4, 32)
        before = ffn(x.clone())
        grow_ffn_width(ffn, 16)
        after = ffn(x.clone())
        err = (before - after).abs().max().item()
        assert err < 1e-5, f"width growth not exact in fp32: max err {err}"
        assert ffn.w_gate.weight.shape[0] == 64, "hidden should be 48+16=64"

    def test_width_growth_shapes(self):
        torch.manual_seed(0)
        ffn = type('F', (), {})()
        ffn.w_gate = nn.Linear(16, 24, bias=False)
        ffn.w_up = nn.Linear(16, 24, bias=False)
        ffn.w_down = nn.Linear(24, 16, bias=False)
        grow_ffn_width(ffn, 8)
        assert ffn.w_gate.weight.shape == (32, 16)
        assert ffn.w_down.weight.shape == (16, 32)

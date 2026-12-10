"""Degeneration-guard opt-out (decoding.DEGEN_GUARD_ENABLED).

The guard (same token x8 / <40% unique in last 20) is production UX —
it stops base models emitting infinite garbage — but fixed-length speed
probes (model competition prod3) became unmeasurable when qwen/lfm3
digit-spam truncated generation at 19-92 tokens. FORGE_DEGEN_GUARD=0
(or monkeypatching the module global) disables it; default stays ON.
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import forge.engine.decoding as decoding_mod
from forge.engine.decoding import StandardDecoding


class _DegenerateStub(nn.Module):
    """Always emits token 30 — maximally degenerate output."""

    def __init__(self, vocab=40, emit=30):
        super().__init__()
        self.vocab = vocab
        self.emit = emit
        self.blocks = [nn.Identity()]
        self.eos_token_id = vocab + 999

    def forward(self, idx, targets=None, past_key_values=None,
                use_cache=False, logits_last_only=False, **kw):
        logits = torch.full((idx.shape[0], idx.shape[1], self.vocab), -10.0)
        logits[:, :, self.emit] = 10.0
        if logits_last_only:
            logits = logits[:, -1:, :]
        if use_cache:
            prev = 0
            if past_key_values is not None:
                for e in past_key_values:
                    if e is not None:
                        prev = e[0].shape[-2]
                        break
            new_len = prev + idx.shape[1]
            presents = [(torch.zeros(idx.shape[0], 1, new_len, 4),
                         torch.zeros(idx.shape[0], 1, new_len, 4))]
            return logits, None, presents
        return logits, None


KW = {"max_new_tokens": 32, "temperature": 0.0, "top_p": 1.0,
      "top_k": 0, "repetition_penalty": 1.0}


def test_guard_on_truncates_degenerate_output():
    stub = _DegenerateStub()
    prompt = torch.tensor([[3, 5, 8]], dtype=torch.long)
    out = StandardDecoding().generate(stub, prompt, **KW)
    # same-token x8 trip: far short of the requested 32 new tokens
    assert out.shape[1] - prompt.shape[1] < KW["max_new_tokens"]


def test_guard_off_runs_full_length(monkeypatch):
    monkeypatch.setattr(decoding_mod, "DEGEN_GUARD_ENABLED", False)
    stub = _DegenerateStub()
    prompt = torch.tensor([[3, 5, 8]], dtype=torch.long)
    out = StandardDecoding().generate(stub, prompt, **KW)
    assert out.shape[1] - prompt.shape[1] == KW["max_new_tokens"]


def test_guard_default_enabled():
    # Tests run without FORGE_DEGEN_GUARD in the environment; the
    # production default must stay ON.
    assert os.environ.get("FORGE_DEGEN_GUARD", "1") == "1"
    assert decoding_mod.DEGEN_GUARD_ENABLED is True

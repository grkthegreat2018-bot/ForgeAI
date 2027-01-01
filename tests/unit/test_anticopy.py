"""AntiCopyPenalty — the dup-crisis generation-time prevention.

Verifies the DRY-style penalty math against the llama.cpp reference
semantics: penalty starts AT the allowed match length with exponent 0
(= multiplier) and grows exponentially beyond; the penalized token is
the reference continuation of the longest match; small overlaps below
the allowed length stay free.
"""
import torch

from forge.evolution.code_evolve import AntiCopyPenalty


def _logits(vocab=100):
    return torch.zeros(1, vocab)


class TestAntiCopyPenalty:
    def test_no_penalty_below_allowed(self):
        # ref contains "10 11 12 13"; gen shares only a 2-token suffix —
        # far below allowed=4 — no penalty anywhere.
        ref = [10, 11, 12, 13, 99]
        pen = AntiCopyPenalty(ref, allowed=4)
        lg = _logits()
        out = pen(lg, [7, 12, 13][:2])  # gen = [7, 12] shares len-1/2 tails
        assert torch.equal(out, torch.zeros(1, 100))

    def test_penalty_at_exactly_allowed(self):
        # gen copies exactly `allowed` tokens; continuation of the copy in
        # ref is token 14 — penalty == multiplier (exponent 0).
        ref = [10, 11, 12, 13, 14, 99]
        pen = AntiCopyPenalty(ref, multiplier=2.0, base=1.75, allowed=4)
        lg2 = _logits()
        out2 = pen(lg2.clone(), [10, 11, 12, 13])
        assert out2[0, 14].item() == -2.0
        # a non-continuation token is untouched
        assert out2[0, 15].item() == 0.0

    def test_penalty_grows_exponentially(self):
        ref = [10, 11, 12, 13, 14, 15, 99]
        pen = AntiCopyPenalty(ref, multiplier=1.0, base=2.0, allowed=2)
        lg = _logits()
        # gen copies ref[0:5] = 10 11 12 13 14 — match len 5, exponent 3
        out = pen(lg.clone(), [10, 11, 12, 13, 14])
        assert abs(out[0, 15].item() - (-(2.0 ** 3))) < 1e-6

    def test_free_small_overlap(self):
        # allowed=24 default: copying a 5-token idiom is free
        ref = list(range(10, 60))
        pen = AntiCopyPenalty(ref, allowed=24)
        lg = _logits()
        out = pen(lg.clone(), [10, 11, 12, 13, 14])
        assert torch.equal(out, torch.zeros(1, 100))

    def test_max_over_multiple_occurrences(self):
        # ref has the suffix pattern twice, once short once long — the
        # penalty must key on the LONGEST match continuation.
        ref = [10, 11, 50, 99, 10, 11, 12, 13, 51]
        pen = AntiCopyPenalty(ref, multiplier=1.0, base=2.0, allowed=2)
        lg = _logits()
        # gen ends with tokens 10 11 12 13 — matches ref[4:8] len 4
        out = pen(lg.clone(), [10, 11, 12, 13])
        # continuation ref[8]=51, exponent 4-2=2 → -4.0
        assert abs(out[0, 51].item() - (-4.0)) < 1e-6

    def test_scan_depth_cap_hard_ban(self):
        # copies longer than allowed+10 still penalize — saturate at the cap
        ref = list(range(10, 90))
        pen = AntiCopyPenalty(ref, multiplier=1.0, base=1.75, allowed=24)
        lg = _logits(vocab=100)
        gen = list(range(10, 60))  # 50-token verbatim copy, len >> cap
        out = pen(lg.clone(), gen)
        # continuation ref[50]=60, capped match len = 24+10=34 → exp 10
        expect = -(1.75 ** 10)
        assert abs(out[0, 60].item() - expect) < 1e-3

    def test_2d_and_1d_logits_shapes(self):
        # contract: callers use the RETURN value (clone-and-modify —
        # inference tensors forbid in-place mutation)
        ref = [10, 11, 12, 13, 14]
        pen = AntiCopyPenalty(ref, allowed=2)
        lg2 = torch.zeros(1, 100)
        out2 = pen(lg2, [10, 11, 12])
        assert out2[0, 13].item() < 0
        lg1 = torch.zeros(100)
        out1 = pen(lg1, [10, 11, 12])
        assert out1[13].item() < 0

    def test_empty_gen_and_empty_ref(self):
        pen = AntiCopyPenalty([1, 2, 3], allowed=2)
        lg = _logits()
        assert torch.equal(pen(lg.clone(), []), torch.zeros(1, 100))
        pen2 = AntiCopyPenalty([], allowed=2)
        assert torch.equal(pen2(lg.clone(), [1, 2, 3]), torch.zeros(1, 100))

    def test_stateless_under_reset(self):
        # batch refill can pass a SHORTER gen list after a longer one —
        # results must depend only on the current argument.
        ref = [10, 11, 12, 13, 14]
        pen = AntiCopyPenalty(ref, allowed=2)
        lg = _logits()
        pen(lg.clone(), [10, 11, 12, 13])
        out = pen(lg.clone(), [10])  # reset: len-1 match only — free
        assert torch.equal(out, torch.zeros(1, 100))

    def test_inference_tensor_logits(self):
        # Regression: decode produces inference tensors; in-place mutation
        # outside inference_mode raises. The processor must clone instead.
        ref = [10, 11, 12, 13, 14]
        pen = AntiCopyPenalty(ref, multiplier=2.0, allowed=2)
        with torch.inference_mode():
            lg = torch.zeros(1, 100)
        assert lg.is_inference()
        out = pen(lg, [10, 11, 12])  # must not raise
        assert out[0, 13].item() < 0
        # input untouched (no accidental aliasing of the inference tensor)
        assert lg[0, 13].item() == 0.0

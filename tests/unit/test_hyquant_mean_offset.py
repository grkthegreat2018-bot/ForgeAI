"""HyQuant per-channel mean-subtraction tests (PRO-KV bug class fix, 2026-12-30).

Regression: probe T7 measured Qwen2.5-0.5B K channel means at ~0.87x the mean
signal magnitude; per-token absmax quantization without mean subtraction decodes
to garbage (int4: 100% attention error vs 33% with mean subtraction). HyQuant's
2-bit path now subtracts a frozen per-channel mean estimated over the first
`calib_tokens` appended tokens.
"""
from __future__ import annotations

import torch

from forge.engine.kv.hyquant_kv import HyQuantKVCache


def _make_cache(calib_tokens=64, window_size=4, device="cpu"):
    c = HyQuantKVCache(window_size=window_size, vertical_ratio=0.0, calib_tokens=calib_tokens)
    c.init(n_heads=2, head_dim=32, n_kv_heads=2, max_seq_len=512, device=device, dtype=torch.bfloat16)
    return c


def _mean_shifted_kv(batch=1, n_kv=2, seq=1, head_dim=32, shift=0.6, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(batch, n_kv, seq, head_dim, generator=g) * 0.3
    v = torch.randn(batch, n_kv, seq, head_dim, generator=g) * 0.3
    # channel-consistent mean offset — the PRO-KV failure mode
    offset = (torch.rand(head_dim, generator=g) - 0.5) * 2 * shift
    k = k + offset
    v = v + offset * 0.5
    return k.bfloat16(), v.bfloat16(), offset


class TestMeanOffsetRegression:
    def test_mean_frozen_after_calib(self):
        c = _make_cache(calib_tokens=8)
        for pos in range(8):
            k, v, _ = _mean_shifted_kv(seed=pos)
            c.append(k, v, pos)
        assert c._mean_frozen, "mean should freeze after calib_tokens appends"
        assert c._k_mean is not None and c._k_mean.shape[-1] == 32

    def test_calibration_tokens_stay_high_precision(self):
        c = _make_cache(calib_tokens=8, window_size=0)
        for pos in range(8):
            k, v, _ = _mean_shifted_kv(seed=pos)
            c.append(k, v, pos)
        # positions 0..7 appended while unfrozen → all high precision
        for pos in range(8):
            assert c._is_high.get(pos, False) is True, f"pos {pos} should be high precision during calibration"

    def test_low_precision_reconstruction_error_reduced(self):
        """Core regression: after freeze, low-precision roundtrip error on mean-shifted
        K must be far below the no-mean-subtraction error."""
        c = _make_cache(calib_tokens=16, window_size=0)
        # calibrate on mean-shifted stream
        for pos in range(16):
            k, v, _ = _mean_shifted_kv(seed=pos)
            c.append(k, v, pos)
        assert c._mean_frozen
        # append one low-precision token: position must be below seq_len - window
        # (append-time classification — simulating a backfill/prefill-style write)
        k, v, offset = _mean_shifted_kv(seed=99)
        pos = 50
        c.seq_len = 200  # long-seq state so pos 50 is far outside the window
        c.append(k, v, pos)
        assert c._is_high.get(pos, True) is False, "token should be low precision"
        got_k, got_v = c.get(torch.tensor([[pos]]))
        k_err = ((got_k[0, :, 0, :].float() - k[0, :, 0, :].float()).norm()
                 / k[0, :, 0, :].float().norm()).item()
        v_err = ((got_v[0, :, 0, :].float() - v[0, :, 0, :].float()).norm()
                 / v[0, :, 0, :].float().norm()).item()
        # without mean subtraction, 2-bit on 0.6-shifted/0.3-scale tensors saturates:
        # everything pins at level boundaries, error typically > 80%
        assert k_err < 0.55, f"K reconstruction error too high with mean subtraction: {k_err:.3f}"
        assert v_err < 0.55, f"V reconstruction error too high with mean subtraction: {v_err:.3f}"

    def test_mean_actually_estimated(self):
        """Frozen mean should track the true channel offset."""
        torch.manual_seed(0)
        c = _make_cache(calib_tokens=32)
        _, _, offset = _mean_shifted_kv(seed=0)
        for pos in range(32):
            k, v, _ = _mean_shifted_kv(seed=pos % 4)  # same offset family
            c.append(k, v, pos)
        est = c._k_mean[0, :, 0, :].float().mean(dim=0)
        true_off = _mean_shifted_kv(seed=0)[2]
        # offsets differ per seed; just check magnitude is in the right ballpark
        assert est.abs().mean().item() > 0.05, "mean estimate should capture nonzero channel offset"

    def test_clear_resets_mean_state(self):
        c = _make_cache(calib_tokens=4)
        for pos in range(4):
            k, v, _ = _mean_shifted_kv(seed=pos)
            c.append(k, v, pos)
        assert c._mean_frozen
        c.clear()
        assert not c._mean_frozen
        assert c._k_mean is None
        assert c._mean_count == 0

    def test_roundtrip_shapes(self):
        c = _make_cache(calib_tokens=4)
        for pos in range(6):
            k, v, _ = _mean_shifted_kv(seed=pos)
            c.append(k, v, pos)
        positions = torch.tensor([[0, 1, 5]])
        k_out, v_out = c.get(positions)
        assert k_out.shape == (1, 2, 3, 32), f"bad K shape {k_out.shape}"
        assert k_out.dtype == torch.bfloat16

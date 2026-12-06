"""KVQ — Lloyd-Max low-bit KV quantization inspired by openset-llm.

This is a PyTorch port of the openset ``kvq.h`` ideas rather than a binary
copy of the AVX row format: K and V rows are optionally Hadamard-rotated,
scalar-quantized with Gaussian Lloyd-Max codebooks at 4/5/6 bits, packed into
a real little-endian bitstream, and reconstructed on read.  The packed row is
the persistent representation; packed nibbles/words are never exposed as
attention values.

The implementation is device-generic torch code (CUDA and CPU).  Bits are
packed in groups of eight values, so every group occupies exactly ``bits``
bytes regardless of head_dim.
"""
from __future__ import annotations

import math
import os

import torch

# The C implementation scales integer Lloyd-Max levels by KVQ_UNIT=0.025.
# This port stores floating-point levels directly in standard-deviation units,
# so no integer-unit scale is needed in the hot path.
_VALID_BITS = (4, 5, 6)


def _nearest_unit(x: float) -> int:
    return max(0, int(round(x)))


def gaussian_lloydmax(bits: int) -> tuple[list[float], list[float]]:
    """Lloyd-Max levels and thresholds for the positive half of N(0,1).

    Uses a moment-matching construction rather than a runtime optimiser:
    quantile centers over the positive half-normal distribution, then three
    Lloyd iterations to settle thresholds/centroids.  The full signed level
    is encoded by one sign bit plus ``bits-1`` magnitude bits, matching
    openset's KVQ layout.
    """
    if bits not in _VALID_BITS:
        raise ValueError(f"unsupported KVQ bit width {bits}; expected 4/5/6")
    nmag = 1 << (bits - 1)
    # Initial positive half-normal quantile centers.  erfinv is available in
    # torch and avoids a scipy dependency.
    probs = (torch.arange(nmag, dtype=torch.float64) + 0.5) / nmag
    z = math.sqrt(2.0) * torch.erfinv(probs)
    levels = z.tolist()
    for _ in range(4):
        thresholds = [(levels[i] + levels[i + 1]) * 0.5
                      for i in range(nmag - 1)]
        new_levels = []
        edges = [0.0] + thresholds + [10.0]
        # Half-normal bin means: sqrt(2/pi)*(exp(-a²/2)-exp(-b²/2))/(erf(b/sqrt2)-erf(a/sqrt2)).
        c = math.sqrt(2.0 / math.pi)
        for a, b in zip(edges[:-1], edges[1:]):
            num = c * (math.exp(-0.5 * a * a) - math.exp(-0.5 * b * b))
            den = math.erf(b / math.sqrt(2.0)) - math.erf(a / math.sqrt(2.0))
            new_levels.append(num / max(den, 1e-12))
        # Guard the tail and monotonicity.
        if not all(new_levels[i] < new_levels[i + 1] for i in range(nmag - 1)):
            break
        levels = new_levels
    thresholds = [(levels[i] + levels[i + 1]) * 0.5
                  for i in range(nmag - 1)]
    return levels, thresholds


_LM_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _lm_tables(bits: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (bits, str(device), str(dtype))
    if key not in _LM_CACHE:
        levels, thresholds = gaussian_lloydmax(bits)
        lv = torch.tensor(levels, device=device, dtype=torch.float32)
        th = torch.tensor(thresholds, device=device, dtype=torch.float32)
        _LM_CACHE[key] = (lv, th)
    return _LM_CACHE[key]


def fwht_lastdim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal fast Walsh-Hadamard transform over the last dimension."""
    n = x.shape[-1]
    if n <= 1 or (n & (n - 1)):
        return x
    y = x.float()
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], n)
        h *= 2
    return y / math.sqrt(n)


def pad_head_dim(x: torch.Tensor, multiple: int = 8) -> torch.Tensor:
    d = x.shape[-1]
    pad = (-d) % multiple
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 codes [..., D] into little-endian rows [..., D*bits/8].

    ``D`` must be a multiple of eight.  Packing is vectorised across rows;
    the static bit loops are tiny (32/40/48 operations for 4/5/6 bits).
    """
    if codes.dtype != torch.uint8:
        codes = codes.to(torch.uint8)
    d = codes.shape[-1]
    if d % 8:
        raise ValueError("pack_codes requires last dimension to be a multiple of 8")
    grouped = codes.reshape(*codes.shape[:-1], d // 8, 8)
    out = torch.zeros(*codes.shape[:-1], d // 8, bits,
                      dtype=torch.uint8, device=codes.device)
    for value_i in range(8):
        for bit_i in range(bits):
            bit = ((grouped[..., value_i] >> bit_i) & 1).to(torch.uint8)
            pos = value_i * bits + bit_i
            out[..., pos // 8] |= bit << (pos % 8)
    return out.reshape(*codes.shape[:-1], (d * bits) // 8)


def unpack_codes(packed: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes`; returns uint8 codes [..., dim]."""
    if dim % 8:
        raise ValueError("unpack_codes requires dim to be a multiple of 8")
    row_bytes = (dim * bits) // 8
    grouped = packed[..., :row_bytes].reshape(*packed.shape[:-1], dim // 8, bits)
    out = torch.zeros(*packed.shape[:-1], dim // 8, 8,
                      dtype=torch.uint8, device=packed.device)
    for value_i in range(8):
        val = torch.zeros_like(grouped[..., 0])
        for bit_i in range(bits):
            pos = value_i * bits + bit_i
            bit = (grouped[..., pos // 8] >> (pos % 8)) & 1
            val |= bit.to(torch.uint8) << bit_i
        out[..., value_i] = val
    return out.reshape(*packed.shape[:-1], dim)


def quantize_rows(x: torch.Tensor, bits: int, rotate: bool = True):
    """Quantize rows [..., D] to packed codes and fp32 gains.

    Returns ``(packed_uint8, gains_fp32, padded_dim, rotated)``.  Gains are
    least-squares row gains; indices are chosen from RMS-normalized Lloyd-Max
    Gaussian thresholds exactly as in openset's scalar quantizer.
    """
    if bits not in _VALID_BITS:
        raise ValueError(f"unsupported KVQ bit width {bits}; expected 4/5/6")
    orig_dtype = x.dtype
    d = x.shape[-1]
    xpad = pad_head_dim(x, 8)
    padded_dim = xpad.shape[-1]
    rotated = bool(rotate and (d & (d - 1)) == 0)
    xf = xpad.float()
    if rotated:
        xf = fwht_lastdim(xf)

    absx = xf.abs()
    rms = xf.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    lv, th = _lm_tables(bits, x.device, torch.float32)
    z = absx / rms
    # Count threshold crossings -> magnitude index. broadcasting th [n-1]
    idx = (z.unsqueeze(-1) > th).sum(dim=-1).to(torch.uint8)
    mag = lv[idx.long()]
    denom = mag.square().sum(dim=-1, keepdim=True).clamp(min=1e-12)
    gain = ((absx * mag).sum(dim=-1, keepdim=True) / denom).float()

    sign = (xf < 0).to(torch.uint8) << (bits - 1)
    codes = idx | sign
    packed = pack_codes(codes, bits)
    return packed, gain, padded_dim, rotated, orig_dtype


def dequantize_rows(packed: torch.Tensor, gains: torch.Tensor, bits: int,
                    padded_dim: int, head_dim: int, dtype: torch.dtype,
                    rotated: bool = True) -> torch.Tensor:
    """Reconstruct rows quantized by :func:`quantize_rows`."""
    lv, _ = _lm_tables(bits, packed.device, torch.float32)
    codes = unpack_codes(packed, bits, padded_dim)
    mag_idx = (codes & ((1 << (bits - 1)) - 1)).long()
    sign = (codes >> (bits - 1)) & 1
    mag = lv[mag_idx] * gains.float()
    sign_mul = 1.0 - 2.0 * sign.float()
    xf = mag * sign_mul
    if rotated and (head_dim & (head_dim - 1)) == 0:
        # fwht is self-inverse for an orthonormal transform; crop first so
        # the rotation length is the original head_dim, not the bit padding.
        full = xf.clone()
        full[..., :head_dim] = fwht_lastdim(xf[..., :head_dim])
        xf = full
    return xf[..., :head_dim].to(dtype)


def kvq_attention_decode(q: torch.Tensor, k_packed: torch.Tensor,
                         k_gains: torch.Tensor, v_packed: torch.Tensor,
                         v_gains: torch.Tensor, bits: int, padded_dim: int,
                         head_dim: int, rotated: bool,
                         chunk_size: int = 256,
                         v_center: torch.Tensor | None = None) -> torch.Tensor:
    """Single-query attention directly over packed KVQ rows.

    This is the torch-native fallback for openset's direct low-bit attention
    kernel.  It never materializes the full dequantized K/V cache: rows are
    unpacked one chunk at a time and combined with an online softmax.  The
    persistent cache therefore stays packed and peak decode activations are
    bounded by ``chunk_size`` rather than context length.

    The math uses fp32 accumulation and is not bit-identical to SDPA.  It is
    a memory-oriented portability path, not a substitute for a future fused
    Triton/CUDA kernel.  ``q`` is ``[B, H, 1, D]``; packed K/V are
    ``[B, H_kv, S, row_bytes]`` and gains are ``[B, H_kv, S, 1]``.
    """
    if q.dim() != 4 or q.shape[2] != 1:
        raise ValueError("kvq_attention_decode expects q [B,H,1,D]")
    if bits not in _VALID_BITS:
        raise ValueError(f"unsupported KVQ bit width {bits}; expected 4/5/6")
    B, H, _, D = q.shape
    Bk, Hkv, S, _ = k_packed.shape
    if Bk != B or v_packed.shape[:3] != (B, Hkv, S):
        raise ValueError("packed K/V batch/head/sequence shapes do not match q")
    if D != head_dim or H % Hkv:
        raise ValueError("q head_dim/head count incompatible with KVQ cache")
    if S <= 0:
        raise ValueError("KVQ attention requires at least one cached token")

    if (q.is_cuda
            and os.environ.get("FORGE_KVQ_TRITON", "1").lower()
            not in ("0", "false", "no", "off")):
        from forge.quant.kvq_triton import (
            kvq_attention_decode_triton, triton_available)
        if triton_available():
            return kvq_attention_decode_triton(
                q, k_packed, k_gains, v_packed, v_gains, bits, padded_dim,
                head_dim, rotated, v_center=v_center)
        # No triton on a CUDA build: fall through to the torch path rather
        # than letting the triton wrapper raise and kill decode.

    # Hadamard rotation is orthonormal and self-inverse.  Rotate the tiny
    # query once, attend in rotated space, then inverse-rotate only the
    # output vector — no per-key rotation work is needed in the hot loop.
    qf = q.float()
    if rotated and (head_dim & (head_dim - 1)) == 0:
        qf = fwht_lastdim(qf)
    n_rep = H // Hkv
    qg = qf.reshape(B, Hkv, n_rep, head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    m = torch.full((B, Hkv, n_rep), float("-inf"),
                   device=q.device, dtype=torch.float32)
    l = torch.zeros_like(m)
    acc = torch.zeros(B, Hkv, n_rep, head_dim,
                      device=q.device, dtype=torch.float32)
    chunk = max(8, int(chunk_size))
    for start in range(0, S, chunk):
        end = min(S, start + chunk)
        kd = dequantize_rows(
            k_packed[:, :, start:end], k_gains[:, :, start:end], bits,
            padded_dim, head_dim, torch.float32, rotated=False)
        vd = dequantize_rows(
            v_packed[:, :, start:end], v_gains[:, :, start:end], bits,
            padded_dim, head_dim, torch.float32, rotated=False)
        scores = torch.einsum("bhrd,bhkd->bhrk", qg, kd) * scale
        cm = scores.max(dim=-1).values
        m_new = torch.maximum(m, cm)
        alpha = torch.exp(m - m_new)
        p = torch.exp(scores - m_new.unsqueeze(-1))
        acc = acc * alpha.unsqueeze(-1) + torch.einsum(
            "bhrk,bhkd->bhrd", p, vd)
        l = l * alpha + p.sum(dim=-1)
        m = m_new

    out = acc / l.clamp(min=1e-12).unsqueeze(-1)
    if rotated and (head_dim & (head_dim - 1)) == 0:
        out = fwht_lastdim(out)
    if v_center is not None:
        # K rows need no explicit center term here: a constant key offset
        # adds the same score to every position and cancels in softmax.
        # Values do not cancel, so restore their original-space center.
        out = out + v_center.float()
    return out.reshape(B, H, 1, head_dim).to(q.dtype)


def bits_per_value_bytes(bits: int) -> float:
    if bits not in _VALID_BITS:
        raise ValueError(f"unsupported KVQ bit width {bits}; expected 4/5/6")
    return bits / 8.0

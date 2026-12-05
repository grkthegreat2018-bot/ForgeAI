"""Experimental Triton direct-attention reader for packed KVQ rows.

The kernel decodes packed Lloyd-Max rows inside the attention loop.  It is
intentionally narrow: batch/query-head parallel, single decode token, causal
prefix already exact, no masks/sinks/sliding windows.  Python wrappers keep
rotation and value-center handling outside the kernel.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None

from forge.quant.kvq import _lm_tables, fwht_lastdim


if triton is not None:

    @triton.jit
    def _decode_rows(ptr, gain_ptr, levels_ptr, n_off, row_stride,
                     gain_stride, valid_rows, bits: tl.constexpr,
                     padded_dim: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_D: tl.constexpr):
        d_off = tl.arange(0, BLOCK_D)
        group = d_off // 8
        value_i = d_off % 8
        dmask = d_off < padded_dim
        mask = valid_rows[:, None] & dmask[None, :]
        codes = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.int32)
        for bit_i in tl.static_range(bits):
            pos = value_i * bits + bit_i
            byte_i = group * bits + pos // 8
            bit_p = pos % 8
            b = tl.load(ptr + n_off[:, None] * row_stride + byte_i[None, :],
                        mask=mask, other=0).to(tl.int32)
            codes |= ((b >> bit_p) & 1) << bit_i
        mag_mask = (1 << (bits - 1)) - 1
        mag_i = codes & mag_mask
        sign = (codes >> (bits - 1)) & 1
        level = tl.load(levels_ptr + mag_i, mask=mask, other=0.0)
        gain = tl.load(gain_ptr + n_off * gain_stride,
                       mask=valid_rows, other=0.0)
        sign_mul = 1.0 - 2.0 * sign.to(tl.float32)
        out = level * gain[:, None] * sign_mul
        return tl.where(mask, out, 0.0)


    @triton.jit
    def _kvq_attn_kernel(q_ptr, k_ptr, kg_ptr, v_ptr, vg_ptr, levels_ptr,
                         out_ptr, S,
                         k_sb, k_sh, k_sn, kg_sb, kg_sh, kg_sn,
                         v_sb, v_sh, v_sn, vg_sb, vg_sh, vg_sn,
                         Hkv: tl.constexpr, NREP: tl.constexpr,
                         bits: tl.constexpr, padded_dim: tl.constexpr,
                         row_bytes: tl.constexpr, head_dim: tl.constexpr,
                         scale, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        head = pid % (Hkv * NREP)
        b = pid // (Hkv * NREP)
        hkv = head // NREP
        rep = head % NREP

        d_off = tl.arange(0, BLOCK_D)
        dmask = d_off < head_dim
        q_index = ((b * Hkv + hkv) * NREP + rep) * head_dim + d_off
        q = tl.load(q_ptr + q_index, mask=dmask, other=0.0)

        k_base = b * k_sb + hkv * k_sh
        kg_base = b * kg_sb + hkv * kg_sh
        v_base = b * v_sb + hkv * v_sh
        vg_base = b * vg_sb + hkv * vg_sh

        m = -float("inf")
        l = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for start in range(0, S, BLOCK_N):
            n_off = start + tl.arange(0, BLOCK_N)
            valid = n_off < S
            kd = _decode_rows(k_ptr + k_base, kg_ptr + kg_base, levels_ptr,
                              n_off, k_sn, kg_sn, valid, bits, padded_dim,
                              BLOCK_N, BLOCK_D)
            scores = tl.sum(q[None, :] * kd, axis=1) * scale
            scores = tl.where(valid, scores, -float("inf"))
            cm = tl.max(scores, axis=0)
            m_new = tl.maximum(m, cm)
            alpha = tl.exp(m - m_new)
            p = tl.exp(scores - m_new)
            vd = _decode_rows(v_ptr + v_base, vg_ptr + vg_base, levels_ptr,
                              n_off, v_sn, vg_sn, valid, bits, padded_dim,
                              BLOCK_N, BLOCK_D)
            acc = acc * alpha + tl.sum(p[:, None] * vd, axis=0)
            l = l * alpha + tl.sum(p, axis=0)
            m = m_new
        out = acc / tl.maximum(l, 1e-12)
        tl.store(out_ptr + q_index, out, mask=dmask)


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n - 1).bit_length())


def triton_available() -> bool:
    return triton is not None and torch.cuda.is_available()


def kvq_attention_decode_triton(
        q: torch.Tensor, k_packed: torch.Tensor, k_gains: torch.Tensor,
        v_packed: torch.Tensor, v_gains: torch.Tensor, bits: int,
        padded_dim: int, head_dim: int, rotated: bool,
        block_n: int = 64,
        v_center: torch.Tensor | None = None) -> torch.Tensor:
    """CUDA direct reader with the same contract as ``kvq_attention_decode``.

    Centers are intentionally not handled here; the caller adds/restores them
    in original space after the inverse rotation.
    """
    if not triton_available():
        raise RuntimeError("Triton KVQ attention requires CUDA + triton")
    if q.dim() != 4 or q.shape[2] != 1:
        raise ValueError("q must be [B,H,1,D]")
    B, H, _, D = q.shape
    Bk, Hkv, S, row_bytes = k_packed.shape
    if Bk != B or D != head_dim or H % Hkv:
        raise ValueError("q shape incompatible with packed KVQ cache")
    nrep = H // Hkv
    qf = q.float()
    if rotated and (head_dim & (head_dim - 1)) == 0:
        qf = fwht_lastdim(qf)
    qg = qf.reshape(B, Hkv, nrep, head_dim).contiguous()
    out = torch.empty_like(qg)

    levels, _ = _lm_tables(bits, q.device, torch.float32)
    block_d = max(16, _next_pow2(padded_dim))
    grid = (B * H,)
    scale = 1.0 / (float(head_dim) ** 0.5)
    _kvq_attn_kernel[grid](
        qg, k_packed, k_gains, v_packed, v_gains, levels, out,
        S,
        k_packed.stride(0), k_packed.stride(1), k_packed.stride(2),
        k_gains.stride(0), k_gains.stride(1), k_gains.stride(2),
        v_packed.stride(0), v_packed.stride(1), v_packed.stride(2),
        v_gains.stride(0), v_gains.stride(1), v_gains.stride(2),
        Hkv, nrep, bits, padded_dim, row_bytes, head_dim, scale,
        BLOCK_N=block_n, BLOCK_D=block_d, num_warps=4)
    if rotated and (head_dim & (head_dim - 1)) == 0:
        out = fwht_lastdim(out)
    if v_center is not None:
        out = out + v_center.float().expand(B, Hkv, nrep, head_dim)
    return out.reshape(B, H, 1, head_dim).to(q.dtype)

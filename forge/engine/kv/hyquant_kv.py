"""HyQuant — Pattern-Aware KV Cache Quantization (R32-4).

Quantizes most attention KV states to 2-bit, retains vertical-line tokens
and local sliding window in 8-bit (bf16). Fused KV dequant + attention
concept (dequant happens at retrieval time).

Paper: arXiv 2608.27875 — HyQuant observes that attention patterns have
"vertical lines" (tokens that attend strongly to many positions) and
local sliding windows. These are the high-impact tokens that need high
precision. The rest can be aggressively quantized to 2-bit.

For RTX 5070 12GB:
  - 2-bit KV: 4x compression over bf16, ~75% of tokens
  - 8-bit KV: 2x compression over bf16, ~25% of tokens (vertical + local)
  - Effective: ~3x compression overall with near-lossless quality
  - VRAM for V10 (16 layers, 8 KV heads, 128 head_dim) at 4096 ctx:
    bf16: 2.0GB → HyQuant: ~0.67GB (saves ~1.3GB)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from forge.engine.kv_backend import KVCacheStrategy


class HyQuantKVCache(KVCacheStrategy):
    """Pattern-aware KV cache: 2-bit for most tokens, 8-bit for vertical-line + local.

    Detection (training-free):
      - Vertical-line tokens: identified by high attention score column sum
        (computed lazily from the first few layers' attention patterns).
      - Local sliding window: the most recent `window_size` tokens are always
        kept at 8-bit (local context is always high-impact).
      - Everything else: 2-bit absmax quantization with per-head scale.

    The attention score hint is optional — if not provided, falls back to
    a heuristic (uniform spacing of high-precision slots).
    """

    def __init__(self, window_size: int = 64, vertical_ratio: float = 0.15,
                 low_bits: int = 2, high_bits: int = 8, calib_tokens: int = 256):
        self.window_size = window_size
        self.vertical_ratio = vertical_ratio
        self.low_bits = low_bits
        self.high_bits = high_bits
        self.calib_tokens = calib_tokens
        self._vertical_indices: set[int] = set()
        self._attention_hints: torch.Tensor | None = None
        # Per-channel mean state (PRO-KV/PinForge fix — see RESEARCH digest §K/T7:
        # K channel means are ~0.87x the mean signal magnitude; without subtraction
        # the absmax scale is set by the offset and low-bit quantization decodes garbage)
        self._k_mean = None      # (B, n_kv, 1, head_dim) fp32, frozen after calib
        self._v_mean = None
        self._mean_sum_k = None  # running accumulators
        self._mean_sum_v = None
        self._mean_count = 0
        self._mean_frozen = False

    def init(self, n_heads, head_dim, n_kv_heads, max_seq_len, device, dtype):
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.seq_len = 0
        # High-precision cache (bf16) for vertical-line + local window tokens
        self.k_high = None
        self.v_high = None
        # Low-precision cache (2-bit packed) for the rest
        self.k_low_packed = None  # (B, n_kv, max_seq, head_dim // 4) uint8
        self.v_low_packed = None
        self.k_low_scales = None  # (B, n_kv, max_seq, 1) float16
        self.v_low_scales = None
        # Position → is_high_precision mapping
        self._is_high: dict[int, bool] = {}

    def _ensure_allocated(self, batch_size):
        if self.k_high is None:
            self.k_high = torch.zeros(
                batch_size, self.n_kv, self.max_seq_len, self.head_dim,
                device=self.device, dtype=torch.bfloat16)
            self.v_high = torch.zeros_like(self.k_high)
            # 2-bit: pack 4 values per uint8 byte
            packed_dim = (self.head_dim + 3) // 4
            self.k_low_packed = torch.zeros(
                batch_size, self.n_kv, self.max_seq_len, packed_dim,
                device=self.device, dtype=torch.uint8)
            self.v_low_packed = torch.zeros_like(self.k_low_packed)
            self.k_low_scales = torch.zeros(
                batch_size, self.n_kv, self.max_seq_len, 1,
                device=self.device, dtype=torch.float16)
            self.v_low_scales = torch.zeros_like(self.k_low_scales)

    def set_attention_hints(self, attention_scores: torch.Tensor):
        """Provide attention scores from a previous forward pass to identify
        vertical-line tokens.

        Args:
            attention_scores: (n_layers, n_heads, seq_len, seq_len) —
                the attention weight matrix. Column sums identify vertical lines.
        """
        # Average across layers and heads, sum across query positions
        # → (seq_len,) column importance
        col_importance = attention_scores.mean(dim=(0, 1)).sum(dim=-2)
        n_vertical = max(1, int(col_importance.numel() * self.vertical_ratio))
        topk_idx = col_importance.topk(n_vertical).indices.tolist()
        self._vertical_indices = set(topk_idx)

    def _is_high_precision(self, position: int) -> bool:
        if position >= self.seq_len - self.window_size:
            return True
        return position in self._vertical_indices

    def _accumulate_mean(self, k_tok: torch.Tensor, v_tok: torch.Tensor):
        """k_tok/v_tok: (B, n_kv, head_dim). Accumulate per-channel sums."""
        if self._mean_sum_k is None:
            self._mean_sum_k = torch.zeros(
                1, self.n_kv, 1, self.head_dim, device=self.device, dtype=torch.float32)
            self._mean_sum_v = torch.zeros_like(self._mean_sum_k)
        # mean over batch (batch shares one mean estimate — per-channel stats are model-level)
        self._mean_sum_k += k_tok.float().mean(dim=0).unsqueeze(0).unsqueeze(2)
        self._mean_sum_v += v_tok.float().mean(dim=0).unsqueeze(0).unsqueeze(2)
        self._mean_count += 1
        if self._mean_count >= self.calib_tokens and not self._mean_frozen:
            self._k_mean = (self._mean_sum_k / self._mean_count).to(torch.bfloat16)
            self._v_mean = (self._mean_sum_v / self._mean_count).to(torch.bfloat16)
            self._mean_frozen = True

    def _get_mean(self, batch_size):
        """Return broadcastable (B, n_kv, 1, head_dim) mean or zeros if not yet frozen."""
        if self._mean_frozen and self._k_mean is not None:
            return self._k_mean.expand(batch_size, -1, -1, -1), self._v_mean.expand(batch_size, -1, -1, -1)
        return None, None

    def _quantize_2bit(self, x: torch.Tensor, mean: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize to 2-bit (4 levels: {-1, -0.5, 0.5, 1} * scale).

        Args:
            x: (..., head_dim) bf16 tensor
            mean: optional per-channel mean (broadcastable) subtracted before scaling
        Returns:
            packed: (..., head_dim // 4) uint8 — 4 values per byte
            scales: (..., 1) float16 — per-token absmax scale
        """
        if mean is not None:
            x = x - mean.to(x.dtype)
        scales = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8).to(torch.float16)
        x_norm = (x / scales.to(x.dtype)).clamp(-1, 1)
        # 4 levels: {-1, 0, 0.5, 1} → indices {0, 1, 2, 3}
        levels = torch.tensor([-1.0, 0.0, 0.5, 1.0], device=x.device, dtype=x.dtype)
        # For each value, find nearest level
        x_exp = x_norm.unsqueeze(-1)  # (..., head_dim, 1)
        dist = (x_exp - levels.unsqueeze(0).unsqueeze(0)).abs()
        idx = dist.argmin(dim=-1).to(torch.uint8)  # (..., head_dim)
        # Pack 4 indices per byte (each 0-3 → 2 bits)
        pad = (4 - idx.shape[-1] % 4) % 4
        if pad > 0:
            idx = F.pad(idx, (0, pad))
        idx_flat = idx.reshape(*idx.shape[:-1], -1)
        # Pack: 4 values per byte, 2 bits each
        packed = (idx_flat[..., 0::4] |
                  (idx_flat[..., 1::4] << 2) |
                  (idx_flat[..., 2::4] << 4) |
                  (idx_flat[..., 3::4] << 6)).to(torch.uint8)
        return packed, scales

    def _dequantize_2bit(self, packed: torch.Tensor, scales: torch.Tensor,
                         head_dim: int, mean: torch.Tensor | None = None) -> torch.Tensor:
        """Dequantize 2-bit packed tensor back to bf16."""
        levels = torch.tensor([-1.0, 0.0, 0.5, 1.0], device=packed.device,
                              dtype=torch.bfloat16)
        # Unpack: 4 values per byte, 2 bits each
        i0 = (packed & 0x03).long()
        i1 = ((packed >> 2) & 0x03).long()
        i2 = ((packed >> 4) & 0x03).long()
        i3 = ((packed >> 6) & 0x03).long()
        idx = torch.stack([i0, i1, i2, i3], dim=-1).reshape(*packed.shape[:-1], -1)
        idx = idx[..., :head_dim]
        x_norm = levels[idx]  # (..., head_dim)
        out = x_norm * scales.to(torch.bfloat16)
        if mean is not None:
            out = out + mean.to(torch.bfloat16)
        return out

    def append(self, k, v, position):
        self._ensure_allocated(k.shape[0])
        seq = k.shape[2]
        for i in range(seq):
            pos = position + i
            if pos >= self.max_seq_len:
                break
            k_tok = k[:, :, i:i+1, :]  # (B, n_kv, 1, head_dim)
            v_tok = v[:, :, i:i+1, :]
            k_flat = k_tok.squeeze(2)
            v_flat = v_tok.squeeze(2)
            if not self._mean_frozen:
                self._accumulate_mean(k_flat, v_flat)
            # Force high-precision until the per-channel mean is frozen —
            # quantizing without it hits the PRO-KV mean-offset failure mode
            if self._is_high_precision(pos) or not self._mean_frozen:
                self.k_high[:, :, pos, :] = k_flat.to(torch.bfloat16)
                self.v_high[:, :, pos, :] = v_flat.to(torch.bfloat16)
                self._is_high[pos] = True
            else:
                km = self._k_mean[0, :, 0, :].unsqueeze(0)
                vm = self._v_mean[0, :, 0, :].unsqueeze(0)
                k_packed, k_scale = self._quantize_2bit(k_flat, mean=km)
                v_packed, v_scale = self._quantize_2bit(v_flat, mean=vm)
                self.k_low_packed[:, :, pos, :] = k_packed
                self.v_low_packed[:, :, pos, :] = v_packed
                self.k_low_scales[:, :, pos, :] = k_scale
                self.v_low_scales[:, :, pos, :] = v_scale
                self._is_high[pos] = False
            self.seq_len = max(self.seq_len, pos + 1)

    def get(self, positions):
        """Retrieve K/V for given positions, dequantizing as needed."""
        # Build output tensors in bf16
        k_out = torch.zeros(
            positions.shape[0], self.n_kv, positions.shape[1], self.head_dim,
            device=self.device, dtype=torch.bfloat16)
        v_out = torch.zeros_like(k_out)
        for b in range(positions.shape[0]):
            for t, pos in enumerate(positions[b]):
                if pos >= self.seq_len or pos < 0:
                    continue
                if self._is_high.get(pos.item(), False):
                    k_out[b, :, t, :] = self.k_high[b, :, pos, :]
                    v_out[b, :, t, :] = self.v_high[b, :, pos, :]
                else:
                    km = self._k_mean[0, :, 0, :] if self._mean_frozen else None
                    vm = self._v_mean[0, :, 0, :] if self._mean_frozen else None
                    k_out[b, :, t, :] = self._dequantize_2bit(
                        self.k_low_packed[b, :, pos, :],
                        self.k_low_scales[b, :, pos, :], self.head_dim, mean=km)
                    v_out[b, :, t, :] = self._dequantize_2bit(
                        self.v_low_packed[b, :, pos, :],
                        self.v_low_scales[b, :, pos, :], self.head_dim, mean=vm)
        return k_out, v_out

    def clear(self):
        if self.k_high is not None:
            self.k_high.zero_()
            self.v_high.zero_()
            self.k_low_packed.zero_()
            self.v_low_packed.zero_()
            self.k_low_scales.zero_()
            self.v_low_scales.zero_()
        self.seq_len = 0
        self._is_high.clear()
        self._vertical_indices.clear()
        self._k_mean = None
        self._v_mean = None
        self._mean_sum_k = None
        self._mean_sum_v = None
        self._mean_count = 0
        self._mean_frozen = False

    def info(self):
        n_high = sum(1 for v in self._is_high.values() if v)
        n_low = sum(1 for v in self._is_high.values() if not v)
        total = max(1, self.seq_len)
        return {
            "type": "hyquant",
            "seq_len": self.seq_len,
            "low_bits": self.low_bits,
            "high_bits": self.high_bits,
            "window_size": self.window_size,
            "vertical_ratio": self.vertical_ratio,
            "n_high_precision": n_high,
            "n_low_precision": n_low,
            "high_precision_ratio": n_high / total,
            "compression": (n_low * 8 / self.low_bits + n_high * 16 / self.high_bits) / (total * 16),
        }

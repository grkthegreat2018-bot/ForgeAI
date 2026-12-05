"""Pre-allocated KV cache and output unpacking for ConfigurableResearchLLM."""
import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

KVCache = tuple[torch.Tensor, torch.Tensor]

__all__ = [
    "KVCache",
    "PreAllocatedKVCache",
    "create_kv_cache",
    "unpack_output_with_kv",
]



class PreAllocatedKVCache:
    """Pre-allocated KV cache — O(1) append instead of O(n) torch.cat per token.

    Allocates max_seq_len slots upfront. Each attention layer writes new k/v
    into the buffer by index, then reads a view of the filled portion.
    This eliminates the O(n²) tensor growth from torch.cat in generation loops.

    With quantize="int8": stores K/V as int8 with per-token scale (q8_0 style),
    halving cache memory. Dequantization happens on read in get_layer().
    This matches llama.cpp's q8_0 KV cache approach.

    Usage:
        cache = PreAllocatedKVCache(n_layers, batch, n_kv_heads, max_seq_len, head_dim, dtype, device)
        # In generation loop:
        cache.advance()  # increment position
        # Pass cache.get_layer(i) as past_key_value to attention
        # Attention writes new k/v via cache.append(i, k_new, v_new)
    """

    def __init__(self, n_layers: int, batch: int, n_kv_heads: int,
                 max_seq_len: int, head_dim: int, dtype: torch.dtype,
                 device: torch.device, n_kv_heads_per_layer: list | None = None,
                 quantize: str = "none",
                 ring_windows: list[int | None] | None = None):
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.position = 0  # current fill position (shared across layers)
        self.quantize = quantize  # "none", "int8", "int4", "kv4", "kv5", "kv6"
        self._dtype = dtype
        self.head_dim = head_dim
        self._kvq_bits = (int(quantize[-1]) if quantize in ("kv4", "kv5", "kv6")
                          else 0)
        self._kvq_store_dim = 0
        self._kvq_padded_dim = 0
        self._kvq_rotate = bool(head_dim and (head_dim & (head_dim - 1)) == 0)
        # SealKV-inspired centering: keys/values often carry a persistent
        # per-channel offset that rotation cannot remove.  Estimate one
        # fixed center from the prefill and subtract it before Lloyd-Max
        # quantization.  The key-center score offset is constant across
        # positions and cancels in softmax; the value center is added back
        # on read.  Disable with FORGE_KVQ_CENTER=0 for the original rows.
        self._kvq_center = bool(
            self._kvq_bits
            and os.environ.get("FORGE_KVQ_CENTER", "1").lower()
            not in ("0", "false", "no", "off"))
        # int4: packed nibbles in uint8 (Q6/Q77 — per-channel K, per-token
        # V, verified ~lossless at 4-bit on full-attn layers). K channel
        # scales are a RUNNING absmax [B,nkv,1,D]; when a new token grows
        # a channel's max the stored K column is requantized (rare after
        # warm-up). V scales are per-token [B,nkv,T,1] — fully incremental.
        self._k4_absmax: list | None = None

        # Support per-layer head counts (e.g. GQA with different n_kv_heads)
        if n_kv_heads_per_layer is None:
            n_kv_heads_per_layer = [n_kv_heads] * n_layers

        # Skip cache allocation for layers with 0 KV heads (conv layers)
        self.n_kv_heads_per_layer = n_kv_heads_per_layer

        # SWA ring KV (d2 strict-lossless): a sliding-window layer only ever
        # reads the last W keys, so its buffer is capped at min(max_seq_len, W)
        # and position p writes to slot p % W. Attention is permutation-
        # invariant over keys, so wrapped storage is mathematically identical
        # to the masked full buffer. Unquantized path only — the int8 scales
        # buffers would need the same wrap bookkeeping.
        if ring_windows is None or quantize != "none":
            ring_windows = [None] * n_layers
        self.ring_caps = [
            min(max_seq_len, w) if w else None for w in ring_windows]

        if quantize == "int8":
            # INT8 quantized cache: store int8 values + fp16 per-token scale
            # Memory: 1 byte/element + 2 bytes/scale per (B, n_kv, T) = ~50% of fp16
            cache_dtype = torch.int8
            scale_dtype = torch.float16
        elif quantize == "int4":
            # INT4 packed cache: 2 nibbles per byte — [B,nkv,T,D//2] uint8.
            cache_dtype = torch.uint8
            scale_dtype = torch.float16
            if head_dim % 2:
                raise ValueError("int4 KV cache requires even head_dim")
            self._k4_absmax = []
        elif self._kvq_bits:
            # KVQ (openset-llm port): true bit-packed rows.  Eight scalar
            # values occupy exactly ``bits`` bytes; row gains are fp32.
            cache_dtype = torch.uint8
            scale_dtype = torch.float32
            padded = ((head_dim + 7) // 8) * 8
            self._kvq_padded_dim = padded
            self._kvq_store_dim = (padded * self._kvq_bits) // 8
        else:
            if quantize != "none":
                raise ValueError(
                    f"unknown preallocated KV quantization {quantize!r}; "
                    "expected none/int8/int4/kv4/kv5/kv6")
            cache_dtype = dtype
            scale_dtype = dtype

        self.k_caches = []
        self.v_caches = []
        self.k_scales = []
        self.v_scales = []
        self._kvq_k_centers = []
        self._kvq_v_centers = []
        for i in range(n_layers):
            nkvh = n_kv_heads_per_layer[i]
            if nkvh == 0:
                # Conv layer — no KV cache needed
                self.k_caches.append(None)
                self.v_caches.append(None)
                self.k_scales.append(None)
                self.v_scales.append(None)
                self._kvq_k_centers.append(None)
                self._kvq_v_centers.append(None)
                continue
            cap = self.ring_caps[i] or max_seq_len
            if quantize == "int4":
                store_dim = head_dim // 2
            elif self._kvq_bits:
                store_dim = self._kvq_store_dim
            else:
                store_dim = head_dim
            k = torch.zeros(batch, nkvh, cap, store_dim, dtype=cache_dtype, device=device)
            v = torch.zeros(batch, nkvh, cap, store_dim, dtype=cache_dtype, device=device)
            self.k_caches.append(k)
            self.v_caches.append(v)
            if self._kvq_bits:
                self._kvq_k_centers.append(torch.zeros(
                    batch, nkvh, 1, head_dim, dtype=torch.float32,
                    device=device))
                self._kvq_v_centers.append(torch.zeros(
                    batch, nkvh, 1, head_dim, dtype=torch.float32,
                    device=device))
            else:
                self._kvq_k_centers.append(None)
                self._kvq_v_centers.append(None)
            if quantize == "int4":
                # V per-token scales [B,nkv,T,1]; K channel absmax [B,nkv,1,D].
                self.k_scales.append(None)
                self.v_scales.append(torch.zeros(
                    batch, nkvh, cap, 1, dtype=scale_dtype, device=device))
                self._k4_absmax.append(torch.zeros(
                    batch, nkvh, 1, head_dim, dtype=scale_dtype,
                    device=device))
            elif quantize == "int8" or self._kvq_bits:
                # Per-token scale/gain: (B, n_kv, max_seq_len, 1)
                ks = torch.zeros(batch, nkvh, max_seq_len, 1, dtype=scale_dtype, device=device)
                vs = torch.zeros(batch, nkvh, max_seq_len, 1, dtype=scale_dtype, device=device)
                self.k_scales.append(ks)
                self.v_scales.append(vs)
            else:
                self.k_scales.append(None)
                self.v_scales.append(None)

        # Per-row slot validity for ring layers: the CUDA-graph decode
        # mask is a broadcast ``slot <= pos`` allow that cannot express
        # "this row's stream only occupies some slots" (batched left-pad
        # or continuous-batching refill). Every append marks the slots it
        # wrote, so un-refined rows reproduce the broadcast mask exactly;
        # callers may unmark per row to exclude stale KV. [B, W] bool.
        self.ring_valid = [
            (torch.zeros(batch, self.ring_caps[i], dtype=torch.bool,
                         device=device)
             if self.ring_caps[i] is not None else None)
            for i in range(n_layers)]

    def ring_cap(self, layer_idx: int) -> int | None:
        """Ring-buffer capacity for a sliding-window layer, else None."""
        return self.ring_caps[layer_idx]

    def get_layer(self, layer_idx: int) -> KVCache | None:
        """Get the (k, v) view for a layer, or None if at position 0.

        Ring layers return the last min(pos, C) keys in POSITION ORDER —
        a cat of the two buffer slices when the ring has wrapped (slot
        p % C holds position p). Small copy once pos > C; W is tiny.
        """
        if self.position == 0 or self.k_caches[layer_idx] is None:
            return None
        pos = self.position
        ring_c = self.ring_caps[layer_idx]
        if ring_c is not None and pos > ring_c:
            s = pos % ring_c
            k = torch.cat([self.k_caches[layer_idx][:, :, s:],
                           self.k_caches[layer_idx][:, :, :s]], dim=2)
            v = torch.cat([self.v_caches[layer_idx][:, :, s:],
                           self.v_caches[layer_idx][:, :, :s]], dim=2)
            return (k, v)
        if ring_c is not None:
            pos = min(pos, ring_c)
        if self.quantize != "none":
            return self.kv_slice(layer_idx, pos)
        k = self.k_caches[layer_idx][:, :, :pos]
        v = self.v_caches[layer_idx][:, :, :pos]
        return (k, v)

    def append(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """Write new k/v at the current position and advance (per-layer)."""
        if self.k_caches[layer_idx] is None:
            return  # conv layer, no cache
        T = k_new.shape[-2]
        pos = self.position
        ring_c = self.ring_caps[layer_idx]
        if ring_c is not None:
            # Ring write: position p lands in slot p % C. Only the last C
            # tokens of a >C append are in-window — earlier writes would
            # be overwritten anyway (dup index order is unspecified).
            n = min(T, ring_c)
            idx = torch.arange(pos + T - n, pos + T,
                               device=k_new.device) % ring_c
            self.k_caches[layer_idx].index_copy_(2, idx, k_new[..., -n:, :])
            self.v_caches[layer_idx].index_copy_(2, idx, v_new[..., -n:, :])
            rv = self.ring_valid[layer_idx]
            if rv is not None:
                rv.index_fill_(1, idx, True)
            return
        if pos + T > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: pos={pos} + T={T} > max_seq_len={self.max_seq_len}. "
                f"Increase max_seq_len or use a paged/evicting KV cache strategy."
            )
        if self.quantize == "int8":
            # Quantize: scale = max(abs(x)) / 127, q = round(x / scale)
            k_scale = k_new.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            v_scale = v_new.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            k_q = torch.clamp(torch.round(k_new / k_scale), -128, 127).to(torch.int8)
            v_q = torch.clamp(torch.round(v_new / v_scale), -128, 127).to(torch.int8)
            self.k_caches[layer_idx][:, :, pos:pos + T] = k_q
            self.v_caches[layer_idx][:, :, pos:pos + T] = v_q
            self.k_scales[layer_idx][:, :, pos:pos + T] = k_scale.to(torch.float16)
            self.v_scales[layer_idx][:, :, pos:pos + T] = v_scale.to(torch.float16)
        elif self.quantize == "int4":
            self._append_int4(layer_idx, k_new, v_new, pos, T)
        elif self._kvq_bits:
            self._append_kvq(layer_idx, k_new, v_new, pos, T)
        else:
            self.k_caches[layer_idx][:, :, pos:pos + T] = k_new
            self.v_caches[layer_idx][:, :, pos:pos + T] = v_new

    # ── int4 packed storage ──────────────────────────────────────────

    @staticmethod
    def _pack4(q: torch.Tensor) -> torch.Tensor:
        """int8 values in [-8,7] -> packed uint8 [..., D//2] (2 nibbles/byte)."""
        u = (q + 8).to(torch.uint8)
        return u[..., 0::2] | (u[..., 1::2] << 4)

    @staticmethod
    def _unpack4(p: torch.Tensor, head_dim: int) -> torch.Tensor:
        """packed uint8 [..., D//2] -> int8 values in [-8,7] [..., D]."""
        lo = (p & 0x0F).to(torch.int16) - 8
        hi = (p >> 4).to(torch.int16) - 8
        out = torch.stack([lo, hi], dim=-1).reshape(*p.shape[:-1], head_dim)
        return out.to(torch.int8)

    def _append_int4(self, i: int, k_new: torch.Tensor,
                     v_new: torch.Tensor, pos: int, T: int):
        absmax = self._k4_absmax[i]
        new_max = k_new.abs().amax(dim=2, keepdim=True)          # [B,nkv,1,D]
        upd = torch.maximum(absmax, new_max.to(absmax.dtype))
        grew = (upd > absmax).any(-1, keepdim=False)             # [B,nkv,1]
        if pos and bool(grew.any()):
            # A channel's running max grew -> stored K column was packed
            # under the old scale; dequant + repack only that channel's
            # entries. Rare after the first few hundred tokens.
            old = self._unpack4(self.k_caches[i][:, :, :pos],
                                self.k_caches[i].shape[-1] * 2)
            s_old = absmax.float() / 7.0
            s_new = upd.float() / 7.0
            q = torch.clamp(torch.round(
                old.float() * s_old / s_new.clamp(min=1e-8)),
                -8, 7).to(torch.int8)
            self.k_caches[i][:, :, :pos] = self._pack4(q)
        self._k4_absmax[i] = upd
        k_scale = upd.float() / 7.0
        k_q = torch.clamp(torch.round(
            k_new.float() / k_scale.clamp(min=1e-8)), -8, 7).to(torch.int8)
        v_scale = v_new.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        v_q = torch.clamp(torch.round(
            v_new.float() / v_scale), -8, 7).to(torch.int8)
        self.k_caches[i][:, :, pos:pos + T] = self._pack4(k_q)
        self.v_caches[i][:, :, pos:pos + T] = self._pack4(v_q)
        self.v_scales[i][:, :, pos:pos + T] = v_scale.to(torch.float16)

    def _append_kvq(self, i: int, k_new: torch.Tensor,
                    v_new: torch.Tensor, pos: int, T: int):
        """Store K/V as openset-style Lloyd-Max bit-packed rows."""
        from forge.quant.kvq import quantize_rows
        k_in, v_in = k_new, v_new
        if self._kvq_center:
            if pos == 0:
                # The first prefill is the only point where a contiguous
                # block of rows is visible at once.  Freeze its per-channel
                # mean as the center for the rest of the stream; updating it
                # later would invalidate rows already packed under the old
                # center.  This is a small semantic port of SealKV's sealed
                # block offset removal, without re-encoding older blocks.
                self._kvq_k_centers[i].copy_(
                    k_new.float().mean(dim=2, keepdim=True))
                self._kvq_v_centers[i].copy_(
                    v_new.float().mean(dim=2, keepdim=True))
            k_in = k_new.float() - self._kvq_k_centers[i]
            v_in = v_new.float() - self._kvq_v_centers[i]
        kq, kg, _, _, _ = quantize_rows(k_in, self._kvq_bits,
                                        rotate=self._kvq_rotate)
        vq, vg, _, _, _ = quantize_rows(v_in, self._kvq_bits,
                                        rotate=self._kvq_rotate)
        self.k_caches[i][:, :, pos:pos + T] = kq
        self.v_caches[i][:, :, pos:pos + T] = vq
        self.k_scales[i][:, :, pos:pos + T] = kg
        self.v_scales[i][:, :, pos:pos + T] = vg

    def kvq_attention_decode(self, layer_idx: int, q: torch.Tensor,
                             n: int, chunk_size: int = 256):
        """Single-token attention over this layer's packed KVQ rows.

        Unlike ``kv_slice`` this does not materialize the full dequantized
        K/V prefix.  It is intended for eager decode-only use; CUDA graphs
        still require dense tensor views and therefore use the normal path.
        """
        if not self._kvq_bits:
            raise ValueError("kvq_attention_decode requires quantize=kv4/kv5/kv6")
        from forge.quant.kvq import kvq_attention_decode
        return kvq_attention_decode(
            q, self.k_caches[layer_idx][:, :, :n],
            self.k_scales[layer_idx][:, :, :n],
            self.v_caches[layer_idx][:, :, :n],
            self.v_scales[layer_idx][:, :, :n],
            self._kvq_bits, self._kvq_padded_dim, self.head_dim,
            self._kvq_rotate, chunk_size=chunk_size,
            v_center=(self._kvq_v_centers[layer_idx]
                      if self._kvq_center else None))

    def kv_slice(self, layer_idx: int, n: int):
        """First n entries dequantized — the read path for attention.

        Replaces direct ``k_caches[i][:, :, :n]`` reads which silently
        returned int8/packed buffers under quantize!=none."""
        k = self.k_caches[layer_idx][:, :, :n]
        v = self.v_caches[layer_idx][:, :, :n]
        if self.quantize == "int8":
            k = k.to(self._dtype) * \
                self.k_scales[layer_idx][:, :, :n].to(self._dtype)
            v = v.to(self._dtype) * \
                self.v_scales[layer_idx][:, :, :n].to(self._dtype)
        elif self.quantize == "int4":
            hd = k.shape[-1] * 2
            ks = (self._k4_absmax[layer_idx].float() / 7.0)
            k = (self._unpack4(k, hd).float() * ks).to(self._dtype)
            v = (self._unpack4(v, hd).float() *
                 self.v_scales[layer_idx][:, :, :n].float()).to(self._dtype)
        elif self._kvq_bits:
            from forge.quant.kvq import dequantize_rows
            k = dequantize_rows(
                k, self.k_scales[layer_idx][:, :, :n], self._kvq_bits,
                self._kvq_padded_dim, self.head_dim, self._dtype,
                rotated=self._kvq_rotate)
            v = dequantize_rows(
                v, self.v_scales[layer_idx][:, :, :n], self._kvq_bits,
                self._kvq_padded_dim, self.head_dim, self._dtype,
                rotated=self._kvq_rotate)
            if self._kvq_center:
                k = (k.float() + self._kvq_k_centers[layer_idx]).to(self._dtype)
                v = (v.float() + self._kvq_v_centers[layer_idx]).to(self._dtype)
        return k, v

    def advance(self, n: int = 1):
        """Advance the fill position by n tokens."""
        self.position += n

    def reset(self):
        """Reset to empty (start of new sequence)."""
        self.position = 0
        if self.pos_t is not None:
            self.pos_t.zero_()
        for rv in getattr(self, 'ring_valid', []):
            if rv is not None:
                rv.zero_()
        if self._kvq_center:
            for centers in (self._kvq_k_centers, self._kvq_v_centers):
                for center in centers:
                    if center is not None:
                        center.zero_()

    # ── Graph-safe tensor-position mode ──────────────────────────────────
    # For CUDA-graph decode capture: python-int `position` and `[:pos]`
    # slices bake into a graph at capture time, freezing the context
    # length. With pos_t set (device scalar), append_t writes via
    # index_copy_ and callers read the FULL buffer, masking future slots
    # via attention_bias — every op stays tensor-driven and replayable.

    pos_t: torch.Tensor | None = None

    # Read horizon for the pos_t path: attention reads k_caches[:, :, :view_len].
    # None = full buffer.  Set per CUDA-graph capture so each bucket's graph
    # replays attention over a fixed-length VIEW of the same storage —
    # switching buckets at decode time costs zero data movement.
    view_len: int | None = None

    def enable_tensor_pos(self):
        """Switch to device-tensor position mode for graph capture."""
        if self.quantize != "none":
            raise ValueError(
                "quantized KV cache is incompatible with pos_t/CUDA-graph "
                "path (kv_view returns raw packed storage)")
        dev = next((k.device for k in self.k_caches if k is not None),
                   torch.device('cuda'))
        self.pos_t = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos_t.fill_(self.position)

    def sync_tensor_pos(self):
        """Copy python position into pos_t (call before each replay)."""
        if self.pos_t is not None:
            self.pos_t.fill_(self.position)

    def append_t(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """Device-indexed write at pos_t — capturable inside a CUDA graph."""
        if self.k_caches[layer_idx] is None or self.pos_t is None:
            return
        ring_c = self.ring_caps[layer_idx]
        if ring_c is not None:
            # Ring write stays tensor-driven: slot = pos_t % C.
            idx = self.pos_t % ring_c
        else:
            # Clamp rather than trust pos_t < cap: an OOB index_copy_
            # fires an async srcIndex device assert that poisons the
            # whole context — a wrong-slot write degrades one row
            # instead (decode callers bound pos < max_seq_len anyway).
            idx = self.pos_t.clamp(
                max=self.k_caches[layer_idx].shape[2] - 1)
        self.k_caches[layer_idx].index_copy_(2, idx, k_new)
        self.v_caches[layer_idx].index_copy_(2, idx, v_new)
        if ring_c is not None:
            rv = self.ring_valid[layer_idx]
            if rv is not None:
                rv.index_fill_(1, idx, True)

    def kv_view(self, layer_idx: int):
        """k/v read view honoring view_len (pos_t path only)."""
        k = self.k_caches[layer_idx]
        v = self.v_caches[layer_idx]
        if k is None:
            return None, None
        if self.view_len is not None:
            return k[:, :, :self.view_len], v[:, :, :self.view_len]
        return k, v

    @property
    def filled(self) -> int:
        return self.position

    def cache_memory_mb(self) -> float:
        """Estimate current KV cache memory usage in MB."""
        total = 0
        for i in range(self.n_layers):
            if self.k_caches[i] is None:
                continue
            k_bytes = self.k_caches[i].element_size() * self.k_caches[i].numel()
            v_bytes = self.v_caches[i].element_size() * self.v_caches[i].numel()
            total += k_bytes + v_bytes
            if self.quantize == "int8":
                total += self.k_scales[i].element_size() * self.k_scales[i].numel()
                total += self.v_scales[i].element_size() * self.v_scales[i].numel()
            elif self.quantize == "int4":
                total += self._k4_absmax[i].element_size() * self._k4_absmax[i].numel()
                total += self.v_scales[i].element_size() * self.v_scales[i].numel()
            elif self._kvq_bits:
                total += self.k_scales[i].element_size() * self.k_scales[i].numel()
                total += self.v_scales[i].element_size() * self.v_scales[i].numel()
                if self._kvq_center:
                    total += self._kvq_k_centers[i].element_size() * self._kvq_k_centers[i].numel()
                    total += self._kvq_v_centers[i].element_size() * self._kvq_v_centers[i].numel()
        return total / 1e6


def create_kv_cache(model: nn.Module, max_total: int, batch: int = 1,
                    device: torch.device | None = None,
                    quantize: str = "none") -> PreAllocatedKVCache:
    """Build a PreAllocatedKVCache sized for *model* with per-layer head counts.

    Handles hybrid conv/attention architectures (e.g. LFM2.5): conv layers get
    0 KV heads to avoid wasting VRAM.  This replaces the open-coded cache
    construction that was duplicated across self_play and inference modules.
    """
    cfg = model.config
    n_kv_heads = cfg.n_kv_heads if cfg.n_kv_heads is not None else cfg.n_heads
    head_dim = getattr(cfg, 'head_dim', None) or (cfg.d_model // cfg.n_heads)
    if getattr(cfg, 'use_diff_attn', False) or cfg.attn_type == "diff":
        # Differential attention stores two q/k groups per head slot.
        head_dim *= 2
    dtype = next(model.parameters()).dtype
    if device is None:
        device = next(model.parameters()).device

    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None:
        n_kv_heads_per_layer = [
            n_kv_heads if (i < len(layer_types)
                           and ("attention" in str(layer_types[i])
                                or "attn" in str(layer_types[i])))
            else 0
            for i in range(cfg.n_layers)
        ]
    else:
        n_kv_heads_per_layer = None

    # SWA ring KV: sliding-window layers cap their buffer at the window —
    # decode length is then bounded only by the full-attention layers.
    ring_windows = None
    if getattr(cfg, "swa_ring_kv", False) and layer_types is not None:
        win = getattr(cfg, "sliding_window", None)
        if win:
            swa = ("attention_swa", "sliding_attention", "swa", "attn_swa")
            ring_windows = [
                win if (i < len(layer_types)
                        and str(layer_types[i]) in swa) else None
                for i in range(cfg.n_layers)
            ]

    return PreAllocatedKVCache(
        n_layers=cfg.n_layers, batch=batch, n_kv_heads=n_kv_heads,
        max_seq_len=min(cfg.max_seq_len, max_total),
        head_dim=head_dim, dtype=dtype, device=device,
        n_kv_heads_per_layer=n_kv_heads_per_layer,
        ring_windows=ring_windows,
        quantize=quantize,
    )


def unpack_output_with_kv(out) -> tuple[torch.Tensor, KVCache | None]:
    """Unpack a model forward output into (logits, past_kv).

    Handles:
      - (logits, loss, presents) and (logits, presents) tuple shapes
        emitted by ConfigurableResearchLLM.
      - HuggingFace ModelOutput dataclasses (CausalLMOutputWithPast, etc.)
        which expose .logits and .past_key_values attributes.
    Replaces the 3-4 line ``if isinstance(out, tuple): ...`` block repeated
    across inference paths.
    """
    # HuggingFace ModelOutput (CausalLMOutputWithPast, BaseModelOutputWithPast, etc.)
    if hasattr(out, "logits"):
        logits = out.logits
        past_kv = getattr(out, "past_key_values", None)
        return logits, past_kv
    # Some HF base-model outputs use last_hidden_state instead of logits
    if hasattr(out, "last_hidden_state") and not hasattr(out, "logits"):
        return out.last_hidden_state, getattr(out, "past_key_values", None)
    if isinstance(out, tuple):
        logits = out[0]
        past_kv = out[2] if len(out) > 2 else out[1]
        return logits, past_kv
    return out, None



"""SnapKV: observation-window KV cache eviction.

Inspired by SnapKV (Li et al., 2024): use attention scores from an initial
"observation window" to identify important tokens globally, then evict
low-importance tokens from the cache.

The key insight: attention patterns from recent tokens (observation window)
are good predictors of which older tokens will be important for future
attention. Tokens that receive high attention from the observation window
are "heavy hitters" and should be retained.

This is a pure runtime change — no weight modification, no training.

Usage:
    from forge.engine.kv.snapkv import SnapKVCache
    cache = SnapKVCache(observation_window=128, budget=512)
"""

import logging

import torch

logger = logging.getLogger(__name__)


def _is_kv_entry(entry) -> bool:
    return (isinstance(entry, tuple) and len(entry) == 2
            and torch.is_tensor(entry[0]) and torch.is_tensor(entry[1])
            and entry[0].dim() >= 3 and entry[0].shape == entry[1].shape)


class SnapKVCache:
    """KV cache with SnapKV observation-window eviction.

    Structure:
    - Observation window: last `observation_window` tokens (always retained)
    - Budget region: top-`budget` tokens by accumulated attention score
    - When cache exceeds budget + observation_window, evict lowest-score tokens

    The attention scores are accumulated from the observation window's
    attention patterns, giving a data-driven importance ranking.
    """

    def __init__(self, observation_window: int = 128, budget: int = 512,
                 n_kv_heads: int = 2, head_dim: int = 128,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 query_window: int | None = None):
        self.obs_window = observation_window
        self.query_window = query_window
        self.budget = budget
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        self.k_cache = None
        self.v_cache = None
        self.attention_scores = None  # [n_kv, max_capacity] accumulated scores
        self.seq_len = 0
        self.max_capacity = budget + observation_window
        self.compact_over = self.max_capacity
        self.activation_capture_threshold = self.max_capacity
        self.max_seq_len = 0
        self.evictions = 0
        self.stage2_compactions = 0
        self.last_keep_positions = None
        self._activation_replays = {}
        self._activation_replay_len = 0
        self._activation_replay_meta = {}
        self._prefill_importance = None
        self._query_tap = None
        self.pointer_run = 0
        self.pointer_threshold = 0.05
        self.pointer_prefetches = 0
        self.last_pointer = None
        self._cold_store = None
        self._cold_cap_warned = False
        self.recall_events = 0
        self.recalled_tokens = 0

    def init(self, n_heads: int, head_dim: int, n_kv_heads: int,
             max_seq_len: int, device: str, dtype: torch.dtype):
        """KVCacheStrategy geometry hook used by engine activation."""
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.budget = max(1, min(self.budget, max_seq_len))
        self.obs_window = max(0, min(self.obs_window, max_seq_len))
        self.max_capacity = self.budget + self.obs_window
        self.compact_over = self.max_capacity
        self.activation_capture_threshold = self.max_capacity
        self.clear()

    def set_activation_replays(self, replays: dict[int, object], seq_len: int,
                               meta: dict | None = None):
        """Install one-shot prefill attention-replay callbacks.

        SnapKV needs observation-window attention weights. The engine's KV²
        activation capture can regenerate those weights exactly without a
        second model forward; the callbacks are consumed on first compaction
        because generated tokens invalidate the captured position mapping.
        """
        self._activation_replays = dict(replays or {})
        self._activation_replay_len = int(seq_len)
        self._activation_replay_meta = dict(meta or {})

    def clear_activation_replays(self):
        self._activation_replays = {}
        self._activation_replay_len = 0
        self._activation_replay_meta = {}

    def set_query_tap(self, tap, max_run=0, threshold=0.05):
        """Install/disable the copy-pointer decode-query tap.

        The engine owns the tap lifecycle; the cache only reads it during
        compaction. ``None`` disables prefetching entirely.
        """
        self._query_tap = tap
        if tap is None:
            self.pointer_run = 0
        else:
            self.pointer_run = max(0, int(max_run))
            self.pointer_threshold = float(threshold)

    def _get_cold_store(self, create=False):
        """Enabled lazily so FORGE_KV_COLD=0 is exactly the old path."""
        from forge.engine.kv.kv2_kv import KVColdTierStore, kv_cold_enabled
        if not kv_cold_enabled():
            self._cold_store = None
            return None
        if self._cold_store is None and create:
            self._cold_store = KVColdTierStore()
        return self._cold_store

    def bf16_or_dtype(self):
        """Return bf16 if using bf16 dtype (saves 2x VRAM for attention scores),
        otherwise return the configured dtype."""
        return torch.bfloat16 if self.dtype == torch.bfloat16 else self.dtype

    def _ensure_buffer(self, B: int, T: int, dtype: torch.dtype):
        """Ensure pre-allocated buffer is large enough for B batch, T new tokens."""
        needed = max(self.max_capacity + T, self.seq_len + T)
        if self.k_cache is None:
            self.k_cache = torch.zeros(B, self.n_kv, needed, self.head_dim,
                                       device=self.device, dtype=dtype)
            self.v_cache = torch.zeros_like(self.k_cache)
            self.attention_scores = torch.zeros(B, self.n_kv, needed,
                                                device=self.device, dtype=self.bf16_or_dtype())
        elif self.k_cache.shape[2] < needed:
            new_size = max(needed, self.k_cache.shape[2] * 2)
            new_k = torch.zeros(B, self.n_kv, new_size, self.head_dim,
                                device=self.device, dtype=self.k_cache.dtype)
            new_v = torch.zeros_like(new_k)
            new_scores = torch.zeros(B, self.n_kv, new_size,
                                     device=self.device, dtype=self.attention_scores.dtype)
            new_k[:, :, :self.seq_len] = self.k_cache[:, :, :self.seq_len]
            new_v[:, :, :self.seq_len] = self.v_cache[:, :, :self.seq_len]
            new_scores[:, :, :self.seq_len] = self.attention_scores[:, :, :self.seq_len]
            self.k_cache = new_k
            self.v_cache = new_v
            self.attention_scores = new_scores

    def append(self, k: torch.Tensor, v: torch.Tensor, position: int,
               attention_weights: torch.Tensor | None = None):
        """Append K/V and optionally update importance scores.

        Args:
            k, v: [B, n_kv, T, head_dim]
            position: logical position
            attention_weights: [B, n_kv, T, current_cache_size] from last
                              attention computation (for importance scoring)
        """
        B, _, T, _ = k.shape
        self._ensure_buffer(B, T, k.dtype)

        # Update attention scores from observation window
        if attention_weights is not None and self.seq_len > 0:
            # attention_weights: [B, n_kv, T, cache_size]
            # Accumulate: each cached token's importance = sum of attention it receives
            scores = attention_weights.sum(dim=2)  # [B, n_kv, cache_size]
            cs = scores.shape[-1]
            if cs <= self.seq_len:
                self.attention_scores[:, :, :cs] += scores
            else:
                self.attention_scores[:, :, :self.seq_len] += scores[:, :, :self.seq_len]

        # Write new tokens to buffer at current position (no torch.cat)
        end = self.seq_len + T
        self.k_cache[:, :, self.seq_len:end].copy_(k)
        self.v_cache[:, :, self.seq_len:end].copy_(v)
        self.attention_scores[:, :, self.seq_len:end].zero_()
        self.seq_len = end

        # Evict if over capacity
        if self.seq_len > self.max_capacity:
            self._evict()

    def _evict(self):
        """Evict lowest-importance tokens, keeping observation window."""
        total = self.seq_len
        n_to_evict = total - self.max_capacity

        # Observation window = last obs_window tokens (protected)
        obs_start = total - self.obs_window

        # Score the non-observation tokens
        candidate_scores = self.attention_scores[:, :, :obs_start].mean(dim=1)  # [B, obs_start]
        # Average across batch
        candidate_scores = candidate_scores.mean(dim=0)  # [obs_start]

        # Use topk to find highest-scoring tokens to keep (O(n log k) vs O(n log n) sort)
        n_keep = obs_start - n_to_evict
        _, keep_indices = torch.topk(candidate_scores, n_keep)
        keep_indices = keep_indices.sort()[0]

        # Keep mask: True for retained tokens
        keep = torch.zeros(total, dtype=torch.bool, device=self.device)
        keep[keep_indices] = True
        keep[obs_start:] = True  # always keep observation window

        # Compact buffer: copy kept entries to front (no reallocation)
        # Buffers may be larger than `total` (growth slack) — mask only the
        # first `total` slots or the boolean index will not broadcast.
        new_seq_len = keep.sum().item()
        self.k_cache[:, :, :new_seq_len] = self.k_cache[:, :, :total][:, :, keep]
        self.v_cache[:, :, :new_seq_len] = self.v_cache[:, :, :total][:, :, keep]
        self.attention_scores[:, :, :new_seq_len] = \
            self.attention_scores[:, :, :total][:, :, keep]
        self.seq_len = new_seq_len

    def _shared_importance(self, entries, seq_len: int, replay_fns=None,
                           positions: torch.Tensor | None = None,
                           replay_len: int = 0):
        """Return per-position importance shared across one layer group.

        ``positions`` maps physical slots in the possibly-compacted cache
        back to original prefill token positions. Replay attention is
        therefore gathered by original position, not by compressed-slot
        index. Generated positions outside the captured prefill use the
        key-redundancy proxy; the protected tail, not stale exact evidence,
        is responsible for retaining recent tokens.
        """
        device = entries[0][1].device
        if positions is None or positions.numel() != seq_len:
            positions = torch.arange(seq_len, device=device)
        else:
            positions = positions.to(device)
        from forge.engine.kv.kv2_kv import (
            head_aggregate, keydiff_scores, merge_exact_scores)
        proxies = [keydiff_scores(k).float().mean(dim=(0, 1))
                   for _idx, k, _v in entries]
        fallback = torch.stack(proxies).mean(dim=0)
        if self._prefill_importance is not None:
            full = self._prefill_importance.to(device=device, dtype=torch.float32)
            return merge_exact_scores(full, positions, fallback), True
        if replay_fns and replay_len > 0:
            # Lookahead decode queries extend, not replace, the window.
            qwindow = (max(self.obs_window, int(self.query_window or 0))
                       + int(self._activation_replay_meta.get("lookahead", 0) or 0))
            qpos = torch.arange(max(0, replay_len - qwindow), replay_len,
                                device=device)
            total = None
            score = self._activation_replay_meta.get("score_layers")
            score_entries = [e for e in entries
                             if score is None or e[0] in score] or entries
            for idx, _k, _v in score_entries:
                out = replay_fns[idx](qpos)
                attn = out[0] if isinstance(out, (list, tuple)) else out
                if attn.shape[-1] != replay_len or attn.shape[-2] != qpos.numel():
                    raise ValueError(
                        f"SnapKV replay shape {tuple(attn.shape)} does not match "
                        f"({qpos.numel()}, {replay_len})")
                layer = merge_exact_scores(head_aggregate(attn), positions,
                                           fallback)
                total = layer if total is None else total + layer
            return total / len(score_entries), True

        # Honest degradation when prefill attention replay is unavailable:
        # use the key-redundancy proxy rather than pretending zero-filled
        # SnapKV scores contain information.
        return fallback, False

    def compact_past_kv(self, past_kv, **kw):
        """Compact live per-layer presents with SnapKV survivor positions.

        Attention ``(k, v)`` entries are compacted with one shared survivor
        set; hybrid conv/SSM state entries pass through by identity. Exact
        observation-window attention is available for the first post-prefill
        compaction when the engine activation capture is enabled.

        With FORGE_KV_COLD enabled (default), a single uniform length group
        admits evicted logical positions to a full-fidelity pinned-host cold
        tier. When the decode-query copy pointer looks just before a cold
        span, the missing positions are spliced into the candidate region
        before the protected tail. The unmodified SnapKV scoring/eviction
        then runs on that augmented cache with the same hot budget, so recall
        is an iso-budget swap rather than extra hot memory.

        This is the ForgeAI variant of KVFetch's temporal channel
        (arXiv:2610.08811), replacing the filtered low-bit tier with exact
        pinned-host K/V. Probe evidence (32-char passkey needle, lookahead
        16, LFM3): hot-only pointer F32 23/36 exact hits, with recall 34/36;
        the capacity floor broke (1024/2% 0/6 -> 4/6, 2048/2% 0/6 -> 6/6);
        fair after-lookahead copy fraction 0.877 -> 0.977. LFM3 attention KV
        is approximately 22.5 KB/token across 11 attention layers in bf16,
        so the default 1024 MB cold cap is about 46K logical tokens.
        """
        if not isinstance(past_kv, (list, tuple)):
            return past_kv
        groups: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        for layer_idx, entry in enumerate(past_kv):
            if _is_kv_entry(entry):
                k, v = entry
                groups.setdefault(k.shape[-2], []).append((layer_idx, k, v))
        if not groups:
            return past_kv

        out = list(past_kv)
        changed = False
        single_group = len(groups) == 1
        cold_store = self._get_cold_store(create=single_group)
        cold_active = cold_store is not None and single_group
        for group_seq_len, group_entries in groups.items():
            if group_seq_len <= self.max_capacity:
                continue
            entries = group_entries
            positions = getattr(entries[0][1], "_forge_positions", None)
            seq_len = group_seq_len
            recall_info = None
            if cold_active:
                try:
                    from forge.engine.kv.kv2_kv import (
                        build_cold_recall_augmentation, cold_logical_positions)
                    positions = cold_logical_positions(entries, positions)
                    recall_info = build_cold_recall_augmentation(
                        entries, positions, cold_store, self._query_tap,
                        kept=self.max_capacity, recent=self.obs_window,
                        max_run=self.pointer_run,
                        threshold=self.pointer_threshold,
                        tail=self.obs_window)
                    if recall_info is not None:
                        entries = recall_info["entries"]
                        positions = recall_info["positions"]
                        seq_len = int(positions.numel())
                except Exception as e:
                    logger.warning("SnapKV cold-tier recall failed; using "
                                   "unaugmented compaction: %s", e)
                    entries = group_entries
                    positions = cold_logical_positions(
                        entries, getattr(entries[0][1], "_forge_positions", None))
                    seq_len = group_seq_len
                    recall_info = None

            replay_fns = None
            if (self._activation_replays
                    and all(idx in self._activation_replays
                            for idx, _k, _v in entries)):
                replay_fns = self._activation_replays
            try:
                scores, used_replay = self._shared_importance(
                    entries, seq_len, replay_fns, positions,
                    self._activation_replay_len)
            except Exception:
                scores, used_replay = self._shared_importance(
                    entries, seq_len, None, positions,
                    self._activation_replay_len)

            if (used_replay and self._prefill_importance is None
                    and self._activation_replay_len == seq_len):
                # Observation-query importance over prefill positions is
                # static. Cache the small [seq_len] vector and release the
                # much larger activation/replay closures immediately.
                self._prefill_importance = scores.detach().cpu().clone()
                self.clear_activation_replays()

            from forge.engine.kv.kv2_kv import env_span_boost
            scores = env_span_boost(scores, positions)
            if self._query_tap is not None and self.pointer_run > 0:
                try:
                    from forge.engine.kv.kv2_kv import pointer_prefetch_scores
                    if torch.is_tensor(positions) and positions.numel() == seq_len:
                        pos_in = positions
                    else:
                        pos_in = torch.arange(seq_len, device=entries[0][1].device)
                    att = self._query_tap.newest_attention(entries, pos_in)
                    scores, p = pointer_prefetch_scores(
                        scores, positions, att, kept=self.max_capacity,
                        recent=self.obs_window, max_run=self.pointer_run,
                        threshold=self.pointer_threshold)
                    if p is not None:
                        self.pointer_prefetches += 1
                        self.last_pointer = p
                except Exception as e:
                    logger.warning("KV pointer prefetch failed; continuing without it: %s", e)

            tail = min(self.obs_window, seq_len)
            cand_end = seq_len - tail
            n_scored = min(max(int(self.budget), 1), max(cand_end, 0))
            device = entries[0][1].device
            if n_scored > 0:
                top = scores[:cand_end].topk(n_scored).indices.sort()[0]
            else:
                top = torch.empty(0, dtype=torch.long, device=device)
            if tail:
                tail_pos = torch.arange(cand_end, seq_len, device=device)
                keep = torch.cat([top, tail_pos])
            else:
                keep = top
            for layer_idx, k, v in entries:
                out[layer_idx] = (k[:, :, keep], v[:, :, keep])

            if cold_active:
                try:
                    from forge.engine.kv.kv2_kv import (
                        kv_cold_cap_bytes, update_cold_after_compaction)
                    if recall_info is not None:
                        kept_logical = positions[keep]
                        order = kept_logical.argsort()
                        sorted_positions = kept_logical.index_select(0, order)
                        reordered = {}
                        for layer_idx, _k, _v in entries:
                            k_out, v_out = out[layer_idx]
                            dim = k_out.dim() - 2
                            order_in = order.to(k_out.device)
                            k_sorted = k_out.index_select(dim, order_in)
                            v_sorted = v_out.index_select(dim, order_in)
                            k_sorted._forge_positions = sorted_positions.to(k_sorted.device)
                            reordered[layer_idx] = (k_sorted, v_sorted)
                        for layer_idx, entry in reordered.items():
                            out[layer_idx] = entry
                        self.recall_events += 1
                        self.recalled_tokens += int(recall_info["count"])
                    _added, capped = update_cold_after_compaction(
                        cold_store, entries, positions, keep,
                        (recall_info["recalled_positions"]
                         if recall_info is not None else None),
                        kv_cold_cap_bytes())
                    if capped and not self._cold_cap_warned:
                        logger.warning("SnapKV cold-tier store reached "
                                       "FORGE_KV_COLD_MB; new admissions stop "
                                       "until recalls free space")
                        self._cold_cap_warned = True
                except Exception as e:
                    logger.warning("SnapKV cold-tier bookkeeping failed; "
                                   "continuing without it: %s", e)

            self.evictions += 1
            self.last_keep_positions = (None if recall_info is not None
                                        and cold_active else keep)
            if used_replay:
                self.stage2_compactions += 1
            changed = True

        return type(past_kv)(out) if isinstance(past_kv, tuple) else out

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get current KV cache."""
        return self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len]

    def get_past_kv(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.k_cache is None or self.seq_len == 0:
            return None
        return (self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len])

    def clear(self):
        self.k_cache = None
        self.v_cache = None
        self.attention_scores = None
        self.seq_len = 0
        self.evictions = 0
        self.stage2_compactions = 0
        self.last_keep_positions = None
        self._prefill_importance = None
        self.pointer_prefetches = 0
        self.last_pointer = None
        self._cold_store = None
        self.recall_events = 0
        self.recalled_tokens = 0
        self.clear_activation_replays()

    def info(self) -> dict:
        from forge.engine.kv.kv2_kv import kv_cold_enabled

        current_size = self.seq_len
        return {
            "type": "snapkv",
            "observation_window": self.obs_window,
            "budget": self.budget,
            "max_capacity": self.max_capacity,
            "compact_over": self.compact_over,
            "current_size": current_size,
            "seq_len": self.seq_len,
            "compression": max(1.0, self.seq_len / max(1, current_size)),
            "evictions": self.evictions,
            "stage2_compactions": self.stage2_compactions,
            "activation_replay_pending": bool(self._activation_replays),
            "activation_replay_layers": sorted(self._activation_replays),
            "pointer_run": self.pointer_run,
            "pointer_prefetches": self.pointer_prefetches,
            "cold_positions": (int(self._cold_store.positions.numel())
                               if self._cold_store is not None
                               and kv_cold_enabled() else 0),
            "cold_bytes": (int(self._cold_store.nbytes)
                           if self._cold_store is not None
                           and kv_cold_enabled() else 0),
            "recall_events": self.recall_events,
            "recalled_tokens": self.recalled_tokens,
        }

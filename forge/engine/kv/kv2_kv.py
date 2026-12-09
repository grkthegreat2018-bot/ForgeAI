"""KV² (KVSquared): selective-reconstruction KV cache compression.

Port of KV² (Wesch et al., arXiv:2610.03198, EACL 2027 findings):
query-agnostic compression in two stages — a cheap proxy scorer finds
informative in-context tokens, then ONLY that subset is reprocessed to
compute final eviction scores. +40pp over the next-best baseline at a
2% KV budget on RULER-16K (Qwen3-8B); best LongBench average at 2–10%
budgets; lower compression-stage runtime AND peak memory than
full-context reconstruction.

Paper pipeline (reusable-cache setting: compress once after prefill,
then serve many queries):

1. Stage 1 (proxy): KeyDiff scoring — tokens whose keys are DISTINCTIVE
   (low cosine similarity to the mean key) are informative;
   average-key-like tokens are redundant. Cheap: no attention compute.
2. Selection: per chunk (default 4096 tokens), the top `top_ratio`
   positions by proxy score become "reconstruction queries"
   (default top_ratio = 1 - compression_ratio).
3. Stage 2 (reconstruction): only the selected positions are replayed
   through the model; the attention they pay to every cache position is
   aggregated into final importance scores (KVzip-style reconstruction
   scoring, but on a fraction of the context).
4. Eviction: lowest-scoring positions are dropped to `compression_ratio`.

Deviations from the paper, documented honestly:
- Eviction positions are SHARED across layers and heads (scores are
  averaged over both) because ForgeKV cache layouts are dense shared
  tensors — the paper's per-layer indices would require per-layer
  gather/scatter on every decode step. SnapKVCache here makes the same
  trade.
- The model replay (stage 2) is injected as a callback. Without one,
  the cache degrades to stage-1 KeyDiff eviction — which is exactly the
  paper's own ablation baseline, not a silent no-op.

Novel variation (directive C): `adaptive=True` reallocates the
reconstruction-query budget across chunks by proxy-score entropy.
A chunk whose KeyDiff distribution is flat gives the proxy no
information about which tokens matter, so reconstruction there is
worth more; a peaked distribution means the proxy is already confident,
so fewer queries suffice. Total query count is conserved — this is a
reallocation, not a spend increase.

Usage:
    from forge.engine.kv.kv2_kv import KVSquaredKVCache
    cache = KVSquaredKVCache(budget=512, compression_ratio=0.5)
    # optional, enables stage 2:
    cache.replay_fn = my_engine_replay  # positions -> list of [B,H,S,L] attns
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def keydiff_scores(keys: torch.Tensor) -> torch.Tensor:
    """KeyDiff proxy importance: distinctiveness of each key vs the mean key.

    keys: [B, H, L, D] -> scores [B, H, L], higher = more informative.
    Paper-exact: anchor = normalize(mean keys over L), score = -cosine(k, anchor).
    """
    anchor = F.normalize(keys, p=2, dim=-1).mean(dim=2, keepdim=True)
    return -F.cosine_similarity(keys, anchor, dim=-1)


def select_positions(scores: torch.Tensor, chunk_size: int,
                     ratios: torch.Tensor | float) -> torch.Tensor:
    """Chunked top-ratio selection. scores: [L] (1-D, already averaged).

    ratios: scalar or per-chunk tensor of fractions in (0, 1].
    Returns sorted unique positions (LongTensor on scores' device).
    """
    L = scores.shape[-1]
    if L == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    chunks = list(torch.arange(L, device=scores.device).split(chunk_size))
    if not torch.is_tensor(ratios):
        ratios = torch.full((len(chunks),), float(ratios), device=scores.device)
    keep = []
    for c, idx in enumerate(chunks):
        r = float(ratios[min(c, ratios.shape[0] - 1)].item())
        n_sel = max(int(round(idx.numel() * r)), 1)
        n_sel = min(n_sel, idx.numel())
        top = scores[idx].topk(n_sel).indices
        keep.append(idx[top])
    return torch.cat(keep).sort().values


def entropy_adaptive_ratios(scores: torch.Tensor, chunk_size: int,
                            budget_ratio: float) -> torch.Tensor:
    """Novel: redistribute the reconstruction-query budget across chunks.

    Flat proxy distributions (high normalized entropy => the proxy cannot
    tell tokens apart) receive more reconstruction queries; peaked chunks
    fewer. Conserves the total query count implied by `budget_ratio`.
    """
    L = scores.shape[-1]
    chunks = list(torch.arange(L, device=scores.device).split(chunk_size))
    if not chunks:
        return torch.empty(0)
    n = len(chunks)
    total = sum(max(int(round(c.numel() * budget_ratio)), 1) for c in chunks)

    ents = []
    for c in chunks:
        s = scores[c]
        p = (s - s.min()).clamp_min(0) + 1e-8
        p = p / p.sum()
        h = -(p * p.log()).sum() / torch.log(torch.tensor(float(c.numel())))
        ents.append(h)
    w = torch.stack(ents).clamp_min(1e-6)
    alloc = (total * w / w.sum()).round().long()
    alloc = torch.clamp(alloc, min=1)
    alloc = torch.minimum(alloc, torch.tensor([c.numel() for c in chunks]))

    # Fix up to conserve the budget exactly (largest-deficit-first).
    for _ in range(4 * n):
        diff = int(total - alloc.sum().item())
        if diff == 0:
            break
        caps = torch.tensor([c.numel() for c in chunks]) - alloc
        if diff > 0:
            order = (caps * w).argsort(descending=True)
            step = 1
        else:
            order = (alloc - 1).argsort(descending=True)
            step = -1
        moved = False
        for i in order.tolist():
            if diff == 0:
                break
            if step > 0 and caps[i] > 0:
                alloc[i] += 1
                diff -= 1
                moved = True
            elif step < 0 and alloc[i] > 1:
                alloc[i] -= 1
                diff += 1
                moved = True
        if not moved:
            break
    return alloc / torch.tensor([c.numel() for c in chunks], dtype=torch.float32)


def head_aggregate(attn: torch.Tensor) -> torch.Tensor:
    """Per-key importance [L] from one layer's replay attention [B, H, S, L]:
    sum over queries, then reduce heads, then mean over batch.

    ``FORGE_KV_HEAD_AGG=max`` (default) keeps each key's strongest head -
    retrieval heads concentrate on a few distant tokens and are diluted by
    local heads under ``mean`` (a shared-survivor analogue of HeadKV /
    Ada-KV head-level budgets). LFM3 needle 29/25 vs 28/23 (snapkv/kv2),
    teacher-forced KL lower at 5% and 10% budgets."""
    per_head = attn.float().sum(dim=2)                      # [B, H, L]
    mode = os.environ.get("FORGE_KV_HEAD_AGG", "max").lower()
    if mode == "mean":
        return per_head.mean(dim=1).mean(dim=0)
    if mode == "hnorm":
        # Each head's strongest key scores 1: a retrieval head spreading
        # mass over a multi-token entity competes with local heads that
        # concentrate on one recent token.
        per_head = per_head / per_head.amax(dim=-1, keepdim=True).clamp_min(1e-12)
    elif mode == "rank":
        # Reciprocal per-head rank (Ada-KV-style union of head top-k);
        # attention mass only breaks ties.
        order = per_head.argsort(dim=-1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device)
                       .expand_as(order).contiguous())
        per_head = 1.0 / (ranks.float() + 1.0) + 1e-6 * per_head
    return per_head.amax(dim=1).mean(dim=0)


def merge_exact_scores(exact: torch.Tensor, positions: torch.Tensor,
                       proxy: torch.Tensor) -> torch.Tensor:
    """Exact prefill importance gathered by original stream position;
    slots outside the prefill (generated tokens) keep the ``proxy``.

    KeyDiff proxy values and attention mass are incommensurable units, so
    with ``FORGE_KV_PROXY_QMAP=1`` (default) each proxy-scored slot is
    mapped to the exact-score quantile of its proxy rank among the
    exact-scored slots. Raw mixing let the unit ratio, not evidence, decide
    whether generated tokens or prefill survivors were evicted first;
    quantile mapping cut teacher-forced KL by ~0.15-0.3 nats (8 docs,
    128 generated tokens, 5%/10% budgets)."""
    valid = positions < exact.numel()
    scores = proxy.clone()
    if bool(valid.any()):
        scores[valid] = exact[positions[valid]]
    inval = ~valid
    if (os.environ.get("FORGE_KV_PROXY_QMAP", "1") == "1"
            and bool(inval.any()) and int(valid.sum()) >= 2):
        ref, _ = proxy[valid].sort()
        q = (torch.searchsorted(ref, proxy[inval].contiguous()).float()
             / float(ref.numel())).clamp(0.0, 1.0)
        scores[inval] = torch.quantile(scores[valid], q)
    return scores


def aggregate_reconstruction(attns: list[torch.Tensor],
                             cache_len: int) -> torch.Tensor:
    """Final importance from replay attention: mean over layers of
    ``head_aggregate`` (sum over reconstruction queries, heads reduced).
    attns: per-layer [B, H, S, cache_len]."""
    out = torch.zeros(cache_len, dtype=torch.float32, device=attns[0].device)
    for a in attns:
        out += head_aggregate(a)
    return out / len(attns)


def eviction_keep_mask(final_scores: torch.Tensor, compression_ratio: float,
                       keep_tail: int) -> torch.Tensor:
    """Boolean keep mask: exactly ~(1-ratio) survivors, tail included.

    The tail is part of the survivor budget, not an additional unbudgeted
    allocation: scoring ``(L-tail)*(1-ratio)`` positions separately would
    overshoot the requested budget whenever the tail is protected.
    """
    L = final_scores.shape[-1]
    keep_mask = torch.zeros(L, dtype=torch.bool, device=final_scores.device)
    n_tail = min(max(int(keep_tail), 0), L)
    if n_tail:
        keep_mask[L - n_tail:] = True
    n_keep = min(L, max(int(round(L * (1 - compression_ratio))), 1))
    n_slots = max(n_keep - int(keep_mask.sum().item()), 0)
    region = final_scores[:L - n_tail] if n_tail else final_scores
    if region.numel() > 0 and n_slots > 0:
        n_slots = min(n_slots, region.numel())
        top = region.topk(n_slots).indices
        keep_mask[top] = True
    return keep_mask


def span_boost_scores(scores: torch.Tensor, radius: int = 1,
                      alpha: float = 0.35,
                      positions: torch.Tensor | None = None,
                      forward: int = 0, decay: float = 0.9,
                      sinks: int = 4) -> torch.Tensor:
    """Contiguous-span prior for copy-retrieval eviction.

    Independent top-k eviction often keeps most pieces of a multi-token
    entity while dropping one critical subtoken. A small max-pool lift lets
    a strong token rescue its immediate neighbors without permanently
    protecting a fixed prefix/suffix. ``alpha`` is additive so the original
    importance ordering still breaks ties inside the lifted span.

    ``positions`` gives each slot's original stream position. Adjacency is
    logical: after a compaction, physically adjacent survivors can be
    hundreds of tokens apart and must not lift each other.

    ``forward`` > 0 adds a causal copy-continuation lift (stream prefetch):
    an induction/retrieval head advances one token per decode step, so the
    successors of a strongly attended token are the next tokens it will
    read, while the observation window only scores the first. Successor
    ``j+k`` inherits ``decay**(k-1)`` of token ``j``'s score; the first
    ``sinks`` positions never act as sources (attention-sink mass is not
    retrieval evidence).
    """
    radius = max(int(radius), 0)
    forward = max(int(forward), 0)
    if (radius == 0 and forward == 0) or alpha == 0.0 or scores.numel() == 0:
        return scores
    if positions is None or positions.numel() != scores.numel():
        pos = torch.arange(scores.numel(), device=scores.device)
    else:
        pos = positions.to(scores.device).long()
    base = scores.float().min()
    dense = torch.full((int(pos.max()) + 1,), float("-inf"),
                       dtype=torch.float32, device=scores.device)
    dense[pos] = scores.float() - base
    lifted = dense
    if radius:
        lifted = F.max_pool1d(dense.view(1, 1, -1), kernel_size=2 * radius + 1,
                              stride=1, padding=radius).view(-1)
    if forward:
        decay = min(max(float(decay), 1e-6), 1.0)
        src = dense.clone()
        src[:max(int(sinks), 0)] = float("-inf")
        for k in range(1, min(forward, src.numel() - 1) + 1):
            shifted = torch.full_like(src, float("-inf"))
            shifted[k:] = src[:-k] * decay ** (k - 1)
            lifted = torch.maximum(lifted, shifted)
    return scores + float(alpha) * (lifted[pos] + base).to(scores.dtype)


def env_span_boost(scores: torch.Tensor,
                   positions: torch.Tensor | None = None) -> torch.Tensor:
    """Apply the span priors from environment settings at logical positions."""
    try:
        radius = int(os.environ.get("FORGE_KV_SPAN_RADIUS", "1"))
        alpha = float(os.environ.get("FORGE_KV_SPAN_ALPHA", "1.0"))
        forward = int(os.environ.get("FORGE_KV_SPAN_FORWARD", "0"))
        decay = float(os.environ.get("FORGE_KV_SPAN_DECAY", "0.9"))
        sinks = int(os.environ.get("FORGE_KV_SPAN_SINKS", "4"))
    except ValueError:
        return scores
    return span_boost_scores(scores, radius=radius, alpha=alpha,
                             positions=positions, forward=forward,
                             decay=decay, sinks=sinks)




def pointer_prefetch_scores(scores, positions, attention, *, kept, recent,
                            max_run=16, threshold=0.05, sinks=4, cap_div=3):
    """Copy-pointer prefetch: protect the unread successors of the copy source.

    Novel variation (directive C) of the KVFetch observation
    (arXiv:2610.08811): during copying, induction heads make the newest
    decode query attend to the source token to emit next, stepping forward
    one source position per generated token. Static/observation scores
    never scored the not-yet-read successors, so compaction evicted them
    mid-copy ("sequential forgetting"). KVFetch recalls evicted tokens
    from a cold tier; this is the zero-memory hot-tier variant — the
    forward run ``p..p+run-1`` of the newest query's strongest non-local
    attended position ``p`` is forced into the keep set BEFORE eviction,
    at zero memory cost.

    Measured (.devin/pointer_patch.py probe, LFM3 needle, lookahead 16):
    16-char passkey snapkv 27/36, kvsquared 25/36 -> 36/36 both; 32-char
    passkey F16 18/36 -> F32 23/36 for both strategies (F64 identical — the
    run is capped at kept//3). 8-doc teacher-forced KL at 2/5/10% budgets,
    F32 vs off: snapkv 3.61/2.35/1.60 vs 3.70/2.38/1.63, kvsquared
    3.77/2.32/1.59 vs 3.76/2.41/1.62 nats.

    ``attention`` is the [L] head/batch/layer-max attention probability of
    the newest decode query over the cache slots (None disables). Returns
    ``(scores, None)`` unchanged when there is no confident non-local peak;
    otherwise ``(boosted, p)`` with run positions scored above the current
    maximum, earlier run positions ranking highest. Offsets are LOGICAL —
    compacted caches have position gaps, and gaps are simply skipped.
    """
    if attention is None or int(max_run) <= 0:
        return scores, None
    if attention.numel() != scores.numel():
        return scores, None
    if torch.is_tensor(positions) and positions.numel() == scores.numel():
        pos = positions.to(scores.device).long()
    else:
        pos = torch.arange(scores.numel(), device=scores.device)
    newest = int(pos.max())
    ok = (pos >= int(sinks)) & (pos < newest - int(recent))
    if not bool(ok.any()):
        return scores, None
    att = attention.to(scores.device).float().masked_fill(~ok, -1.0)
    v, i = att.max(0)
    if float(v) < float(threshold):
        return scores, None
    p = int(pos[i])
    run = min(int(max_run), max(1, int(kept) // int(cap_div)))
    out = scores.clone()
    offs = pos - p
    sel = (offs >= 0) & (offs < run)
    top = float(out.max().abs()) + 1e-6
    out[sel] = top * (1 + 1e-3 * (run - offs[sel]))
    return out, p


def kv_cold_enabled() -> bool:
    """True unless FORGE_KV_COLD explicitly disables the cold KV tier."""
    return os.environ.get("FORGE_KV_COLD", "1").strip().lower() not in {
        "0", "off", "false"}


def kv_cold_cap_bytes() -> int:
    """FORGE_KV_COLD_MB as bytes (default 1024 MiB; invalid -> default)."""
    try:
        mb = float(os.environ.get("FORGE_KV_COLD_MB", "1024"))
    except ValueError:
        mb = 1024.0
    return max(0, int(mb * 1024 * 1024))


def _cold_slot_bytes(t: torch.Tensor) -> int:
    """Bytes one sequence slot of ``t`` costs in the cold store."""
    seq = max(1, int(t.shape[t.dim() - 2]))
    return int(t.numel() // seq) * int(t.element_size())


class KVColdTierStore:
    """Full-fidelity pinned-host cold tier for live KV compaction.

    This is the ForgeAI variant of KVFetch's temporal recall channel
    (arXiv:2610.08811): instead of KVFetch's filtered low-bit tier, evicted
    K/V rows keep exact full-fidelity tensors on pinned host memory. Storage
    is per ``(layer, logical stream position)`` pair, not per global position:
    full-attention and trailing-window/SWA length groups may evict different
    spans, and a position can be cold for one layer set while still hot in
    another. ``positions`` remains the union view for introspection; byte
    accounting is always the sum of resident per-layer rows.

    Memory math: LFM3 attention KV is about 22.5 KB/token across its 11
    attention layers in bf16 when every layer has that position cold, so the
    default 1024 MB cap is approximately 46K logical tokens. Partial coverage
    (for example a position cold only in the full-attention group) costs only
    the rows actually resident. A repeated admission of an already-cold
    ``(layer, position)`` pair is a no-op and cannot double-count cap bytes.
    """

    def __init__(self):
        # Union of logical positions cold in at least one layer. Kept as a
        # tensor for the original public introspection contract (info() and
        # tests); authoritative membership lives in _layer_positions.
        self.positions = torch.empty(0, dtype=torch.long)
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._layer_positions: dict[int, torch.Tensor] = {}
        self._position_refs: dict[int, int] = {}
        self.nbytes = 0
        self._pending_devices = set()

    @staticmethod
    def _alloc_cpu(shape, dtype):
        try:
            return torch.empty(tuple(shape), dtype=dtype, device="cpu",
                               pin_memory=True)
        except (RuntimeError, TypeError):
            return torch.empty(tuple(shape), dtype=dtype, device="cpu")

    def _sync_pending(self):
        devices = list(self._pending_devices)
        self._pending_devices.clear()
        if not devices or not torch.cuda.is_available():
            return
        for dev in devices:
            torch.cuda.synchronize(dev)

    def _refresh_positions(self):
        if self._position_refs:
            self.positions = torch.tensor(sorted(self._position_refs),
                                          dtype=torch.long)
        else:
            self.positions = torch.empty(0, dtype=torch.long)

    def _recompute_bytes(self):
        total = 0
        empty = torch.empty(0, dtype=torch.long)
        for idx, (k, v) in self.kv.items():
            n = int(self._layer_positions.get(idx, empty).numel())
            total += (_cold_slot_bytes(k) + _cold_slot_bytes(v)) * n
        self.nbytes = int(total)

    def _cat_layer(self, old, incoming):
        dim = incoming.dim() - 2
        n_new = int(incoming.shape[dim])
        if old is None:
            shape = list(incoming.shape)
            n_old = 0
        else:
            if old.dim() != incoming.dim() or old.dtype != incoming.dtype:
                raise ValueError("cold-tier layer shape/dtype changed")
            for axis in range(incoming.dim()):
                if axis != dim and old.shape[axis] != incoming.shape[axis]:
                    raise ValueError("cold-tier layer shape changed")
            shape = list(incoming.shape)
            n_old = int(old.shape[dim])
            shape[dim] = n_old + n_new
        out = self._alloc_cpu(shape, incoming.dtype)
        if n_old:
            out.narrow(dim, 0, n_old).copy_(old)
        if n_new:
            out.narrow(dim, n_old, n_new).copy_(incoming, non_blocking=True)
            if incoming.is_cuda:
                self._pending_devices.add(incoming.device)
        return out

    def admit(self, entries, positions, slot_indices, cap_bytes: int):
        """Admit evicted logical slots. Returns ``(n_admitted, capped)``.

        ``entries`` are the layers of ONE length group, so ``positions`` and
        ``slot_indices`` are shared within that group. Admission is atomic at
        logical-position granularity for the group: either every missing
        layer row needed to reconstruct that position in this group fits under
        the cap, or that position (and all later positions in the eviction
        batch) is not admitted. Rows already cold in a layer cost zero and are
        skipped independently, so a recalled-then-re-evicted position does not
        pay a second charge. The per-layer structure also lets a second length
        group admit the same logical position for ITS layers without treating
        the position metadata as a second copy.
        """
        if not entries or slot_indices is None or slot_indices.numel() == 0:
            return 0, False
        self._sync_pending()
        slot_indices = slot_indices.to(device=positions.device, dtype=torch.long)
        evict_pos = positions.index_select(0, slot_indices).detach().to(
            "cpu", copy=True).long()
        layer_ids = [int(idx) for idx, _k, _v in entries]
        entry_map = {int(idx): (k, v) for idx, k, v in entries}
        per_layer_bytes = {
            idx: _cold_slot_bytes(k) + _cold_slot_bytes(v)
            for idx, (k, v) in entry_map.items()
        }
        existing = {}
        for idx in layer_ids:
            lp = self._layer_positions.get(idx)
            existing[idx] = ({int(p) for p in lp.tolist()}
                             if lp is not None else set())

        # Deduplicate repeated logical positions inside the eviction batch,
        # preserving eviction order. Then compute exactly which layer rows
        # each position still needs; fully present positions are free no-ops.
        batch = []
        seen_batch = set()
        for row, logical in enumerate(evict_pos.tolist()):
            logical = int(logical)
            if logical in seen_batch:
                continue
            seen_batch.add(logical)
            missing = [idx for idx in layer_ids
                       if logical not in existing[idx]]
            if not missing:
                continue
            cost = sum(per_layer_bytes[idx] for idx in missing)
            batch.append((row, logical, missing, int(cost)))
        if not batch:
            return 0, False

        cap_bytes = max(0, int(cap_bytes))
        remaining = max(0, cap_bytes - int(self.nbytes))
        chosen = []
        for item in batch:
            _row, _logical, _missing, cost = item
            if cost > remaining:
                break
            chosen.append(item)
            remaining -= cost
        capped = len(chosen) < len(batch)
        if not chosen:
            return 0, True

        by_layer = {idx: [] for idx in layer_ids}
        for row, logical, missing, _cost in chosen:
            for idx in missing:
                by_layer[idx].append((row, logical))

        # Build every updated layer before mutating the store. A shape error
        # therefore leaves the previous cold tier intact.
        updates = {}
        for idx, rows_logical in by_layer.items():
            if not rows_logical:
                continue
            k, v = entry_map[idx]
            rows_cpu = torch.tensor([r for r, _p in rows_logical],
                                    dtype=torch.long)
            sel = slot_indices.index_select(0, rows_cpu.to(slot_indices.device))
            sel = sel.to(k.device)
            kin = k.index_select(k.dim() - 2, sel)
            vin = v.index_select(v.dim() - 2, sel.to(v.device))
            old = self.kv.get(idx)
            oldk, oldv = old if old is not None else (None, None)
            newk = self._cat_layer(oldk, kin)
            newv = self._cat_layer(oldv, vin)
            oldpos = self._layer_positions.get(
                idx, torch.empty(0, dtype=torch.long))
            addpos = torch.tensor([p for _r, p in rows_logical],
                                  dtype=torch.long)
            newpos = torch.cat([oldpos, addpos])
            updates[idx] = (newk, newv, newpos,
                            [int(p) for _r, p in rows_logical])

        for idx, (newk, newv, newpos, added) in updates.items():
            self.kv[idx] = (newk, newv)
            self._layer_positions[idx] = newpos
            for logical in added:
                self._position_refs[logical] = (
                    self._position_refs.get(logical, 0) + 1)
        self._refresh_positions()
        self._recompute_bytes()
        return len(chosen), capped

    def gather(self, want_positions, layer_ids):
        """Copy cold K/V slices for logical ``want_positions`` (no removal).

        A position is recallable for a length group only when EVERY layer in
        that group has a row for it. The returned per-layer slices are aligned
        to the same ascending logical-position vector. Positions still hot in
        the caller's group must be filtered out before calling this; gather
        itself is layer-local and therefore never fabricates rows for a group
        whose layers never evicted that position.
        """
        self._sync_pending()
        want = torch.as_tensor(want_positions).detach().to("cpu").long()
        if want.numel() == 0:
            return None
        want = torch.unique(want)
        layer_ids = [int(i) for i in layer_ids]
        if not layer_ids:
            return None

        common = None
        for idx in layer_ids:
            lp = self._layer_positions.get(idx)
            if lp is None or idx not in self.kv:
                return None
            hit = lp[torch.isin(lp, want)]
            if common is None:
                common = hit
            else:
                common = common[torch.isin(common, hit)]
            if common.numel() == 0:
                return None
        common = common.sort().values

        out = {}
        for idx in layer_ids:
            lp = self._layer_positions[idx]
            ck, cv = self.kv[idx]
            if (ck.shape[ck.dim() - 2] != lp.numel()
                    or cv.shape[cv.dim() - 2] != lp.numel()):
                return None
            row_of = {int(p): row for row, p in enumerate(lp.tolist())}
            sel = torch.tensor([row_of[int(p)] for p in common],
                               dtype=torch.long)
            out[idx] = (ck.index_select(ck.dim() - 2, sel),
                        cv.index_select(cv.dim() - 2, sel))
        return common.clone(), out

    def _reindex_layer(self, tensor, keep_idx):
        dim = tensor.dim() - 2
        shape = list(tensor.shape)
        shape[dim] = int(keep_idx.numel())
        if keep_idx.numel() == 0:
            return torch.empty(tuple(shape), dtype=tensor.dtype, device="cpu")
        out = self._alloc_cpu(shape, tensor.dtype)
        out.copy_(tensor.index_select(dim, keep_idx))
        return out

    def remove(self, positions, layer_ids=None):
        """Remove logical positions known to be hot again.

        ``layer_ids`` scopes removal to the length group that actually made
        the positions hot. This is essential when two groups recall the same
        logical position in one compaction: each call removes only its own
        layers' rows, so disjoint layer sets cannot double-free or prematurely
        erase the other group's cold copy. Omitting ``layer_ids`` retains the
        original remove-from-all-layers behavior for direct store users.
        """
        self._sync_pending()
        if positions is None:
            return
        pos = torch.as_tensor(positions).detach().to("cpu").long()
        if pos.numel() == 0:
            return
        if layer_ids is None:
            ids = sorted(self.kv)
        else:
            ids = list(dict.fromkeys(int(i) for i in layer_ids))
        changed = False
        for idx in ids:
            lp = self._layer_positions.get(idx)
            if lp is None or idx not in self.kv or lp.numel() == 0:
                continue
            gone = torch.isin(lp, pos)
            if not bool(gone.any()):
                continue
            gone_idx = gone.nonzero(as_tuple=True)[0]
            keep_idx = (~gone).nonzero(as_tuple=True)[0]
            removed = lp.index_select(0, gone_idx)
            ck, cv = self.kv[idx]
            newk = self._reindex_layer(ck, keep_idx)
            newv = self._reindex_layer(cv, keep_idx)
            newlp = lp.index_select(0, keep_idx).clone()
            if newlp.numel():
                self.kv[idx] = (newk, newv)
                self._layer_positions[idx] = newlp
            else:
                del self.kv[idx]
                del self._layer_positions[idx]
            for logical in removed.tolist():
                logical = int(logical)
                refs = self._position_refs.get(logical, 0) - 1
                if refs > 0:
                    self._position_refs[logical] = refs
                else:
                    self._position_refs.pop(logical, None)
            changed = True
        if changed:
            self._refresh_positions()
            self._recompute_bytes()


def cold_logical_positions(entries, positions=None):
    """Logical positions for a uniform KV entry group (arange fallback)."""
    first = entries[0][1]
    seq_len = int(first.shape[-2])
    if torch.is_tensor(positions) and positions.numel() == seq_len:
        return positions.to(device=first.device).long().view(-1)
    return torch.arange(seq_len, device=first.device)


def _valid_entry_positions(k: torch.Tensor, seq_len: int):
    pos = getattr(k, "_forge_positions", None)
    if torch.is_tensor(pos) and pos.numel() == int(seq_len):
        return pos.detach().view(-1)
    return None


def _positions_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    try:
        if a.device == b.device:
            return bool(torch.equal(a.long(), b.long()))
        return bool(torch.equal(a.detach().cpu().long(),
                                b.detach().cpu().long()))
    except Exception:
        return False


def estimate_logical_stream_len(groups) -> int:
    """Best upper bound for logical stream time across length groups.

    Explicit survivor positions and `_forge_logical_len` are authoritative.
    Physical lengths are only lower-bound candidates; they cover the initial
    prefill case where no tensor has metadata yet. The maximum is the shared
    stream clock: a trailing SWA/ring group is physically shorter but still
    ends at the same logical time as the full-attention group.
    """
    upper = 0
    iterable = groups.items() if hasattr(groups, "items") else groups
    for seq_len, entries in iterable:
        upper = max(upper, int(seq_len))
        for _idx, k, _v in entries:
            pos = _valid_entry_positions(k, int(seq_len))
            if pos is not None and pos.numel():
                try:
                    upper = max(upper, int(pos.max().item()) + 1)
                except Exception:
                    pass
            try:
                logical = int(getattr(k, "_forge_logical_len", 0))
            except (TypeError, ValueError):
                logical = 0
            upper = max(upper, logical)
    return upper



def logical_stream_clock_consistent(groups) -> bool:
    """True when explicit logical-time metadata agrees across groups.

    Missing metadata is not evidence either way (initial prefill tensors have
    none), but two different `_forge_logical_len` values mean the length
    groups do not provably share one logical stream clock. Cross-group recall
    is then honestly disabled rather than mixing incompatible position spaces.
    Conv/SSM passthrough entries never reach this function and cannot block it.
    """
    seen = set()
    iterable = groups.items() if hasattr(groups, "items") else groups
    for _seq_len, entries in iterable:
        for _idx, k, _v in entries:
            try:
                logical = getattr(k, "_forge_logical_len", None)
                if logical is not None:
                    seen.add(int(logical))
            except (TypeError, ValueError):
                return False
    return len(seen) <= 1


def split_logical_position_groups(length_groups):
    """Split physical length groups by exact survivor-position signature.

    Physical length alone is not a safe grouping key after asymmetric recall:
    a full-attention group and a trailing-window group can both have exactly
    the hot budget length while covering different logical positions. When
    every entry carries positions, exact signatures split those incompatible
    survivor maps; missing/partial metadata keeps the legacy physical group
    together and is handled as an honest no-cold fallback below.
    """
    out = []
    for seq_len, entries in length_groups.items():
        if len(entries) < 2:
            out.append((int(seq_len), entries))
            continue
        positions = [_valid_entry_positions(k, int(seq_len))
                     for _idx, k, _v in entries]
        if not all(pos is not None for pos in positions):
            out.append((int(seq_len), entries))
            continue
        first = positions[0]
        if all(_positions_equal(first, pos) for pos in positions[1:]):
            out.append((int(seq_len), entries))
            continue
        subgroups = {}
        for entry, pos in zip(entries, positions):
            key = tuple(int(p) for p in pos.detach().cpu().long().tolist())
            subgroups.setdefault(key, []).append(entry)
        if len(subgroups) == 1:
            out.append((int(seq_len), entries))
        else:
            for subgroup in subgroups.values():
                out.append((int(seq_len), subgroup))
    return out


def resolve_logical_positions(entries, *, multi_group: bool,
                              stream_len: int | None):
    """Resolve one length group's logical positions for cold-tier use.

    Returns ``(positions, trusted, reason)``. Explicit `_forge_positions`
    must be present and identical on every layer in the shared-survivor
    group; partial or contradictory metadata is incompatible with recall.

    Unpositioned mixed-length entries use trailing-window semantics: the
    group is interpreted as the last ``L`` positions of the shared stream.
    That is the only mixed-length attention family produced by the in-tree
    SWA/ring-cache design. Sparse compacted caches made by this codebase
    always carry explicit positions, so a foreign cache that instead holds a
    prefix or an arbitrary subset MUST stamp `_forge_positions`; otherwise it
    is indistinguishable from a trailing window and is outside the recall
    contract. Single-group dense caches keep the legacy arange fallback.
    The functional seam is also single-stream: `_forge_positions` is 1-D, so
    independent per-row positions in continuous batching cannot represent one
    shared clock and remain outside the recall contract.
    """
    first = entries[0][1]
    seq_len = int(first.shape[-2])
    found = []
    for _idx, k, _v in entries:
        pos = _valid_entry_positions(k, seq_len)
        if pos is not None:
            found.append(pos)
    if len(found) == len(entries) and found:
        first_pos = found[0].to(device=first.device).long()
        if all(_positions_equal(first_pos, pos) for pos in found[1:]):
            return first_pos, True, "explicit"
        return first_pos, False, "mismatched _forge_positions"
    if found:
        return found[0].to(device=first.device).long(), False, \
            "partial _forge_positions"

    if multi_group:
        if stream_len is not None and int(stream_len) >= seq_len:
            start = int(stream_len) - seq_len
            return torch.arange(start, start + seq_len,
                                device=first.device), True, "suffix-inferred"
        return torch.arange(seq_len, device=first.device), False, \
            "unknown shared stream time"

    try:
        logical_len = int(getattr(first, "_forge_logical_len", seq_len))
    except (TypeError, ValueError):
        logical_len = seq_len
    if logical_len == seq_len:
        return torch.arange(seq_len, device=first.device), True, "dense"
    return torch.arange(seq_len, device=first.device), False, \
        "compacted positions missing"


def cold_copy_pointer(entries, positions, query_tap, *, kept, recent,
                      max_run, threshold):
    """Resolve the copy pointer for one trusted logical-position group."""
    if not entries or query_tap is None or int(max_run) <= 0:
        return None
    pos = cold_logical_positions(entries, positions)
    attention = query_tap.newest_attention(entries, pos)
    probe = torch.zeros(pos.numel(), device=pos.device)
    _boosted, pointer = pointer_prefetch_scores(
        probe, pos, attention, kept=kept, recent=recent,
        max_run=max_run, threshold=threshold)
    return pointer


_COLD_POINTER_AUTO = object()


def build_cold_recall_augmentation(entries, positions, store, query_tap, *,
                                   kept, recent, max_run, threshold, tail,
                                   pointer=_COLD_POINTER_AUTO):
    """Build the cold-recalled candidate-region augmentation, or None.

    The pointer calculation deliberately goes through
    ``pointer_prefetch_scores`` on a zero score vector so sinks, recency,
    threshold, and the ``kept // 3`` run cap remain exactly the production
    prefetch rules. Multi-group compactions pass one shared logical ``pointer``
    resolved from a full-attention group; the legacy single-group path leaves
    the default auto probe. Only positions missing from THIS group's hot cache
    are gathered, so a position still hot in another length group is a strict
    no-op there. The store is not mutated here, so a failed compaction cannot
    lose data.
    """
    if store is None or query_tap is None or int(max_run) <= 0 or not entries:
        return None
    pos = cold_logical_positions(entries, positions)
    if pointer is _COLD_POINTER_AUTO:
        pointer = cold_copy_pointer(
            entries, pos, query_tap, kept=kept, recent=recent,
            max_run=max_run, threshold=threshold)
    if pointer is None:
        return None
    run = min(int(max_run), max(1, int(kept) // 3))
    want = torch.arange(pointer, pointer + run, device=pos.device)
    missing = want[~torch.isin(want, pos)]
    if missing.numel() == 0:
        return None
    got = store.gather(missing, [idx for idx, _k, _v in entries])
    if got is None:
        return None
    recalled_cpu, recalled_kv = got
    order = recalled_cpu.argsort()
    recalled_cpu = recalled_cpu.index_select(0, order)
    recalled_pos = recalled_cpu.to(pos.device)

    tail_n = min(max(int(tail), 0), int(pos.numel()))
    cut = int(pos.numel()) - tail_n
    aug_pos = torch.cat([pos[:cut], recalled_pos, pos[cut:]])
    aug_entries = []
    for idx, k, v in entries:
        dim = k.dim() - 2
        rk, rv = recalled_kv[int(idx)]
        if rk.dim() != k.dim() or rv.dim() != v.dim():
            raise ValueError("cold-tier rank mismatch")
        rk = rk.index_select(dim, order).to(k.device)
        rv = rv.index_select(dim, order).to(v.device)
        k2 = torch.cat([k.narrow(dim, 0, cut), rk,
                        k.narrow(dim, cut, pos.numel() - cut)], dim=dim)
        v2 = torch.cat([v.narrow(dim, 0, cut), rv,
                        v.narrow(dim, cut, pos.numel() - cut)], dim=dim)
        aug_entries.append((idx, k2, v2))
    aug_entries[0][1]._forge_positions = aug_pos
    return {
        "entries": aug_entries,
        "positions": aug_pos,
        "recalled_positions": recalled_pos,
        "count": int(recalled_pos.numel()),
    }


def update_cold_after_compaction(store, entries, positions, keep,
                                 recalled_positions, cap_bytes: int):
    """Post-compaction cold-tier transaction.

    Recalled positions that survived the iso-budget keep set are now hot in
    THIS group's layers and are removed only from those layers. Everything
    the keep set did not select is offered for admission; positions already
    cold in a layer (recalled but immediately evicted again, or overlapping
    another group's recall) dedupe naturally and do not consume new cap bytes.
    """
    if store is None or not entries or positions is None:
        return 0, False
    keep = keep.to(device=positions.device, dtype=torch.long)
    layer_ids = [int(idx) for idx, _k, _v in entries]
    if torch.is_tensor(recalled_positions) and recalled_positions.numel():
        recalled = recalled_positions.to(device=positions.device).long()
        kept_logical = positions.index_select(0, keep)
        drop = recalled[torch.isin(recalled, kept_logical)]
        if drop.numel():
            store.remove(drop, layer_ids=layer_ids)
    evict_mask = torch.ones(positions.numel(), dtype=torch.bool,
                            device=positions.device)
    if keep.numel():
        evict_mask[keep] = False
    evict_idx = evict_mask.nonzero(as_tuple=True)[0]
    return store.admit(entries, positions, evict_idx, cap_bytes)


class DecodeQueryTap:
    """Live copy-pointer source: newest decode-query input per layer.

    One forward hook per full-attention layer (SWA layers cannot read
    distant survivors under the logical decode mask, so they are not copy
    evidence). Only single-token decode inputs are kept; prefill/chunked/
    verify forwards invalidate the entry, CUDA-graph capture is never
    referenced (graph-pool memory must not be held), and ``step_boundary``
    drops entries a hook-less (graph-replayed) forward left stale.
    """

    def __init__(self, model):
        self.model = model
        self._modules = {i: a for i, a in iter_kv2_attention_modules(model)
                         if not getattr(a, "sliding_window", None)}
        self._last: dict[int, torch.Tensor] = {}
        self._fresh: set[int] = set()
        self._handles = []
        for layer_idx, attn in self._modules.items():
            self._handles.append(
                attn.register_forward_hook(self._make_hook(layer_idx)))

    def _make_hook(self, layer_idx: int):
        def hook(_module, inputs, _output):
            x = inputs[0] if inputs else None
            if not torch.is_tensor(x) or x.dim() != 3:
                return
            if x.shape[1] != 1:
                # prefill / chunked prefill / verify: not a decode query
                self._last.pop(layer_idx, None)
                self._fresh.discard(layer_idx)
                return
            if x.is_cuda and torch.cuda.is_current_stream_capturing():
                return
            self._last[layer_idx] = x.detach().clone()
            self._fresh.add(layer_idx)
        return hook

    def step_boundary(self):
        """Drop queries a hook-less forward left stale; reset freshness."""
        for layer_idx in list(self._last):
            if layer_idx not in self._fresh:
                del self._last[layer_idx]
        self._fresh.clear()

    def clear(self):
        self._last.clear()
        self._fresh.clear()

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self.clear()

    @property
    def active(self) -> bool:
        return bool(self._handles)

    def newest_attention(self, entries, positions):
        """[L] max attention of the newest decode query over cache slots.

        Regenerates the query exactly (projection -> qk-norm -> RoPE ->
        attention scale) at the newest logical stream position, then reduces
        softmax probability over batch, heads and layers (elementwise max
        across full-attention layers). Returns None when no layer has a
        fresh decode query.
        """
        if not entries:
            return None
        L = entries[0][1].shape[-2]
        if torch.is_tensor(positions) and positions.numel() == L:
            newest = int(positions.max())
        else:
            newest = L - 1
        best = None
        for idx, k, _v in entries:
            if idx not in self._modules or idx not in self._last:
                continue
            attn = self._modules[idx]
            x = self._last[idx]
            q = KV2ActivationCapture._q_projection(attn, x.device, x.dtype)(x)
            q = q.view(q.shape[0], 1, attn.n_heads, attn.head_dim).transpose(1, 2)
            qpos = torch.tensor([newest], device=x.device)
            q = KV2ActivationCapture._q_transform(attn)(q, qpos)
            kk = k.float()
            if kk.shape[1] != attn.n_heads:
                kk = kk.repeat_interleave(attn.n_heads // kk.shape[1], dim=1)
            a = ((q.float() @ kk.transpose(-1, -2))
                 / attn.head_dim ** 0.5).softmax(-1)      # [B, H, 1, L]
            m = a.amax(dim=(0, 1, 2))
            best = m if best is None else torch.maximum(best, m)
        return best

def activation_replay_fn(acts: torch.Tensor, w_q: torch.Tensor | None,
                         keys: torch.Tensor, n_heads: int,
                         head_dim: int, rope_fn=None,
                         q_proj_fn=None, q_transform=None,
                         sliding_window: int | None = None):
    """Build a stage-2 replay_fn from stored layer-input activations.

    Novel composition (directive C): KV² reconstruction + CaptureKV-style
    activation caching. The paper replays selected positions through the
    model with a forward pass to regenerate their queries; when layer-input
    activations were captured during prefill, the same queries regenerate
    without paying another model forward — either exactly as
    ``q = act @ w_q.T`` or through ``q_proj_fn`` (which preserves fused-QKV,
    LoRA, and quantized-projection semantics).

    acts:  [B, L, d_model] input activations of THIS layer, captured at
           prefill (the same tensor CaptureKVCache stores).
    w_q:   query projection weight [n_heads*head_dim, d_model] (nn.Linear
           layout — applied as acts @ w_q.T). Optional when q_proj_fn is set.
    keys:  [B, H_kv, L, head_dim] cached (post-RoPE) keys for this layer.
    rope_fn(q, positions) -> q: legacy optional RoPE applier for the
           regenerated queries, positions [S].
    q_proj_fn(sel) -> projected q: optional exact projection callback for
           selected activations, sel [B, S, d_model] -> [B, S, H*hd].
    q_transform(q, positions) -> q: optional exact post-projection transform
           (qk-norm + RoPE + attention scale). Takes precedence over rope_fn.
           Without either transform scores are unrotated — an honest
           approximation, documented in the module docstring.
    sliding_window: SWA width W for sliding-attention layers (LFM3/Gemma3
           semantics: query p sees keys j with p - W < j <= p). Without it
           an SWA layer's replay spreads probability mass over keys the
           real forward never attended and mis-normalizes in-window keys.
    Returns replay_fn(positions) -> [attn] with attn [B, H, S, L],
    causal/window-masked exactly as the original forward was.
    """
    if q_proj_fn is None and w_q is None:
        raise ValueError("activation_replay_fn requires w_q or q_proj_fn")

    def replay(positions: torch.Tensor) -> list[torch.Tensor]:
        pos = positions.to(acts.device)
        sel = acts[:, pos, :]                                  # [B, S, d]
        if q_proj_fn is not None:
            q = q_proj_fn(sel)                                 # [B, S, H*hd]
        else:
            q = sel @ w_q.T.to(acts.dtype)                     # [B, S, H*hd]
        B, S, _ = q.shape
        q = q.view(B, S, n_heads, head_dim).transpose(1, 2)    # [B, H, S, hd]
        if q_transform is not None:
            q = q_transform(q, pos)
        elif rope_fn is not None:
            q = rope_fn(q, pos)
        k = keys.float()                                       # [B, H_kv, L, hd]
        if k.shape[1] != n_heads:
            k = k.repeat_interleave(n_heads // k.shape[1], dim=1)
        attn = (q.float() @ k.transpose(-1, -2).float()) / (head_dim ** 0.5)
        # causal mask: query at pos p attends only to cache positions <= p
        L = k.shape[2]
        kpos = torch.arange(L, device=attn.device)[None, :]
        qpos = pos[:, None].to(attn.device)
        causal = kpos <= qpos
        if sliding_window is not None and int(sliding_window) > 0:
            causal = causal & ((qpos - kpos) < int(sliding_window))
        attn = attn.masked_fill(~causal[None, None], float("-inf"))
        return [attn.softmax(dim=-1)]

    return replay


def iter_kv2_attention_modules(model):
    """Yield ``(block_index, attention_module)`` pairs KV² can replay.

    The duck-type contract is deliberately narrow: a q projection (plain or
    fused-QKV) plus n_heads/head_dim metadata. Conv/Mamba/GDN side-path
    modules fail the check and are ignored, exactly as their non-KV entries
    are ignored by ``compact_past_kv``.
    """
    for idx, block in enumerate(getattr(model, "blocks", []) or []):
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        if not all(hasattr(attn, a) for a in ("n_heads", "head_dim")):
            continue
        has_plain_q = hasattr(attn, "q_proj")
        has_fused_q = (getattr(attn, "_fused_qkv", False)
                       and hasattr(attn, "qkv_proj"))
        if has_plain_q or has_fused_q:
            yield idx, attn


class KV2ActivationCapture:
    """Temporary prefill hooks capturing attention-layer input activations.

    The capture is opt-in and one-shot: the engine installs it only when a
    prompt is already long enough to require KV² eviction. ``store_device``
    is normally ``"cpu"`` (pinned-host offload, the mixed-memory default on
    the 12GB RTX 5070); ``"gpu"`` keeps references on-device for maximum
    speed at the cost of a large transient VRAM spike.

    CPU offload is asynchronous: hooks enqueue non-blocking copies into
    pinned memory and ``build_replays`` performs one end-of-prefill CUDA
    synchronize before reading them. There is no per-layer host sync in the
    prefill hot path.
    """

    def __init__(self, model, store_device: str = "cpu",
                 max_bytes: int | None = None, prompt_tokens: int = 0):
        self.model = model
        self.store_device = store_device
        self.max_bytes = max_bytes
        self.prompt_tokens = prompt_tokens
        self._modules = dict(iter_kv2_attention_modules(model))
        self._handles = []
        self._parts: dict[int, list[torch.Tensor]] = {
            i: [] for i in self._modules}
        self._input_meta: dict[int, tuple[torch.device, torch.dtype]] = {}
        self._extra_left: dict[int, int] | None = None
        self.skip_reason: str | None = None
        self.started = False

    def _estimated_bytes(self) -> int:
        if not self.prompt_tokens:
            return 0
        total = 0
        for attn in self._modules.values():
            d_model = getattr(getattr(attn, "q_proj", None), "in_features", None)
            if d_model is None:
                d_model = getattr(getattr(attn, "qkv_proj", None), "d_model", 0)
            dtype = getattr(getattr(attn, "q_proj", None), "weight", None)
            if torch.is_tensor(dtype):
                itemsize = dtype.dtype.itemsize
            else:
                w = getattr(getattr(attn, "qkv_proj", None), "weight", None)
                itemsize = w.dtype.itemsize if torch.is_tensor(w) else 2
            total += int(self.prompt_tokens) * int(d_model) * int(itemsize)
        return total

    def start(self) -> bool:
        if self.started:
            return bool(self._handles)
        self.started = True
        if not self._modules:
            self.skip_reason = "no replay-capable attention layers"
            return False
        est = self._estimated_bytes()
        if self.max_bytes is not None and est > self.max_bytes:
            self.skip_reason = (
                f"activation capture estimate {est / 1e6:.0f}MB exceeds "
                f"cap {self.max_bytes / 1e6:.0f}MB")
            return False
        for layer_idx, attn in self._modules.items():
            self._handles.append(attn.register_forward_hook(
                self._make_hook(layer_idx)))
        return True

    def extend_for_lookahead(self, steps: int) -> bool:
        """Keep the hooks for ``steps`` more single-token decode forwards.

        Returns False (caller should build replays now) when no hook is
        live. Past the budget, or for multi-token inputs, the hooks ignore
        calls, so an abandoned capture cannot grow without bound; a short
        capture then fails ``build_replays``' length check (honest
        KeyDiff fallback).
        """
        if not self._handles or int(steps) <= 0:
            return False
        self._extra_left = {i: int(steps) for i in self._modules}
        return True

    def _make_hook(self, layer_idx: int):
        def hook(_module, inputs, _output):
            if not inputs or not torch.is_tensor(inputs[0]) or inputs[0].dim() != 3:
                return
            x = inputs[0]
            if self._extra_left is not None:
                if x.shape[1] != 1 or self._extra_left.get(layer_idx, 0) <= 0:
                    return
                self._extra_left[layer_idx] -= 1
            self._input_meta.setdefault(layer_idx, (x.device, x.dtype))
            if self.store_device == "gpu":
                stored = x.detach()
            elif x.device.type == "cpu":
                stored = x.detach()
            else:
                try:
                    stored = torch.empty(tuple(x.shape), dtype=x.dtype,
                                         device="cpu", pin_memory=True)
                    stored.copy_(x, non_blocking=True)
                except RuntimeError:
                    # Pinned allocation failure must not break prefill; an
                    # ordinary blocking CPU copy is slower but correct.
                    stored = x.detach().cpu()
            self._parts[layer_idx].append(stored)
        return hook

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _synchronize_copies(self):
        devices = {dev for dev, _dt in self._input_meta.values()
                   if dev.type == "cuda"}
        for dev in devices:
            torch.cuda.synchronize(dev)

    def activations(self) -> dict[int, torch.Tensor]:
        self._synchronize_copies()
        out = {}
        for layer_idx, parts in self._parts.items():
            if not parts:
                continue
            out[layer_idx] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return out

    @staticmethod
    def _q_projection(attn, input_device: torch.device,
                      input_dtype: torch.dtype):
        def project(sel: torch.Tensor) -> torch.Tensor:
            x = sel.to(device=input_device, dtype=input_dtype)
            if getattr(attn, "_fused_qkv", False) and hasattr(attn, "qkv_proj"):
                parts = attn.qkv_proj(x)
                return parts[0] if isinstance(parts, (tuple, list)) else parts
            return attn.q_proj(x)
        return project

    @staticmethod
    def _q_transform(attn):
        def transform(q: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            if getattr(attn, "use_qk_norm", False) and not getattr(
                    attn, "_qk_norm_identity", True):
                q = attn.q_norm(q)
            if getattr(attn, "use_rope", False) and getattr(attn, "rope", None) is not None:
                pos_ids = positions.to(device=q.device, dtype=torch.long).view(1, -1)
                pos_ids = pos_ids.expand(q.shape[0], -1)
                q = attn.rope(q, position_ids=pos_ids)
            scale = getattr(attn, "_attn_scale", None)
            if scale is not None:
                q = q * (scale * attn.head_dim ** 0.5)
            return q
        return transform

    def build_replays(self, past_kv):
        """Build per-layer replay callbacks and validate length alignment.

        Returns ``(replays, meta)``. Partial/misaligned layers are reported
        in ``meta['mismatches']``; callers decide whether reconstruction is
        valid (the cache uses it only when every attention entry in the
        compacted length group has a replay).
        """
        self.close()
        acts_by_layer = self.activations()
        # How sliding-window (SWA) layers contribute to importance:
        #   exclude - (default) score only with full-attention layers; SWA
        #             layers' short-range needs are served by the protected
        #             tail, and under the logical decode mask they cannot
        #             read old survivors anyway
        #   causal  - unwindowed replay (pre-2026-12-07 behavior)
        #   window  - replay reproduces the SWA mask exactly
        # LFM3-1.7B needle (2 seeds x 2 ctx x 3 depths x 3 budgets):
        # exclude 28/36 snapkv, 23/36 kv2; causal 26/36, 20/36; window
        # 16/36, 16/36. Teacher-forced KL at 10% budget: exclude 1.64/1.70,
        # causal 1.88/1.82, window 1.61/1.75 (scripts/bench_kv_fidelity.py).
        swa_mode = os.environ.get("FORGE_KV_SWA_SCORE", "exclude").lower()
        replays = {}
        mismatches = []
        seq_len = 0
        capture_bytes = 0
        for layer_idx, acts in acts_by_layer.items():
            capture_bytes += acts.numel() * acts.element_size()
            seq_len = max(seq_len, acts.shape[1])
            entry = (past_kv[layer_idx]
                     if isinstance(past_kv, (list, tuple)) and layer_idx < len(past_kv)
                     else None)
            if not (isinstance(entry, tuple) and len(entry) == 2
                    and torch.is_tensor(entry[0])):
                mismatches.append((layer_idx, "no KV tuple"))
                continue
            keys = entry[0]
            if acts.shape[1] != keys.shape[-2]:
                mismatches.append(
                    (layer_idx, f"activation length {acts.shape[1]} != kv length {keys.shape[-2]}"))
                continue
            meta = self._input_meta.get(layer_idx)
            if meta is None:
                mismatches.append((layer_idx, "missing input device metadata"))
                continue
            attn = self._modules[layer_idx]
            input_device, input_dtype = meta
            replays[layer_idx] = activation_replay_fn(
                acts, None, keys,
                n_heads=attn.n_heads, head_dim=attn.head_dim,
                q_proj_fn=self._q_projection(attn, input_device, input_dtype),
                q_transform=self._q_transform(attn),
                sliding_window=(getattr(attn, "sliding_window", None)
                                if swa_mode == "window" else None))
        sliding = sorted(i for i in replays
                         if getattr(self._modules[i], "sliding_window", None))
        full = [i for i in replays if i not in sliding]
        meta_out = {
            "sliding_layers": sliding,
            "score_layers": (full if swa_mode == "exclude" and full else None),
            "layers": sorted(replays),
            "attention_layers": sorted(self._modules),
            "seq_len": seq_len,
            "mismatches": mismatches,
            "store_device": self.store_device,
            "capture_bytes": capture_bytes,
        }
        return replays, meta_out


def compress_kv_shared(entries: list[tuple[int, torch.Tensor, torch.Tensor]],
                       compression_ratio: float, chunk_size: int = 4096,
                       top_ratio: float | None = None, keep_tail: int = 128,
                       replay_fns: dict[int, object] | None = None,
                       adaptive: bool = False,
                       query_window: int | None = None,
                       score_layers=None,
                       cache_positions: torch.Tensor | None = None,
                       cached_scores: torch.Tensor | None = None,
                       return_scores: bool = False,
                       selection_boost=None):
    """KV² compression with one survivor set shared across attention layers.

    ``entries`` is a list of ``(layer_index, keys, values)`` whose K/V tensors
    all have the same sequence length. Returns
    ``(compressed_entries, keep_positions, used_reconstruction)``.
    Reconstruction scores are averaged over layers and heads, matching the
    dense shared-cache constraint documented at module scope. If any layer
    lacks a replay callback, reconstruction is disabled wholesale rather
    than silently mixing two scoring semantics.
    """
    if not entries:
        empty = ([], torch.empty(0, dtype=torch.long), False)
        return empty + (None,) if return_scores else empty
    first = entries[0][1]
    L = first.shape[-2]
    device = first.device
    target = max(int(round(L * (1 - compression_ratio))), 1)
    if compression_ratio <= 0.0 or L <= target:
        pos = torch.arange(L, device=device)
        out = (entries, pos, False)
        return out + (None,) if return_scores else out
    if cache_positions is None or cache_positions.numel() != L:
        cache_pos = torch.arange(L, device=device)
    else:
        cache_pos = cache_positions.to(device)

    proxies = [keydiff_scores(k).float().mean(dim=(0, 1))
               for _idx, k, _v in entries]
    proxy_shared = torch.stack(proxies).mean(dim=0)
    ratio = top_ratio if top_ratio is not None else 1 - compression_ratio
    ratios = (entropy_adaptive_ratios(proxy_shared, chunk_size, ratio)
              if adaptive else ratio)
    positions = select_positions(proxy_shared, chunk_size, ratios)
    query_tail = (os.environ.get("FORGE_KV2_QUERY_TAIL", "1") == "1"
                  and keep_tail > 0 and L > 0)

    final_scores = None
    used_replay = False
    if cached_scores is not None:
        # Exact reconstruction importance over original prefill positions is
        # static. Gather it through `_forge_positions`; positions introduced
        # after prefill (generated tokens) use the KeyDiff proxy; the
        # protected tail, not stale exact evidence, retains recent tokens.
        full = cached_scores.to(device=device, dtype=torch.float32)
        final_scores = merge_exact_scores(full, cache_pos, proxy_shared)
        used_replay = True
    else:
        complete_replay = (replay_fns is not None
                           and all(idx in replay_fns for idx, _k, _v in entries))
        if replay_fns is not None and not complete_replay:
            logger.warning("KV2 activation replay coverage is partial; using "
                           "KeyDiff-only scoring for this compaction")
        score_entries = [e for e in entries
                         if score_layers is None or e[0] in score_layers] or entries
        if complete_replay and positions.numel() > 0:
            try:
                recon_scores = []
                for idx, _k, _v in score_entries:
                    attns = replay_fns[idx](positions)
                    recon_scores.append(aggregate_reconstruction(attns, L))
                final_scores = (torch.stack(recon_scores).mean(dim=0)
                                / max(1, positions.numel()))
                if query_tail:
                    # Hybrid KV² objective: broad reconstruction importance
                    # plus the terminal observation/query window that decode
                    # actually serves. The query component is weighted rather
                    # than merely unioned into the reconstruction query set;
                    # otherwise a few question tokens are diluted among all
                    # proxy reconstruction positions.
                    qwindow = max(int(keep_tail), int(query_window or 0))
                    qtail = torch.arange(max(0, L - qwindow), L,
                                         device=device)
                    query_scores = []
                    for idx, _k, _v in score_entries:
                        attns = replay_fns[idx](qtail)
                        query_scores.append(aggregate_reconstruction(attns, L))
                    query_shared = (torch.stack(query_scores).mean(dim=0)
                                    / max(1, qtail.numel()))
                    try:
                        weight = float(os.environ.get(
                            "FORGE_KV2_QUERY_TAIL_WEIGHT", "0.65"))
                    except ValueError:
                        weight = 0.65
                    weight = min(1.0, max(0.0, weight))
                    final_scores = ((1.0 - weight) * final_scores
                                    + weight * query_shared)
                used_replay = True
            except Exception as e:  # eviction must still happen — degrade honestly
                logger.warning("KV2 activation replay failed; falling back to "
                               "KeyDiff-only scoring: %s", e)
    if final_scores is None:
        final_scores = proxy_shared
    selection_scores = env_span_boost(final_scores, cache_pos)
    if selection_boost is not None:
        try:
            selection_scores = selection_boost(selection_scores, cache_pos)
        except Exception as e:
            logger.warning("KV pointer prefetch failed; continuing without it: %s", e)

    mask = eviction_keep_mask(selection_scores, compression_ratio, keep_tail)
    keep_pos = mask.nonzero(as_tuple=True)[0]
    compressed = [(idx, k[:, :, keep_pos], v[:, :, keep_pos])
                  for idx, k, v in entries]
    out = (compressed, keep_pos, used_replay)
    return out + (final_scores,) if return_scores else out


def compress_kv(keys: torch.Tensor, values: torch.Tensor,
                compression_ratio: float, chunk_size: int = 4096,
                top_ratio: float | None = None, keep_tail: int = 128,
                replay_fn=None, adaptive: bool = False):
    """Two-stage KV² compression of one layer's cache.

    keys/values: [B, H, L, D]. Returns (k_out, v_out, keep_positions).
    compression_ratio == 0 is a bit-exact passthrough.
    replay_fn(positions: LongTensor) -> list of per-layer attn [B, H, S, L]
    enables stage 2; without it this is the paper's KeyDiff-only ablation.
    """
    B, H, L, D = keys.shape
    if compression_ratio <= 0.0 or L <= max(int(round(L * (1 - compression_ratio))), 1):
        pos = torch.arange(L, device=keys.device)
        return keys, values, pos

    proxy = keydiff_scores(keys).float().mean(dim=(0, 1))  # [L]
    ratio = top_ratio if top_ratio is not None else 1 - compression_ratio
    ratios = (entropy_adaptive_ratios(proxy, chunk_size, ratio)
              if adaptive else ratio)
    positions = select_positions(proxy, chunk_size, ratios)

    if replay_fn is not None and positions.numel() > 0:
        attns = replay_fn(positions)
        final = aggregate_reconstruction(attns, L)
    else:
        final = proxy

    mask = eviction_keep_mask(final, compression_ratio, keep_tail)
    keep_pos = mask.nonzero(as_tuple=True)[0]
    return (keys[:, :, keep_pos], values[:, :, keep_pos], keep_pos)


def _is_kv_entry(entry) -> bool:
    """True for attention-layer ``(k, v)`` tensor tuples."""
    return (isinstance(entry, tuple) and len(entry) == 2
            and torch.is_tensor(entry[0]) and torch.is_tensor(entry[1])
            and entry[0].dim() >= 3 and entry[0].shape == entry[1].shape)


class KVSquaredKVCache:
    """Online-cache wrapper plus live decode bridge for KV² eviction.

    Same lifecycle as SnapKVCache on the classic append/get path. When the
    cache exceeds budget + obs_window, the two-stage compressor chooses
    survivors. ``replay_fn`` (positions -> per-layer attn list) is optional
    for that single-layer path; the live ``compact_past_kv`` path instead
    accepts per-layer activation replay callbacks through
    ``set_activation_replays`` and compresses all attention layers with one
    shared survivor set.
    """

    def __init__(self, budget: int = 512, compression_ratio: float = 0.5,
                 obs_window: int = 128, chunk_size: int = 4096,
                 top_ratio: float | None = None, adaptive: bool = False,
                 query_window: int | None = None,
                 n_kv_heads: int = 2, head_dim: int = 128,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.budget = budget
        self.compression_ratio = compression_ratio
        self.obs_window = obs_window
        self.chunk_size = chunk_size
        self.top_ratio = top_ratio
        self.adaptive = adaptive
        self.query_window = query_window
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.replay_fn = None
        self.max_capacity = budget + obs_window
        self.compact_over = self.max_capacity
        self.activation_capture_threshold = budget
        self.max_seq_len = 0

        self.k_cache = None
        self.v_cache = None
        self.seq_len = 0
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
        """KVCacheStrategy geometry hook used by ``build_kv_cache`` users."""
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.budget = max(1, min(self.budget, max_seq_len))
        self.obs_window = max(0, min(self.obs_window, max_seq_len))
        self.max_capacity = self.budget + self.obs_window
        self.compact_over = self.max_capacity
        self.activation_capture_threshold = self.budget
        self.clear()

    def set_activation_replays(self, replays: dict[int, object], seq_len: int,
                               meta: dict | None = None):
        """Install one-shot prefill reconstruction callbacks.

        The callbacks are valid only while the live cache still has the
        uncompacted prefill length ``seq_len``. They are consumed and freed
        on the first compaction so generated tokens never use stale position
        semantics; later compactions use the KeyDiff proxy.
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
        if not kv_cold_enabled():
            self._cold_store = None
            return None
        if self._cold_store is None and create:
            self._cold_store = KVColdTierStore()
        return self._cold_store

    @property
    def activation_replay_pending(self) -> bool:
        return bool(self._activation_replays)

    def _ensure_buffer(self, B: int, T: int, dtype: torch.dtype):
        needed = max(self.max_capacity + T, self.seq_len + T)
        if self.k_cache is None:
            self.k_cache = torch.zeros(B, self.n_kv, needed, self.head_dim,
                                       device=self.device, dtype=dtype)
            self.v_cache = torch.zeros_like(self.k_cache)
        elif self.k_cache.shape[2] < needed:
            new_size = max(needed, self.k_cache.shape[2] * 2)
            new_k = torch.zeros(B, self.n_kv, new_size, self.head_dim,
                                device=self.device, dtype=self.k_cache.dtype)
            new_v = torch.zeros_like(new_k)
            new_k[:, :, :self.seq_len] = self.k_cache[:, :, :self.seq_len]
            new_v[:, :, :self.seq_len] = self.v_cache[:, :, :self.seq_len]
            self.k_cache = new_k
            self.v_cache = new_v

    def append(self, k: torch.Tensor, v: torch.Tensor, position: int,
               attention_weights: torch.Tensor | None = None):
        B, _, T, _ = k.shape
        self._ensure_buffer(B, T, k.dtype)
        end = self.seq_len + T
        self.k_cache[:, :, self.seq_len:end].copy_(k)
        self.v_cache[:, :, self.seq_len:end].copy_(v)
        self.seq_len = end
        if self.seq_len > self.max_capacity:
            self._evict()

    def _evict(self):
        over = self.seq_len - self.budget
        ratio = over / self.seq_len
        k, v, keep = compress_kv(
            self.k_cache[:, :, :self.seq_len],
            self.v_cache[:, :, :self.seq_len],
            compression_ratio=ratio,
            chunk_size=self.chunk_size,
            top_ratio=self.top_ratio,
            keep_tail=self.obs_window,
            replay_fn=self.replay_fn,
            adaptive=self.adaptive,
        )
        n = keep.numel()
        self.k_cache[:, :, :n] = k
        self.v_cache[:, :, :n] = v
        self.seq_len = n
        self.evictions += 1
        self.last_keep_positions = keep

    def compact_past_kv(self, past_kv, **kw):
        """Compact live per-layer ``presents`` with shared KV² survivors.

        Only attention-layer ``(k, v)`` tuples are touched; hybrid conv/SSM
        state entries pass through by identity. Entries are grouped by
        sequence length, then split further by exact survivor-position
        signature (SWA/ring layers may trail full-attention layers even at
        the same physical length). Within each group one shared keep set
        slices every layer. Cold-tier
        recall is independent per length group but uses one logical copy
        pointer: the first confident full-attention group resolves ``p``, and
        every positionally trustworthy group splices exactly its own missing
        cold rows from the same forward run before iso-budget eviction.

        Cross-group correctness depends on a shared logical stream clock.
        Explicit `_forge_positions` are the authoritative representation;
        unpositioned mixed-length groups are interpreted as trailing windows
        (the in-tree SWA/ring semantics). Groups with partial or contradictory
        position metadata, or with conflicting logical stream clocks, remain an
        honest fallback: they compact, but they neither recall nor admit cold rows. Conv/SSM/non-KV entries never
        participate and never block attention-entry recall.

        This is the ForgeAI variant of KVFetch's temporal channel
        (arXiv:2610.08811), replacing the filtered low-bit tier with exact
        pinned-host K/V. Probe evidence (32-char passkey needle, lookahead
        16, LFM3): hot-only pointer F32 23/36 exact hits, with recall 34/36;
        the capacity floor broke (1024/2% 0/6 -> 4/6, 2048/2% 0/6 -> 6/6);
        fair after-lookahead copy fraction 0.877 -> 0.977. LFM3 attention KV
        is approximately 22.5 KB/token across 11 attention layers in bf16,
        so the default 1024 MB cold cap is about 46K fully-cold logical
        tokens (partial per-layer coverage costs proportionally less).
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
        groups = split_logical_position_groups(groups)

        out = list(past_kv)
        changed = False
        multi_group = len(groups) > 1
        stream_len = estimate_logical_stream_len(groups)
        group_positions = [
            resolve_logical_positions(
                entries, multi_group=multi_group, stream_len=stream_len)
            for _group_len, entries in groups
        ]
        clock_consistent = logical_stream_clock_consistent(groups)
        cold_possible = (clock_consistent
                         and any(info[1] for info in group_positions))
        cold_store = self._get_cold_store(create=cold_possible)
        cold_enabled = cold_store is not None and cold_possible

        shared_pointer = None
        if (cold_enabled and self._query_tap is not None
                and self.pointer_run > 0):
            for group_i, (group_len, group_entries) in enumerate(groups):
                positions, trusted, _why = group_positions[group_i]
                if not trusted:
                    continue
                try:
                    shared_pointer = cold_copy_pointer(
                        group_entries, positions, self._query_tap,
                        kept=self.budget, recent=self.obs_window,
                        max_run=self.pointer_run,
                        threshold=self.pointer_threshold)
                except Exception as e:
                    logger.warning("KV2 cold pointer probe skipped one "
                                   "length group: %s", e)
                if shared_pointer is not None:
                    break

        for group_i, (group_seq_len, group_entries) in enumerate(groups):
            if group_seq_len <= self.budget:
                continue
            entries = group_entries
            positions, positions_trusted, _pos_reason = group_positions[group_i]
            seq_len = group_seq_len
            recall_info = None
            cold_active = cold_enabled and positions_trusted
            if cold_active:
                try:
                    recall_info = build_cold_recall_augmentation(
                        entries, positions, cold_store, self._query_tap,
                        kept=self.budget, recent=self.obs_window,
                        max_run=self.pointer_run,
                        threshold=self.pointer_threshold,
                        tail=self.obs_window,
                        pointer=shared_pointer)
                    if recall_info is not None:
                        entries = recall_info["entries"]
                        positions = recall_info["positions"]
                        seq_len = int(positions.numel())
                except Exception as e:
                    logger.warning("KV2 cold-tier recall failed; using "
                                   "unaugmented compaction: %s", e)
                    entries = group_entries
                    positions, positions_trusted, _pos_reason = group_positions[group_i]
                    seq_len = group_seq_len
                    recall_info = None

            ratio = (seq_len - self.budget) / seq_len
            replay_fns = None
            if (self._activation_replays
                    and self._activation_replay_len == group_seq_len
                    and all(idx in self._activation_replays
                            for idx, _k, _v in entries)):
                replay_fns = self._activation_replays
            cache_positions = positions
            lookahead = int(self._activation_replay_meta.get("lookahead", 0) or 0)
            query_window = (max(self.obs_window, int(self.query_window or 0))
                            + lookahead if lookahead else self.query_window)
            selection_boost = None
            if self._query_tap is not None and self.pointer_run > 0:
                def selection_boost(scores, positions, _entries=entries):
                    att = self._query_tap.newest_attention(_entries, positions)
                    boosted, p = pointer_prefetch_scores(
                        scores, positions, att, kept=self.budget,
                        recent=self.obs_window, max_run=self.pointer_run,
                        threshold=self.pointer_threshold)
                    if p is not None:
                        self.pointer_prefetches += 1
                        self.last_pointer = p
                    return boosted
            compressed, keep, used_replay, final_scores = compress_kv_shared(
                entries,
                compression_ratio=ratio,
                chunk_size=self.chunk_size,
                top_ratio=self.top_ratio,
                keep_tail=self.obs_window,
                replay_fns=replay_fns,
                adaptive=self.adaptive,
                query_window=query_window,
                score_layers=self._activation_replay_meta.get("score_layers"),
                cache_positions=cache_positions,
                cached_scores=self._prefill_importance,
                return_scores=True,
                selection_boost=selection_boost,
            )
            if (used_replay and self._prefill_importance is None
                    and final_scores is not None
                    and final_scores.numel() == seq_len
                    and self._activation_replay_len == seq_len):
                # The exact reconstruction importance of prefill positions is
                # static. Keep only this small vector and release the large
                # activation/replay closures at the end of the compaction.
                self._prefill_importance = final_scores.detach().cpu().clone()

            output_positions = None
            if positions_trusted and torch.is_tensor(positions) and positions.numel() == seq_len:
                output_positions = positions.index_select(0, keep.to(positions.device))
            if recall_info is not None and output_positions is not None:
                order = output_positions.argsort()
                sorted_positions = output_positions.index_select(0, order)
                reordered = []
                for layer_idx, k_out, v_out in compressed:
                    dim = k_out.dim() - 2
                    order_in = order.to(k_out.device)
                    k_sorted = k_out.index_select(dim, order_in)
                    v_sorted = v_out.index_select(dim, order_in)
                    reordered.append((layer_idx, k_sorted, v_sorted))
                compressed = reordered
                output_positions = sorted_positions
                self.recall_events += 1
                self.recalled_tokens += int(recall_info["count"])

            if output_positions is not None:
                stamped = []
                for layer_idx, k_out, v_out in compressed:
                    k_out._forge_positions = output_positions.to(k_out.device)
                    k_out._forge_logical_len = int(stream_len)
                    stamped.append((layer_idx, k_out, v_out))
                compressed = stamped

            if cold_active:
                try:
                    _added, capped = update_cold_after_compaction(
                        cold_store, entries, positions, keep,
                        (recall_info["recalled_positions"]
                         if recall_info is not None else None),
                        kv_cold_cap_bytes())
                    if capped and not self._cold_cap_warned:
                        logger.warning("KV2 cold-tier store reached "
                                       "FORGE_KV_COLD_MB; new admissions stop "
                                       "until recalls free space")
                        self._cold_cap_warned = True
                except Exception as e:
                    logger.warning("KV2 cold-tier bookkeeping failed; "
                                   "continuing without it: %s", e)

            for layer_idx, k_out, v_out in compressed:
                out[layer_idx] = (k_out, v_out)
            self.evictions += 1
            self.last_keep_positions = (None if multi_group
                                        or recall_info is not None else keep)
            if used_replay:
                self.stage2_compactions += 1
            changed = True

        # One-shot semantics: either the capture was consumed above or it
        # failed validation. Free it in both cases — regenerated tokens must
        # never be scored against stale prefill positions.
        if changed:
            self.clear_activation_replays()
        return type(past_kv)(out) if isinstance(past_kv, tuple) else out

    def get(self, positions=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len]

    def get_past_kv(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.k_cache is None or self.seq_len == 0:
            return None
        return (self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len])

    def clear(self):
        self.k_cache = None
        self.v_cache = None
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
        replay_pending = bool(self._activation_replays)
        return {
            "type": "kvsquared",
            "budget": self.budget,
            "compression_ratio": self.compression_ratio,
            "obs_window": self.obs_window,
            "chunk_size": self.chunk_size,
            "adaptive": self.adaptive,
            "compact_over": self.compact_over,
            "stage2_reconstruction": self.replay_fn is not None or replay_pending,
            "activation_replay_pending": replay_pending,
            "activation_replay_layers": sorted(self._activation_replays),
            "activation_replay_len": self._activation_replay_len,
            "stage2_compactions": self.stage2_compactions,
            "evictions": self.evictions,
            "current_size": self.seq_len,
            "seq_len": self.seq_len,
            "pointer_run": self.pointer_run,
            "pointer_prefetches": self.pointer_prefetches,
            "cold_positions": (int(self._cold_store.positions.numel())
                               if self._cold_store is not None and kv_cold_enabled()
                               else 0),
            "cold_bytes": (int(self._cold_store.nbytes)
                           if self._cold_store is not None and kv_cold_enabled()
                           else 0),
            "recall_events": self.recall_events,
            "recalled_tokens": self.recalled_tokens,
        }

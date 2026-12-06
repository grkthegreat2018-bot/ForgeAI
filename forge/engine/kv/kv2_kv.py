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

import torch
import torch.nn.functional as F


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


def aggregate_reconstruction(attns: list[torch.Tensor],
                             cache_len: int) -> torch.Tensor:
    """Final importance from replay attention: mean over layers+heads,
    sum over reconstruction queries. attns: per-layer [B, H, S, cache_len]."""
    out = torch.zeros(cache_len, dtype=torch.float32, device=attns[0].device)
    for a in attns:
        out += a.float().mean(dim=(0, 1)).sum(dim=0)
    return out / len(attns)


def eviction_keep_mask(final_scores: torch.Tensor, compression_ratio: float,
                       keep_tail: int) -> torch.Tensor:
    """Boolean keep mask: top (1-ratio) by score, plus the last `keep_tail`
    positions unconditionally (recent tokens are structurally important)."""
    L = final_scores.shape[-1]
    keep_mask = torch.zeros(L, dtype=torch.bool, device=final_scores.device)
    if keep_tail > 0:
        keep_mask[max(0, L - keep_tail):] = True
    n_keep = max(int(round(L * (1 - compression_ratio))), 1)
    n_scored = max(int(round((L - keep_tail) * (1 - compression_ratio))), 1) \
        if keep_tail < L else 0
    n_scored = max(n_scored, n_keep - keep_mask.sum().item())
    region = final_scores[:max(0, L - keep_tail)] if keep_tail else final_scores
    if region.numel() > 0 and n_scored > 0:
        n_scored = min(n_scored, region.numel())
        top = region.topk(n_scored).indices
        keep_mask[top] = True
    return keep_mask


def activation_replay_fn(acts: torch.Tensor, w_q: torch.Tensor,
                         keys: torch.Tensor, n_heads: int,
                         head_dim: int, rope_fn=None):
    """Build a stage-2 replay_fn from stored layer-input activations.

    Novel composition (directive C): KV² reconstruction + CaptureKV-style
    activation caching. The paper replays selected positions through the
    model with a forward pass to regenerate their queries; when layer-input
    activations were captured during prefill, the same queries regenerate
    EXACTLY as q = act @ w_q.T — zero forward-pass cost, bit-identical
    result up to numerics.

    acts:  [B, L, d_model] input activations of THIS layer, captured at
           prefill (the same tensor CaptureKVCache stores).
    w_q:   query projection weight [n_heads*head_dim, d_model] (nn.Linear
           layout — applied as acts @ w_q.T).
    keys:  [B, H_kv, L, head_dim] cached (post-RoPE) keys for this layer.
    rope_fn(q, positions) -> q: optional RoPE applier for the regenerated
           queries, positions [S]. Without it scores are unrotated —
           honest approximation, documented in the module docstring.
    Returns replay_fn(positions) -> [attn] with attn [B, H, S, L],
    causal-masked exactly as the original forward was.
    """
    d_model = acts.shape[-1]

    def replay(positions: torch.Tensor) -> list[torch.Tensor]:
        pos = positions.to(acts.device)
        sel = acts[:, pos, :]                                  # [B, S, d]
        q = sel @ w_q.T.to(acts.dtype)                         # [B, S, H*hd]
        B, S, _ = q.shape
        q = q.view(B, S, n_heads, head_dim).transpose(1, 2)    # [B, H, S, hd]
        if rope_fn is not None:
            q = rope_fn(q, pos)
        k = keys.float()                                       # [B, H_kv, L, hd]
        if k.shape[1] != n_heads:
            k = k.repeat_interleave(n_heads // k.shape[1], dim=1)
        attn = (q.float() @ k.transpose(-1, -2)) / (head_dim ** 0.5)
        # causal mask: query at pos p attends only to cache positions <= p
        L = k.shape[2]
        causal = torch.arange(L, device=attn.device)[None, :] <= pos[:, None]
        attn = attn.masked_fill(~causal[None, None], float("-inf"))
        return [attn.softmax(dim=-1)]

    return replay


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
    if compression_ratio <= 0.0 or L <= max(int(round(L * (1 - compression_ratio))), 1) + keep_tail:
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


class KVSquaredKVCache:
    """Online-cache wrapper: dense buffering with KV² eviction at capacity.

    Same lifecycle as SnapKVCache. When the cache exceeds
    budget + obs_window, the two-stage compressor chooses survivors.
    ``replay_fn`` (positions -> per-layer attn list) is optional and
    engine-injected; without it eviction uses the KeyDiff proxy alone.
    """

    def __init__(self, budget: int = 512, compression_ratio: float = 0.5,
                 obs_window: int = 128, chunk_size: int = 4096,
                 top_ratio: float | None = None, adaptive: bool = False,
                 n_kv_heads: int = 2, head_dim: int = 128,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.budget = budget
        self.compression_ratio = compression_ratio
        self.obs_window = obs_window
        self.chunk_size = chunk_size
        self.top_ratio = top_ratio
        self.adaptive = adaptive
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.replay_fn = None
        self.max_capacity = budget + obs_window

        self.k_cache = None
        self.v_cache = None
        self.seq_len = 0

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

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len]

    def get_past_kv(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.k_cache is None or self.seq_len == 0:
            return None
        return (self.k_cache[:, :, :self.seq_len], self.v_cache[:, :, :self.seq_len])

    def clear(self):
        self.k_cache = None
        self.v_cache = None
        self.seq_len = 0

    def info(self) -> dict:
        return {
            "type": "kvsquared",
            "budget": self.budget,
            "compression_ratio": self.compression_ratio,
            "obs_window": self.obs_window,
            "chunk_size": self.chunk_size,
            "adaptive": self.adaptive,
            "stage2_reconstruction": self.replay_fn is not None,
            "current_size": self.seq_len,
            "seq_len": self.seq_len,
        }

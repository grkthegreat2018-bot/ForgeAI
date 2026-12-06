"""KV² (selective-reconstruction KV compression) port tests — CPU.

Covers: KeyDiff proxy math, chunked selection, entropy-adaptive budget
reallocation, reconstruction aggregation, compress_kv lossless/eviction
behavior, and the online KVSquaredKVCache wrapper.
"""

import torch

from forge.engine.kv.kv2_kv import (
    KVSquaredKVCache,
    activation_replay_fn,
    aggregate_reconstruction,
    compress_kv,
    entropy_adaptive_ratios,
    eviction_keep_mask,
    keydiff_scores,
    select_positions,
)


def test_keydiff_distinctive_keys_score_higher():
    # One key orthogonal to the cluster should be most distinctive.
    keys = torch.zeros(1, 1, 5, 4)
    keys[0, 0, :4] = torch.tensor([1.0, 0.1, 0.0, 0.0])
    keys[0, 0, 4] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    scores = keydiff_scores(keys)
    assert scores.shape == (1, 1, 5)
    assert scores[0, 0, 4] == scores.max()
    assert scores[0, 0, 4] > scores[0, 0, :4].mean()


def test_select_positions_chunked_ratio_and_order():
    torch.manual_seed(0)
    scores = torch.rand(100)
    pos = select_positions(scores, chunk_size=25, ratios=0.5)
    # 4 chunks of 25, 50% each -> 12 or 13 per chunk (round), sorted output
    assert 44 <= pos.numel() <= 52
    assert (pos.sort().values == pos).all()
    assert pos.unique().numel() == pos.numel()
    # top-scored token overall should almost surely be selected; check the
    # per-chunk maxima instead — every chunk's max must be in the selection.
    for c in range(4):
        chunk_max = scores[c * 25:(c + 1) * 25].argmax().item() + c * 25
        assert chunk_max in pos.tolist()


def test_entropy_adaptive_conserves_budget():
    torch.manual_seed(1)
    scores = torch.rand(80)
    ratios = entropy_adaptive_ratios(scores, chunk_size=20, budget_ratio=0.5)
    n_chunks = 4
    assert ratios.shape == (n_chunks,)
    # Budget conservation: sum of per-chunk selections ~ half of 80
    total = sum(int(round(20 * r.item())) for r in ratios)
    assert 36 <= total <= 44


def test_entropy_adaptive_flat_chunks_get_more():
    # Chunk 0: flat (all same score -> high entropy after jitter-free min shift)
    # Chunk 1: peaked (one dominant score)
    scores = torch.cat([
        torch.full((20,), 1.0),
        torch.cat([torch.tensor([10.0]), torch.zeros(19)]),
    ])
    ratios = entropy_adaptive_ratios(scores, chunk_size=20, budget_ratio=0.5)
    assert ratios[0] > ratios[1]


def test_aggregate_reconstruction_sums_over_queries():
    a1 = torch.zeros(1, 2, 3, 10)
    a1[0, 0, 0, 4] = 1.0
    a1[0, 1, 1, 4] = 1.0
    a2 = torch.zeros(1, 2, 3, 10)
    a2[0, 0, 2, 4] = 2.0
    out = aggregate_reconstruction([a1, a2], cache_len=10)
    assert out.shape == (10,)
    # position 4 collects all mass; mean over heads then sum over queries,
    # averaged across the two layers
    assert out[4] > 0
    assert out[4] == out.max()
    assert out[0] == 0


def test_eviction_mask_ratio_and_tail():
    scores = torch.arange(100, dtype=torch.float32)
    mask = eviction_keep_mask(scores, compression_ratio=0.5, keep_tail=10)
    assert mask.dtype == torch.bool
    # tail protected
    assert mask[90:].all()
    # lowest-scored early tokens evicted
    assert not mask[:10].any()


def test_compress_kv_lossless_at_zero_ratio():
    torch.manual_seed(2)
    k = torch.randn(1, 2, 64, 8)
    v = torch.randn(1, 2, 64, 8)
    k2, v2, pos = compress_kv(k.clone(), v.clone(), compression_ratio=0.0)
    assert torch.equal(k2, k) and torch.equal(v2, v)
    assert pos.numel() == 64


def test_compress_kv_evicts_low_proxy_tokens():
    torch.manual_seed(3)
    L, D = 200, 8
    k = torch.randn(1, 1, L, D) * 0.01
    # plant 10 highly distinctive keys
    plant = torch.arange(20, 120, 10)
    for i, p in enumerate(plant):
        k[0, 0, p] = 0
        k[0, 0, p, i % D] = 5.0
    v = torch.randn(1, 1, L, D)
    k2, v2, pos = compress_kv(k, v, compression_ratio=0.5, keep_tail=16)
    out_len = k2.shape[2]
    assert out_len < L
    assert out_len == pos.numel()
    # most planted distinctive keys survive (they dominate the proxy)
    survivors = sum(1 for p in plant.tolist() if p in pos.tolist())
    assert survivors >= 7
    # tail protected
    assert all(p in pos.tolist() for p in range(L - 16, L))


def test_compress_kv_with_replay_prefers_attended_tokens():
    torch.manual_seed(4)
    L = 100
    k = torch.randn(1, 1, L, 8) * 0.01  # flat proxy — reconstruction decides
    v = torch.randn(1, 1, L, 8)
    attended = torch.tensor([5, 30, 60])

    def replay_fn(positions):
        a = torch.zeros(1, 1, positions.numel(), L)
        a[0, 0, :, attended] = 1.0
        return [a]

    _, _, pos = compress_kv(k, v, compression_ratio=0.5, keep_tail=8,
                            top_ratio=0.5, replay_fn=replay_fn)
    kept = pos.tolist()
    hits = sum(1 for p in attended.tolist() if p in kept)
    assert hits >= 2


def test_compress_kv_deterministic():
    torch.manual_seed(5)
    k = torch.randn(1, 2, 128, 8)
    v = torch.randn(1, 2, 128, 8)
    out1 = compress_kv(k.clone(), v.clone(), compression_ratio=0.5, adaptive=True)
    out2 = compress_kv(k.clone(), v.clone(), compression_ratio=0.5, adaptive=True)
    assert torch.equal(out1[0], out2[0])
    assert torch.equal(out1[2], out2[2])


def test_online_cache_eviction_bounds_seq_len():
    torch.manual_seed(6)
    cache = KVSquaredKVCache(budget=64, compression_ratio=0.5,
                             obs_window=16, n_kv_heads=2, head_dim=8,
                             device="cpu", dtype=torch.float32)
    for i in range(150):
        k = torch.randn(1, 2, 1, 8)
        v = torch.randn(1, 2, 1, 8)
        cache.append(k, v, position=i)
    assert cache.seq_len <= cache.max_capacity
    kk, vv = cache.get()
    assert kk.shape[2] == cache.seq_len == vv.shape[2]
    info = cache.info()
    assert info["type"] == "kvsquared"
    assert info["stage2_reconstruction"] is False
    cache.clear()
    assert cache.seq_len == 0
    assert cache.get_past_kv() is None


def test_activation_replay_exact_query_regeneration():
    torch.manual_seed(7)
    B, L, d, H, hd = 1, 40, 32, 2, 16
    acts = torch.randn(B, L, d)
    w_q = torch.randn(H * hd, d) * 0.1
    w_k = torch.randn(H * hd, d) * 0.1
    keys = (acts @ w_k.T).view(B, L, H, hd).transpose(1, 2)  # [B,H,L,hd]
    replay = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd)
    pos = torch.tensor([10, 25])
    attn = replay(pos)[0]
    assert attn.shape == (B, H, 2, L)
    # exactness: regenerated attention logits == direct q·k computation
    q_direct = (acts[:, pos] @ w_q.T).view(B, 2, H, hd).transpose(1, 2)
    logits = (q_direct @ keys.transpose(-1, -2)) / (hd ** 0.5)
    causal = torch.arange(L)[None, :] <= pos[:, None]
    logits = logits.masked_fill(~causal[None, None], float("-inf"))
    ref = logits.softmax(dim=-1)
    assert torch.allclose(attn, ref, atol=1e-5)


def test_activation_replay_causal_mask():
    torch.manual_seed(8)
    B, L, d, H, hd = 1, 30, 16, 1, 16
    acts = torch.randn(B, L, d)
    w_q = torch.randn(H * hd, d) * 0.1
    keys = torch.randn(B, H, L, hd) * 0.1
    replay = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd)
    pos = torch.tensor([5])
    attn = replay(pos)[0]
    # nothing after position 5 may receive attention
    assert attn[0, 0, 0, 6:].abs().max() == 0.0
    # mass on positions <= 5 sums to 1
    assert abs(attn[0, 0, 0, :6].sum().item() - 1.0) < 1e-5


def test_activation_replay_gqa_expansion():
    torch.manual_seed(9)
    B, L, d, H, Hkv, hd = 1, 20, 16, 4, 2, 8
    acts = torch.randn(B, L, d)
    w_q = torch.randn(H * hd, d) * 0.1
    keys = torch.randn(B, Hkv, L, hd) * 0.1
    replay = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd)
    attn = replay(torch.tensor([3, 7]))[0]
    assert attn.shape == (B, H, 2, L)
    assert torch.isfinite(attn).all()


def test_compress_kv_with_activation_replay_end_to_end():
    torch.manual_seed(10)
    B, L, d, H, hd = 1, 120, 32, 2, 16
    acts = torch.randn(B, L, d) * 0.3
    w_q = torch.randn(H * hd, d) * 0.1
    w_k = torch.randn(H * hd, d) * 0.1
    keys = (acts @ w_k.T).view(B, L, H, hd).transpose(1, 2)
    values = torch.randn(B, H, L, hd)
    # plant a dependency: make late-position activations align with the
    # keys of positions 11/47 via w_q/w_k sharing a direction
    replay = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd)
    k2, v2, pos = compress_kv(keys.clone(), values.clone(),
                              compression_ratio=0.5, keep_tail=8,
                              top_ratio=0.5, replay_fn=replay)
    assert k2.shape[2] == pos.numel() < L
    assert torch.isfinite(k2).all()
    # deterministic
    again = compress_kv(keys.clone(), values.clone(),
                        compression_ratio=0.5, keep_tail=8,
                        top_ratio=0.5, replay_fn=replay)
    assert torch.equal(again[2], pos)

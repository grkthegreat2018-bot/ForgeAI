"""KV² (selective-reconstruction KV compression) port tests — CPU.

Covers: KeyDiff proxy math, chunked selection, entropy-adaptive budget
reallocation, reconstruction aggregation, compress_kv lossless/eviction
behavior, and the online KVSquaredKVCache wrapper.
"""

import pytest
import torch

from forge.engine.kv.kv2_kv import (
    KVSquaredKVCache,
    activation_replay_fn,
    aggregate_reconstruction,
    compress_kv,
    compress_kv_shared,
    entropy_adaptive_ratios,
    eviction_keep_mask,
    keydiff_scores,
    head_aggregate,
    merge_exact_scores,
    select_positions,
    span_boost_scores,
)


def test_span_boost_lifts_immediate_neighbors_without_reordering_output():
    scores = torch.tensor([0.1, 0.2, 1.0, 0.2, 0.1, 0.4])
    boosted = span_boost_scores(scores, radius=1, alpha=0.5)
    assert boosted.shape == scores.shape
    assert boosted[1] > scores[1]
    assert boosted[3] > scores[3]
    assert boosted[0] == scores[0] + 0.5 * scores[:2].max()
    assert torch.all(boosted >= scores)


def test_span_boost_uses_logical_not_physical_adjacency():
    # Slots 1 and 2 are physically adjacent survivors 500 tokens apart.
    scores = torch.tensor([0.1, 1.0, 0.2, 0.3])
    positions = torch.tensor([0, 10, 510, 511])
    boosted = span_boost_scores(scores, radius=1, alpha=1.0, positions=positions)
    assert torch.allclose(boosted[1], scores[1] * 2)       # no live neighbor
    assert torch.allclose(boosted[2], scores[2] + scores[3])  # true neighbor
    dense = span_boost_scores(scores, radius=1, alpha=1.0)
    assert torch.allclose(dense[2], scores[2] + scores[1])  # physical semantics


def test_span_boost_forward_prefetches_successors_not_sinks():
    scores = torch.zeros(16)
    scores[0] = 5.0                       # attention sink
    scores[8] = 1.0                       # retrieved first subtoken
    boosted = span_boost_scores(scores, radius=0, alpha=1.0,
                                forward=3, decay=0.5, sinks=4)
    assert torch.allclose(boosted[9:12], torch.tensor([1.0, 0.5, 0.25]))
    assert boosted[12] == 0.0 and boosted[7] == 0.0   # causal, bounded
    assert torch.all(boosted[1:4] == 0.0)             # sink is not a source
    assert boosted[8] == 2.0


@pytest.mark.parametrize("mode", ["hnorm", "rank"])
def test_head_aggregate_normalized_modes_lift_spread_retrieval(monkeypatch, mode):
    # Head 0 spreads retrieval mass over a two-token entity (keys 2, 3);
    # heads 1-3 concentrate on recent key 7. Under max the entity scores
    # half of key 7; per-head normalization lets its top key tie key 7.
    attn = torch.zeros(1, 4, 2, 8)
    attn[:, 0, :, 2] = attn[:, 0, :, 3] = 0.5
    attn[:, 1:, :, 7] = 1.0
    monkeypatch.setenv("FORGE_KV_HEAD_AGG", "max")
    plain = head_aggregate(attn)
    assert plain[2] < plain[7]
    monkeypatch.setenv("FORGE_KV_HEAD_AGG", mode)
    norm = head_aggregate(attn)
    assert torch.isclose(norm[2:4].max(), norm[7], rtol=1e-4)
    assert norm[2:4].min() > norm[0]


def test_head_aggregate_max_keeps_retrieval_head_signal(monkeypatch):
    # Head 0 retrieves distant key 2; heads 1-3 attend locally to key 7.
    attn = torch.zeros(1, 4, 3, 8)
    attn[:, 0, :, 2] = 1.0
    attn[:, 1:, :, 7] = 1.0
    monkeypatch.setenv("FORGE_KV_HEAD_AGG", "max")
    mx = head_aggregate(attn)
    assert mx[2] == mx[7] == 3.0
    monkeypatch.setenv("FORGE_KV_HEAD_AGG", "mean")
    mean = head_aggregate(attn)
    assert mean[2] < mean[7]
    assert torch.allclose(mean.sum(), torch.tensor(3.0))


def test_merge_exact_scores_quantile_maps_proxy_slots(monkeypatch):
    exact = torch.tensor([10.0, 20.0, 30.0, 40.0])
    positions = torch.tensor([0, 1, 2, 3, 4, 5])      # 4, 5 are generated
    proxy = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.45, 0.05])
    monkeypatch.setenv("FORGE_KV_PROXY_QMAP", "0")
    raw = merge_exact_scores(exact, positions, proxy)
    assert raw[4] == proxy[4] and raw[5] == proxy[5]  # incommensurable units
    monkeypatch.setenv("FORGE_KV_PROXY_QMAP", "1")
    out = merge_exact_scores(exact, positions, proxy)
    assert torch.equal(out[:4], exact)
    # Highest proxy rank -> top of the exact scale; lowest -> bottom.
    assert out[4] == exact.max() and out[5] == exact.min()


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


def test_compress_shared_query_tail_included_when_enabled(monkeypatch):
    monkeypatch.setenv("FORGE_KV2_QUERY_TAIL", "1")
    torch.manual_seed(12)
    L = 32
    k = torch.randn(1, 1, L, 4)
    v = torch.randn_like(k)
    seen = []

    def replay(positions):
        seen.append(positions.clone())
        attn = torch.full((1, 1, positions.numel(), L), 1.0 / L)
        return [attn]

    compress_kv_shared([(0, k, v)], compression_ratio=0.5,
                       keep_tail=4, replay_fns={0: replay})
    assert seen
    all_positions = torch.cat(seen).tolist()
    for pos in range(L - 4, L):
        assert pos in all_positions


def test_kvsquared_registry_init_and_decode_live():
    from forge.engine.kv_backend import build_kv_cache

    cache = build_kv_cache("kvsquared", budget=16, obs_window=4)
    cache.init(n_heads=4, head_dim=8, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    assert cache.decode_live is True
    assert cache.compact_over == 20
    assert hasattr(cache, "compact_past_kv")


def test_kvsquared_compact_past_kv_shared_positions_and_passthrough():
    cache = KVSquaredKVCache(budget=12, obs_window=3,
                             n_kv_heads=1, head_dim=4,
                             device="cpu", dtype=torch.float32)
    cache.init(n_heads=1, head_dim=4, n_kv_heads=1, max_seq_len=64,
               device="cpu", dtype=torch.float32)
    T = 30
    pos_values = torch.arange(T, dtype=torch.float32).view(1, 1, T, 1)
    pos_values = pos_values.expand(1, 1, T, 4).contiguous()
    k1 = pos_values.clone()
    k2 = pos_values.clone()
    v1 = torch.randn_like(k1)
    v2 = torch.randn_like(k2)
    conv_state = {"conv": torch.zeros(3)}
    past = [(k1, v1), None, conv_state, (k2, v2)]

    out = cache.compact_past_kv(past)
    assert isinstance(out, list)
    assert out[1] is None and out[2] is conv_state
    len1 = out[0][0].shape[-2]
    len2 = out[3][0].shape[-2]
    assert 0 < len1 == len2 <= 12
    # The exact same original positions survived in both attention layers:
    # shared-position eviction is what keeps hybrid cache semantics coherent.
    assert torch.equal(out[0][0][0, 0, :, 0], out[3][0][0, 0, :, 0])
    assert (out[0][0][0, 0, 1:, 0] > out[0][0][0, 0, :-1, 0]).all()


def test_kvsquared_cached_prefill_importance_survives_repeat_compaction():
    cache = KVSquaredKVCache(budget=6, obs_window=2,
                             n_kv_heads=1, head_dim=4,
                             device="cpu", dtype=torch.float32)
    T = 20
    needle = 3
    k = torch.randn(1, 1, T, 4)
    v = torch.randn_like(k)

    def replay(positions):
        attn = torch.full((1, 1, positions.numel(), T), 0.001)
        attn[:, :, :, needle] = 1.0
        return [attn / attn.sum(dim=-1, keepdim=True)]

    cache.set_activation_replays({0: replay}, T)
    out = cache.compact_past_kv([(k, v)])
    first_keep = cache.last_keep_positions.clone()
    assert needle in first_keep.tolist()
    assert cache._prefill_importance is not None
    assert cache.info()["activation_replay_pending"] is False

    # Simulate the engine's post-compaction metadata plus one generated
    # token. The cached exact prefill score must be gathered through those
    # original positions, not through compressed slot indices.
    k2 = torch.cat([out[0][0], torch.randn(1, 1, 1, 4)], dim=2)
    v2 = torch.cat([out[0][1], torch.randn(1, 1, 1, 4)], dim=2)
    positions = torch.cat([first_keep, torch.tensor([T])])
    k2._forge_positions = positions
    out2 = cache.compact_past_kv([(k2, v2)])
    surviving = positions[cache.last_keep_positions]
    assert needle in surviving.tolist()
    assert T in surviving.tolist()
    assert cache.stage2_compactions == 2
    assert out2[0][0].shape[-2] == 6


def _tiny_capture_model():
    from forge.config import get_config
    from forge.model_loader import ConfigurableResearchLLM

    cfg = get_config("forgelm_tiny")
    cfg.vocab_size = 256
    cfg.device = "cpu"
    cfg.dtype = "float32"
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = ConfigurableResearchLLM(cfg)
    finally:
        torch.set_default_dtype(old)
    model.eval()
    return model


def test_attention_activation_capture_builds_exact_replay():
    from forge.engine.kv.kv2_kv import KV2ActivationCapture

    torch.manual_seed(11)
    model = _tiny_capture_model()
    attn_mod = model.blocks[2].attn  # the one attention layer in forgelm_tiny
    with torch.no_grad():
        attn_mod.q_norm.weight.mul_(1.37)
    attn_mod._qk_norm_identity = False

    capture = KV2ActivationCapture(model, store_device="cpu")
    assert capture.start() is True
    ids = torch.randint(0, 256, (1, 18))
    with torch.no_grad():
        out = model(ids, use_cache=True)
    capture.close()
    past = out[2]
    replays, meta = capture.build_replays(past)
    assert set(replays) == {2}
    assert meta["mismatches"] == []

    acts = capture.activations()[2]
    pos = torch.tensor([2, 11])
    got = replays[2](pos)[0]

    # Independent query-regeneration reference: projection -> qk-norm ->
    # RoPE -> scaled dot-product against the cached post-RoPE keys.
    sel = acts[:, pos, :]
    q = attn_mod.q_proj(sel)
    B, S, _ = q.shape
    q = q.view(B, S, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
    q = attn_mod.q_norm(q)
    pos_ids = pos.view(1, -1).expand(B, -1)
    q = attn_mod.rope(q, position_ids=pos_ids)
    k, _v = past[2]
    if k.shape[1] != attn_mod.n_heads:
        k = k.repeat_interleave(attn_mod.n_heads // k.shape[1], dim=1)
    logits = (q.float() @ k.float().transpose(-1, -2)) / (attn_mod.head_dim ** 0.5)
    causal = torch.arange(k.shape[-2])[None, :] <= pos[:, None]
    logits = logits.masked_fill(~causal[None, None], float("-inf"))
    ref = logits.softmax(dim=-1)
    assert torch.allclose(got, ref, atol=1e-5)


def test_engine_prefill_wires_activation_replay_into_kvsquared(monkeypatch):
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")  # prefill-time replay
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    torch.manual_seed(12)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    ids = torch.randint(0, 256, (1, 20))
    _logits, past = eng._prefill(ids)
    assert past[2][0].shape[-2] <= 8
    assert cache.stage2_compactions == 1
    assert cache.info()["stage2_reconstruction"] is False  # one-shot capture consumed


def test_engine_standard_decoding_prefill_uses_activation_replay(monkeypatch):
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")  # prefill-time replay
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    class Tok:
        eos_token_id = 0
        bos_token_id = 0
        pad_token_id = 0

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.randint(0, 256, (1, 20)))

        def decode(self, *args, **kwargs):
            return "x"

    torch.manual_seed(14)
    model = _tiny_capture_model()
    eng = ForgeEngine(model, Tok(), device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    eng.generate("prompt", max_new_tokens=1, finish_sentence=False)
    assert cache.stage2_compactions == 1


def test_compacted_cache_preserves_logical_rope_position_metadata(monkeypatch):
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")  # prefill-time replay
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache
    from forge.model_loader import unpack_output_with_kv

    torch.manual_seed(15)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    ids = torch.randint(0, 256, (1, 20))
    logits, past = eng._prefill(ids)
    assert past[2][0].shape[-2] <= 8
    assert getattr(past[2][0], "_forge_logical_len", None) == 20
    pos0 = getattr(past[2][0], "_forge_positions", None)
    assert torch.is_tensor(pos0)
    assert pos0.numel() == past[2][0].shape[-2]
    assert int(pos0.max()) < 20

    nxt = logits[:, -1].argmax(-1, keepdim=True)
    with torch.inference_mode():
        out = model(nxt, past_key_values=past, use_cache=True)
    _logits2, past2 = unpack_output_with_kv(out)
    assert past2[2][0].shape[-2] == past[2][0].shape[-2] + 1
    assert getattr(past2[2][0], "_forge_logical_len", None) == 21
    pos1 = getattr(past2[2][0], "_forge_positions", None)
    assert torch.is_tensor(pos1)
    assert pos1.numel() == past2[2][0].shape[-2]
    assert int(pos1[-1]) == 20

    # Compaction happens after the one-token concatenation in decode. The
    # compacted tensor must retain stream time 21, not rewind to the
    # pre-concatenation logical length 20.
    past3 = eng._maybe_compact_past_kv(past2)
    assert getattr(past3[2][0], "_forge_logical_len", None) == 21
    pos2 = getattr(past3[2][0], "_forge_positions", None)
    assert torch.is_tensor(pos2)
    assert pos2.numel() == past3[2][0].shape[-2]


@pytest.mark.parametrize("strategy", ["kvsquared", "snapkv"])
def test_lookahead_defers_first_compaction_to_decode_queries(monkeypatch, strategy):
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache
    from forge.model_loader import unpack_output_with_kv

    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "3")
    monkeypatch.setenv("FORGE_KV_POINTER", "0")   # capture lifecycle, not the tap
    torch.manual_seed(18)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    if strategy == "snapkv":
        cache = build_kv_cache("snapkv", budget=6, observation_window=2)
    else:
        cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache
    attn_mod = model.blocks[2].attn

    ids = torch.randint(0, 256, (1, 20))
    logits, past = eng._prefill(ids)
    assert past[2][0].shape[-2] == 20          # compaction deferred
    assert cache.stage2_compactions == 0 and attn_mod._forward_hooks
    for step in range(3):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        with torch.inference_mode():
            logits, past = unpack_output_with_kv(
                model(nxt, past_key_values=past, use_cache=True))
        past = eng._maybe_compact_past_kv(past)
        if step < 2:
            assert past[2][0].shape[-2] == 21 + step
    assert past[2][0].shape[-2] <= 8
    assert cache.stage2_compactions == 1      # exact replay over 23 slots
    assert cache._prefill_importance.numel() == 23
    assert getattr(eng, "_kv2_lookahead", None) is None
    assert not attn_mod._forward_hooks
    pos = getattr(past[2][0], "_forge_positions")
    assert int(pos.max()) == 22


def test_lookahead_capture_is_bounded_and_dropped_on_next_request(monkeypatch):
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "2")
    monkeypatch.setenv("FORGE_KV_POINTER", "0")   # capture lifecycle, not the tap
    torch.manual_seed(19)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache
    attn_mod = model.blocks[2].attn

    eng._prefill(torch.randint(0, 256, (1, 20)))
    capture = eng._kv2_lookahead["capture"]
    with torch.inference_mode():          # a stray multi-token forward
        model(torch.randint(0, 256, (1, 5)), use_cache=True)
    assert sum(p.shape[1] for p in capture._parts[2]) == 20
    eng._kv2_activation_capture_begin(4)  # next request (below threshold)
    assert getattr(eng, "_kv2_lookahead", None) is None
    assert not attn_mod._forward_hooks


def test_lookahead_self_heals_when_decode_forwards_bypass_hooks(monkeypatch):
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache
    from forge.model_loader import unpack_output_with_kv

    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "2")
    torch.manual_seed(20)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    logits, past = eng._prefill(torch.randint(0, 256, (1, 20)))
    # Simulate graph-replayed decode: hooks never see the decode steps.
    eng._kv2_lookahead["capture"].close()
    for _ in range(2):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        with torch.inference_mode():
            logits, past = unpack_output_with_kv(
                model(nxt, past_key_values=past, use_cache=True))
        past = eng._maybe_compact_past_kv(past)
    assert past[2][0].shape[-2] <= 8            # still compacts (KeyDiff)
    assert cache.stage2_compactions == 0
    assert eng._kv2_lookahead_off is True
    assert eng._kv2_lookahead_steps() == 0      # next request: prefill replay


def test_lookahead_released_when_generation_ends_inside_window(monkeypatch):
    from types import SimpleNamespace

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    class Tok:
        eos_token_id = 0
        bos_token_id = 0
        pad_token_id = 0

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.randint(1, 256, (1, 20)))

        def decode(self, *args, **kwargs):
            return "x"

    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "16")
    monkeypatch.setenv("FORGE_KV_POINTER", "0")   # capture lifecycle, not the tap
    torch.manual_seed(21)
    model = _tiny_capture_model()
    eng = ForgeEngine(model, Tok(), device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    eng.generate("prompt", max_new_tokens=2, finish_sentence=False)
    assert getattr(eng, "_kv2_lookahead", None) is None
    assert not model.blocks[2].attn._forward_hooks
    assert cache.evictions == 0                 # ended before the window


def test_activation_replay_respects_sliding_window():
    torch.manual_seed(16)
    B, L, d, H, hd, W = 1, 12, 16, 2, 8, 3
    acts = torch.randn(B, L, d)
    w_q = torch.randn(H * hd, d) * 0.2
    keys = torch.randn(B, H, L, hd)
    pos = torch.tensor([2, 7, 11])
    full = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd)(pos)[0]
    swa = activation_replay_fn(acts, w_q, keys, n_heads=H, head_dim=hd,
                               sliding_window=W)(pos)[0]
    kpos = torch.arange(L)
    for row, p in enumerate(pos.tolist()):
        outside = (kpos > p) | (p - kpos >= W)
        assert torch.all(swa[:, :, row, outside] == 0)
        # In-window weights are the windowed softmax: the full-causal
        # weights renormalized over the window.
        inside = ~outside
        ref = full[:, :, row, inside]
        ref = ref / ref.sum(dim=-1, keepdim=True)
        assert torch.allclose(swa[:, :, row, inside], ref, atol=1e-6)
    assert torch.allclose(swa.sum(dim=-1), torch.ones_like(swa.sum(dim=-1)))


def test_capture_replay_uses_module_sliding_window(monkeypatch):
    from forge.engine.kv.kv2_kv import KV2ActivationCapture

    monkeypatch.setenv("FORGE_KV_SWA_SCORE", "window")
    torch.manual_seed(17)
    model = _tiny_capture_model()
    attn_mod = model.blocks[2].attn
    attn_mod.sliding_window = 4
    capture = KV2ActivationCapture(model, store_device="cpu")
    assert capture.start() is True
    ids = torch.randint(0, 256, (1, 14))
    with torch.no_grad():
        out = model(ids, use_cache=True)
    capture.close()
    replays, meta = capture.build_replays(out[2])
    assert meta["mismatches"] == []
    assert meta["sliding_layers"] == [2]
    attn = replays[2](torch.tensor([3, 13]))[0]
    kpos = torch.arange(14)
    for row, p in enumerate([3, 13]):
        outside = (kpos > p) | (p - kpos >= 4)
        assert torch.all(attn[:, :, row, outside] == 0)


def test_compress_shared_score_layers_skip_excluded_replays():
    torch.manual_seed(20)
    L = 24
    entries = [(0, torch.randn(1, 1, L, 4), torch.randn(1, 1, L, 4)),
               (1, torch.randn(1, 1, L, 4), torch.randn(1, 1, L, 4))]

    def good(positions):
        return [torch.full((1, 1, positions.numel(), L), 1.0 / L)]

    def must_not_run(positions):
        raise AssertionError("excluded SWA layer was replayed")

    out, keep, used = compress_kv_shared(
        entries, compression_ratio=0.5, keep_tail=2,
        replay_fns={0: good, 1: must_not_run}, score_layers=[0])
    assert used is True
    # Excluded layers are still compacted with the shared survivors.
    assert out[1][1].shape[-2] == keep.numel() == out[0][1].shape[-2]


def test_sliding_window_mask_uses_logical_positions_after_compaction():
    torch.manual_seed(18)
    model = _tiny_capture_model()
    attn_mod = model.blocks[2].attn
    attn_mod.sliding_window = 4
    n_kv, hd, d = attn_mod.n_kv_heads, attn_mod.head_dim, attn_mod.d_model
    # Compacted cache: survivors from original positions 0, 1, 10, 18, 19
    # of a 20-token stream. Query time 20 with W=4 sees only 18, 19 (+self).
    k_all = torch.randn(1, n_kv, 5, hd)
    v_all = torch.randn(1, n_kv, 5, hd)
    k_all._forge_logical_len = 20
    k_all._forge_positions = torch.tensor([0, 1, 10, 18, 19])
    k_in = k_all[:, :, 3:].clone()
    v_in = v_all[:, :, 3:].clone()
    k_in._forge_logical_len = 20
    k_in._forge_positions = torch.tensor([18, 19])
    x = torch.randn(1, 1, d)
    with torch.no_grad():
        out_all = attn_mod(x, past_key_value=(k_all, v_all), use_cache=True)[0]
        out_in = attn_mod(x, past_key_value=(k_in, v_in), use_cache=True)[0]
    # Out-of-window survivors must be invisible to the SWA layer exactly
    # as they are in the uncompressed model.
    assert torch.allclose(out_all, out_in, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="fused QK-norm+RoPE path is CUDA-only")
def test_fused_rope_qknorm_decode_keeps_functional_past(monkeypatch):
    """FORGE_FUSED_ROPE_QKNORM=1 used to skip the functional-cache concat,
    so decode attended only to the new token (logit error ~1.6)."""
    from forge.model_loader import unpack_output_with_kv

    # Engine construction elsewhere in the suite enables TF32 globally;
    # keep this comparison in full fp32 so the tolerance stays meaningful.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(19)
    model = _tiny_capture_model().cuda()
    for blk in model.blocks:
        a = getattr(blk, "attn", None)
        if a is not None and getattr(a, "use_qk_norm", False):
            with torch.no_grad():
                a.q_norm.weight.mul_(1.37)
                a.k_norm.weight.mul_(0.81)
            a._qk_norm_identity = False
    ids = torch.randint(0, 256, (1, 12), device="cuda")
    with torch.no_grad():
        full, _ = unpack_output_with_kv(model(ids, use_cache=True))
        monkeypatch.setenv("FORGE_FUSED_ROPE_QKNORM", "1")
        _l, past = unpack_output_with_kv(model(ids[:, :11], use_cache=True))
        dec, past2 = unpack_output_with_kv(
            model(ids[:, 11:], past_key_values=past, use_cache=True))
    assert torch.allclose(dec[:, -1].float(), full[:, -1].float(), atol=1e-4)
    assert getattr(past2[2][0], "_forge_logical_len", None) == 12


def _cuda_qknorm_tiny(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    model = _tiny_capture_model().cuda()
    attn = model.blocks[2].attn
    with torch.no_grad():
        attn.q_norm.weight.mul_(1.37)
        attn.k_norm.weight.mul_(0.81)
    attn._qk_norm_identity = False
    return model, attn


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="fused QK-norm+RoPE wrapper is CUDA-only")
def test_fused_wrapper_compacted_decode_matches_original(monkeypatch):
    """The opt-in FusedQKNormRopeCacheWrapper derived RoPE time from the
    physical cache length, rewinding positions after compaction (logit
    error ~0.6), and dropped the compressed-cache position metadata."""
    from forge.engine.attention.fused_qk_norm_rope_cache import (
        FusedQKNormRopeCacheWrapper,
    )
    from forge.model_loader import unpack_output_with_kv

    torch.manual_seed(21)
    model, _attn = _cuda_qknorm_tiny(monkeypatch)
    ids = torch.randint(0, 256, (1, 16), device="cuda")
    keep = torch.tensor([0, 1, 2, 8, 12, 13, 14], device="cuda")

    def run():
        with torch.no_grad():
            _l, past = unpack_output_with_kv(model(ids[:, :15], use_cache=True))
            past = list(past)
            for i, e in enumerate(past):
                if isinstance(e, tuple) and len(e) == 2 and torch.is_tensor(e[0]):
                    k, v = e[0][:, :, keep], e[1][:, :, keep]
                    k._forge_logical_len = 15
                    k._forge_positions = keep.clone()
                    past[i] = (k, v)
            lg, past2 = unpack_output_with_kv(
                model(ids[:, 15:], past_key_values=past, use_cache=True))
        return lg[0, -1].float(), past2

    ref, _ = run()
    FusedQKNormRopeCacheWrapper().apply(model)
    got, past2 = run()
    assert torch.allclose(got, ref, atol=1e-4)
    assert getattr(past2[2][0], "_forge_logical_len", None) == 16
    assert past2[2][0]._forge_positions.tolist() == keep.tolist() + [15]


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="fused QK-norm+RoPE wrapper is CUDA-only")
def test_fused_wrapper_delegates_sliding_window_layers(monkeypatch):
    """The wrapper has no SWA mask; SWA layers must use the original forward."""
    from forge.engine.attention.fused_qk_norm_rope_cache import (
        FusedQKNormRopeCacheWrapper,
    )
    from forge.model_loader import unpack_output_with_kv

    torch.manual_seed(22)
    model, attn = _cuda_qknorm_tiny(monkeypatch)
    attn.sliding_window = 4
    ids = torch.randint(0, 256, (1, 12), device="cuda")
    with torch.no_grad():
        ref, _ = unpack_output_with_kv(model(ids, use_cache=True))
        FusedQKNormRopeCacheWrapper().apply(model)
        got, _ = unpack_output_with_kv(model(ids, use_cache=True))
    assert torch.allclose(got.float(), ref.float(), atol=1e-4)


def test_engine_chunked_prefill_wires_activation_replay_into_kvsquared(monkeypatch):
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")  # prefill-time replay
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    torch.manual_seed(13)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    ids = torch.randint(0, 256, (1, 20))
    _logits, past = eng._chunked_prefill(ids, chunk_size=7)
    assert past[2][0].shape[-2] <= 8
    assert cache.stage2_compactions == 1
    assert cache.info()["stage2_reconstruction"] is False


def test_pointer_prefetch_scores_forces_logical_successor_run():
    from forge.engine.kv.kv2_kv import pointer_prefetch_scores

    torch.manual_seed(30)
    L = 64
    scores = torch.rand(L) * 0.1
    scores_orig = scores.clone()
    # Logical position 25 was evicted in a previous compaction: the cache
    # has a gap, and prefetch offsets must skip it rather than read
    # physical adjacency.
    positions = torch.cat([torch.arange(0, 25), torch.arange(26, 65)])
    assert positions.numel() == L
    attention = torch.full((L,), 1e-3)
    attention[20] = 0.6                     # copy pointer at position 20
    out, p = pointer_prefetch_scores(scores, positions, attention,
                                     kept=30, recent=8, max_run=16)
    assert p == 20
    # run = min(16, 30 // 3) = 10 -> logical positions 20..29, minus the
    # missing 25, boosted above every unboosted score, strictly
    # decreasing in logical offset.
    run_positions = [20, 21, 22, 23, 24, 26, 27, 28, 29]
    slot_of = {int(positions[i]): i for i in range(L)}
    run_slots = {slot_of[q] for q in run_positions}
    for q in run_positions:
        assert float(out[slot_of[q]]) > float(scores_orig.max())
    order = sorted(run_positions, key=lambda q: -float(out[slot_of[q]]))
    assert order == run_positions
    others = [i for i in range(L) if i not in run_slots]
    assert float(out[others].max()) <= float(scores_orig.max())
    # the input tensor is never modified in place
    assert torch.equal(scores, scores_orig)


def test_pointer_prefetch_scores_noop_cases():
    from forge.engine.kv.kv2_kv import pointer_prefetch_scores

    torch.manual_seed(31)
    L = 32
    scores = torch.rand(L) * 0.1
    positions = torch.arange(L)

    # attention None -> unchanged
    out, p = pointer_prefetch_scores(scores, positions, None,
                                     kept=20, recent=4)
    assert p is None and torch.equal(out, scores)

    # peak below threshold -> unchanged
    att = torch.full((L,), 0.01)
    out, p = pointer_prefetch_scores(scores, positions, att,
                                     kept=20, recent=4)
    assert p is None and torch.equal(out, scores)

    # peak inside the attention sinks (< 4) is not retrieval evidence
    att = torch.full((L,), 1e-3)
    att[2] = 0.9
    out, p = pointer_prefetch_scores(scores, positions, att,
                                     kept=20, recent=4)
    assert p is None and torch.equal(out, scores)

    # peak inside the protected recent tail (positions >= newest - recent)
    att = torch.full((L,), 1e-3)
    att[29] = 0.9
    out, p = pointer_prefetch_scores(scores, positions, att,
                                     kept=20, recent=4)
    assert p is None and torch.equal(out, scores)

    # max_run 0 disables
    att = torch.full((L,), 1e-3)
    att[10] = 0.9
    out, p = pointer_prefetch_scores(scores, positions, att,
                                     kept=20, recent=4, max_run=0)
    assert p is None and torch.equal(out, scores)


def test_decode_query_tap_matches_exact_replay():
    from forge.engine.kv.kv2_kv import DecodeQueryTap, KV2ActivationCapture

    torch.manual_seed(32)
    model = _tiny_capture_model()
    attn_mod = model.blocks[2].attn  # the one attention layer in forgelm_tiny
    with torch.no_grad():
        attn_mod.q_norm.weight.mul_(1.37)
    attn_mod._qk_norm_identity = False
    ids = torch.randint(0, 256, (1, 19))

    # Reference: exact activation replay of the final query position over
    # a full 19-token forward.
    capture = KV2ActivationCapture(model, store_device="cpu")
    assert capture.start() is True
    with torch.no_grad():
        out = model(ids, use_cache=True)
    capture.close()
    replays, meta = capture.build_replays(out[2])
    assert meta["mismatches"] == []
    ref = replays[2](torch.tensor([18]))[0].amax(dim=(0, 1, 2))

    # Tap: prefill 18 tokens, decode the 19th; the hook must capture the
    # decode-step layer input and regenerate the same attention.
    tap = DecodeQueryTap(model)
    assert tap.active
    with torch.no_grad():
        past = model(ids[:, :18], use_cache=True)[2]
        past2 = model(ids[:, 18:19], past_key_values=past, use_cache=True)[2]
    tap.step_boundary()
    entries = [(2, past2[2][0], past2[2][1])]
    got = tap.newest_attention(entries, torch.arange(19))
    assert got is not None
    assert torch.allclose(got, ref, atol=1e-5)

    # A multi-token forward invalidates the layer entry immediately.
    with torch.no_grad():
        model(ids[:, :5], use_cache=True)
    assert 2 not in tap._last

    # Fresh capture survives one boundary (still fresh) but not two:
    # a hook-less forward must not leave a stale query behind.
    with torch.no_grad():
        model(ids[:, 18:19], past_key_values=past, use_cache=True)
    assert 2 in tap._last
    tap.step_boundary()
    assert 2 in tap._last
    tap.step_boundary()
    assert 2 not in tap._last

    tap.close()
    assert not tap.active
    assert not attn_mod._forward_hooks


@pytest.mark.parametrize("strategy", ["snapkv", "kvsquared"])
def test_pointer_tap_lifecycle_and_prefill_importance_unboosted(monkeypatch, strategy):
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache
    from forge.model_loader import unpack_output_with_kv

    def run_engine(pointer):
        monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "3")
        monkeypatch.setenv("FORGE_KV_POINTER", str(pointer))
        torch.manual_seed(33)
        model = _tiny_capture_model()
        tok = MagicMock()
        tok.eos_token_id = 0
        eng = ForgeEngine(model, tok, device="cpu")
        if strategy == "snapkv":
            cache = build_kv_cache("snapkv", budget=6, observation_window=2)
        else:
            cache = build_kv_cache("kvsquared", budget=8, obs_window=2)
        cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
                   device="cpu", dtype=torch.float32)
        eng.kv_cache = cache
        ids = torch.randint(0, 256, (1, 20))
        logits, past = eng._prefill(ids)
        for _step in range(4):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            with torch.inference_mode():
                logits, past = unpack_output_with_kv(
                    model(nxt, past_key_values=past, use_cache=True))
            past = eng._maybe_compact_past_kv(past)
        return eng, cache

    eng_on, cache_on = run_engine(16)
    tap = getattr(eng_on, "_kv_query_tap", None)
    assert tap is not None and tap.active
    attn_mod = eng_on.model.blocks[2].attn
    # the lookahead capture closed at the first compaction; exactly the
    # tap's one hook remains on the single attention layer
    assert len(attn_mod._forward_hooks) == 1
    assert cache_on.pointer_run == 16
    assert cache_on._prefill_importance is not None

    # Identical run with the prefetch disabled: the exact prefill
    # importance must be bit-identical — the boost is selection-only and
    # is never cached as static evidence.
    eng_off, cache_off = run_engine(0)
    assert getattr(eng_off, "_kv_query_tap", None) is None
    assert not eng_off.model.blocks[2].attn._forward_hooks
    assert cache_off._prefill_importance is not None
    assert torch.equal(cache_off._prefill_importance,
                       cache_on._prefill_importance)

    # Disabling the feature tears the tap down on the next request.
    monkeypatch.setenv("FORGE_KV_POINTER", "0")
    monkeypatch.setenv("FORGE_KV2_ACT_CAPTURE", "off")  # isolate tap teardown
    eng_on._kv2_activation_capture_begin(20)
    assert getattr(eng_on, "_kv_query_tap", None) is None
    assert not attn_mod._forward_hooks



class _ColdPointerTap:
    """Cache-level mock DecodeQueryTap: attention peak at one logical position."""

    def __init__(self, pointer):
        self.pointer = pointer

    def newest_attention(self, entries, positions):
        length = entries[0][1].shape[-2]
        att = torch.full((length,), 1e-3, device=positions.device)
        hit = (positions == self.pointer).nonzero(as_tuple=True)[0]
        if hit.numel():
            att[hit[0]] = 0.9
        return att


def _cold_test_env(monkeypatch):
    monkeypatch.setenv("FORGE_KV_COLD", "1")
    monkeypatch.setenv("FORGE_KV_COLD_MB", "1024")
    monkeypatch.setenv("FORGE_KV_SPAN_RADIUS", "0")
    monkeypatch.setenv("FORGE_KV_SPAN_FORWARD", "0")


def _positioned_kv(length):
    pos = torch.arange(length, dtype=torch.float32).view(1, 1, length, 1)
    k = pos.expand(1, 1, length, 4).contiguous()
    return k, k + 1000.0


def _append_generated(entry, positions, logical_position):
    k, v = entry
    k2 = torch.cat([
        k, torch.full_like(k[:, :, :1], float(logical_position))], dim=2)
    v2 = torch.cat([
        v, torch.full_like(v[:, :, :1], float(logical_position) + 1000.0)], dim=2)
    new_pos = torch.tensor([logical_position], dtype=positions.dtype,
                           device=positions.device)
    stamped = torch.cat([positions, new_pos])
    k2._forge_positions = stamped
    return k2, v2


def _kv2_cold_cache(length=14):
    cache = KVSquaredKVCache(budget=8, obs_window=2,
                             n_kv_heads=1, head_dim=4,
                             device="cpu", dtype=torch.float32)
    cache.init(n_heads=1, head_dim=4, n_kv_heads=1, max_seq_len=64,
               device="cpu", dtype=torch.float32)
    exact = torch.zeros(length)
    exact[0] = 8.0
    exact[1] = 7.0
    exact[2] = 6.0
    exact[4] = 10.0
    cache._prefill_importance = exact
    return cache


def test_kv2_cold_recall_roundtrip_iso_budget_and_ordering(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 14
    cache = _kv2_cold_cache(length)
    tap = _ColdPointerTap(8)       # first compaction points away from position 5
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    k, v = _positioned_kv(length)
    conv_state = {"conv": torch.zeros(2)}
    past = [(k, v), conv_state, (k.clone(), v.clone())]

    out1 = cache.compact_past_kv(past)
    assert torch.is_tensor(cache.last_keep_positions)   # no augmentation yet
    first_keep = cache.last_keep_positions.clone()
    assert out1[0][0].shape[-2] == cache.budget
    assert 5 not in out1[0][0][0, 0, :, 0].tolist()
    assert 5 in cache._cold_store.positions.tolist()
    # The tier itself is host-resident and dtype-preserving.
    assert cache._cold_store.positions.device.type == "cpu"
    assert all(ck.device.type == "cpu" and cv.device.type == "cpu"
               for ck, cv in cache._cold_store.kv.values())
    assert all(ck.dtype == torch.float32 and cv.dtype == torch.float32
               for ck, cv in cache._cold_store.kv.values())
    assert cache.info()["cold_positions"] == length - cache.budget

    # Simulate the engine's position re-stamping plus one generated token.
    next0 = _append_generated(out1[0], first_keep, length)
    next2 = _append_generated(out1[2], first_keep, length)
    tap.pointer = 4                # run 4..5: logical position 5 is cold
    out2 = cache.compact_past_kv([next0, conv_state, next2])

    assert out2[1] is conv_state
    assert out2[0][0].shape[-2] == cache.budget           # iso-budget
    assert cache.last_keep_positions is None              # augmented compaction
    stamp = getattr(out2[0][0], "_forge_positions", None)
    assert torch.is_tensor(stamp)
    assert stamp.numel() == out2[0][0].shape[-2]
    assert 5 in stamp.tolist()
    assert stamp.tolist() == sorted(stamp.tolist())
    assert torch.allclose(out2[0][0][0, 0, :, 0], stamp.float())
    slot = int((stamp == 5).nonzero(as_tuple=True)[0].item())
    assert out2[0][0][0, 0, slot, 0].item() == 5.0
    assert out2[0][1][0, 0, slot, 0].item() == 1005.0
    assert torch.equal(out2[0][0], out2[2][0])  # both layers recalled identically
    assert cache.info()["recall_events"] == 1
    assert cache.info()["recalled_tokens"] == 1


def test_kv2_cold_admission_without_tap_and_multi_group(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 14
    cache = _kv2_cold_cache(length)
    k, v = _positioned_kv(length)
    out = cache.compact_past_kv([(k, v)])
    evicted = length - out[0][0].shape[-2]
    assert evicted > 0
    assert cache.info()["cold_positions"] == evicted
    assert cache.info()["recall_events"] == 0
    assert torch.is_tensor(cache.last_keep_positions)

    # Multiple sequence-length groups now keep the temporal channel:
    # compactions admit per-layer cold rows independently.
    multi = _kv2_cold_cache(20)
    k20, v20 = _positioned_kv(20)
    k10, v10 = _positioned_kv(10)
    out_multi = multi.compact_past_kv([(k20, v20), (k10, v10)])
    assert out_multi[0][0].shape[-2] <= multi.budget
    assert out_multi[1][0].shape[-2] <= multi.budget
    assert multi.info()["cold_positions"] > 0
    assert multi._cold_store is not None


def test_kv2_cold_env_disable_is_bit_identical(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 14
    k, v = _positioned_kv(length)

    # The first enabled compaction cannot recall yet (the tier starts empty),
    # so it is a strict baseline for the disabled legacy path. Admission is
    # post-selection and must not perturb either bits or keep indices.
    enabled = _kv2_cold_cache(length)
    tap_enabled = _ColdPointerTap(8)
    enabled.set_query_tap(tap_enabled, max_run=4, threshold=0.05)
    out_enabled = enabled.compact_past_kv([(k.clone(), v.clone())])
    assert enabled.info()["cold_positions"] > 0

    monkeypatch.setenv("FORGE_KV_COLD", "0")
    disabled = _kv2_cold_cache(length)
    tap_disabled = _ColdPointerTap(8)
    disabled.set_query_tap(tap_disabled, max_run=4, threshold=0.05)
    out_disabled = disabled.compact_past_kv([(k.clone(), v.clone())])

    assert torch.equal(out_enabled[0][0], out_disabled[0][0])
    assert torch.equal(out_enabled[0][1], out_disabled[0][1])
    assert torch.equal(enabled.last_keep_positions,
                       disabled.last_keep_positions)
    assert disabled._cold_store is None
    assert disabled.info()["cold_positions"] == 0

    # Even with the pointer later aimed at the missing span there is no
    # cold store and therefore no augmented compaction.
    tap_disabled.pointer = 4
    nxt = _append_generated(out_disabled[0],
                            disabled.last_keep_positions.clone(), length)
    disabled.compact_past_kv([nxt])
    assert torch.is_tensor(disabled.last_keep_positions)
    assert disabled.info()["recall_events"] == 0
    assert disabled.info()["cold_positions"] == 0




def test_kv2_cold_cap_blocks_admission_but_not_recall(monkeypatch):
    _cold_test_env(monkeypatch)
    monkeypatch.setenv("FORGE_KV_COLD_MB", "0")
    length = 14
    blocked = _kv2_cold_cache(length)
    k, v = _positioned_kv(length)
    out = blocked.compact_past_kv([(k, v)])   # must not raise at the cap
    assert out[0][0].shape[-2] == blocked.budget
    assert blocked.info()["cold_positions"] == 0

    # Positions admitted before the cap was tightened remain recallable:
    # the cap stops new admissions, not use of the existing full-fidelity tier.
    monkeypatch.setenv("FORGE_KV_COLD_MB", "1024")
    cache = _kv2_cold_cache(length)
    tap = _ColdPointerTap(8)
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    k, v = _positioned_kv(length)
    out1 = cache.compact_past_kv([(k, v)])
    assert 5 in cache._cold_store.positions.tolist()
    first_keep = cache.last_keep_positions.clone()
    monkeypatch.setenv("FORGE_KV_COLD_MB", "0")
    nxt = _append_generated(out1[0], first_keep, length)
    tap.pointer = 4
    out2 = cache.compact_past_kv([nxt])
    stamp = getattr(out2[0][0], "_forge_positions", None)
    assert torch.is_tensor(stamp) and 5 in stamp.tolist()
    assert cache.info()["recall_events"] == 1


def test_kv2_clear_drops_cold_store_and_recall_finds_nothing(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 14
    cache = _kv2_cold_cache(length)
    tap = _ColdPointerTap(8)
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    k, v = _positioned_kv(length)
    out1 = cache.compact_past_kv([(k, v)])
    first_keep = cache.last_keep_positions.clone()
    assert cache.info()["cold_positions"] > 0

    cache.clear()
    assert cache.info()["cold_positions"] == 0
    assert cache.info()["recall_events"] == 0
    assert cache.info()["recalled_tokens"] == 0

    # Reuse the compacted tensors as a valid hot cache. The pointer is again
    # aimed at position 5, but the cold tier was dropped, so this must be an
    # ordinary compaction with valid physical keep indices.
    exact = torch.zeros(length)
    exact[0] = 8.0
    exact[1] = 7.0
    exact[2] = 6.0
    exact[4] = 10.0
    cache._prefill_importance = exact
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    tap.pointer = 4
    nxt = _append_generated(out1[0], first_keep, length)
    cache.compact_past_kv([nxt])
    assert cache.info()["recall_events"] == 0
    assert torch.is_tensor(cache.last_keep_positions)
def _positioned_span(start, length):
    pos = torch.arange(start, start + length, dtype=torch.float32).view(1, 1, length, 1)
    k = pos.expand(1, 1, length, 4).contiguous()
    return k, k + 1000.0


def _kv2_multi_inputs(cache):
    tap = _ColdPointerTap(-1)
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    ka, va = _positioned_span(0, 16)
    kb, vb = _positioned_span(6, 10)
    conv_state = {"conv": torch.zeros(2)}
    past = [(ka, va), (ka.clone(), va.clone()), conv_state, (kb, vb), None]
    return tap, past, conv_state


def _kv2_append_all(out, indices, logical):
    appended = {}
    for idx in indices:
        positions = getattr(out[idx][0], "_forge_positions")
        assert torch.is_tensor(positions)
        appended[idx] = _append_generated(out[idx], positions, logical)
    return appended


def test_kv2_multigroup_recall_independent_iso_budget_and_passthrough(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 16
    cache = _kv2_cold_cache(length)
    exact = torch.zeros(length)
    for pos, score in [(0, 10.0), (6, 10.0), (7, 10.0),
                       (9, 10.0), (10, 10.0), (11, 10.0), (12, 5.0)]:
        exact[pos] = score
    cache._prefill_importance = exact
    tap, past, conv_state = _kv2_multi_inputs(cache)

    out1 = cache.compact_past_kv(past)
    assert out1[2] is conv_state and out1[4] is None
    assert out1[0][0].shape[-2] == cache.budget
    assert out1[3][0].shape[-2] == cache.budget
    pos_a = getattr(out1[0][0], "_forge_positions")
    pos_b = getattr(out1[3][0], "_forge_positions")
    assert torch.is_tensor(pos_a) and torch.is_tensor(pos_b)
    assert pos_a.tolist() != pos_b.tolist()       # same length, different span
    assert 8 not in pos_a.tolist() and 8 not in pos_b.tolist()
    store = cache._cold_store
    assert store is not None
    assert store.positions.tolist().count(8) == 1  # union view dedupes metadata
    assert all(8 in store._layer_positions[i].tolist() for i in (0, 1, 3))
    per_row = 32  # fp32 [1,1,1,4] K+V for one logical position in one layer
    assert store.nbytes == sum(store._layer_positions[i].numel() * per_row
                               for i in (0, 1, 3))

    appended = _kv2_append_all(out1, (0, 1, 3), length)
    tap.pointer = 7                             # shared run 7..10; only 8 is cold
    out2 = cache.compact_past_kv([
        appended[0], appended[1], conv_state, appended[3], None])

    assert out2[2] is conv_state and out2[4] is None
    assert cache.last_keep_positions is None
    assert cache.info()["recall_events"] == 2       # one augmentation per logical group
    assert cache.info()["recalled_tokens"] == 2
    for idx in (0, 1, 3):
        assert out2[idx][0].shape[-2] == cache.budget  # iso-budget per group
        stamp = getattr(out2[idx][0], "_forge_positions")
        assert torch.is_tensor(stamp)
        assert stamp.tolist() == sorted(stamp.tolist())
        assert 8 in stamp.tolist()
        assert torch.allclose(out2[idx][0][0, 0, :, 0], stamp.float())
        slot = int((stamp == 8).nonzero(as_tuple=True)[0].item())
        assert out2[idx][0][0, 0, slot, 0].item() == 8.0
        assert out2[idx][1][0, 0, slot, 0].item() == 1008.0
        hot = set(stamp.tolist())
        cold = set(store._layer_positions.get(idx, torch.empty(0, dtype=torch.long)).tolist())
        assert not (hot & cold)                         # hot/cold are disjoint


def test_kv2_multigroup_position_hot_in_b_recalls_only_group_a(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 16
    cache = _kv2_cold_cache(length)
    exact = torch.zeros(length)
    for pos, score in [(0, 10.0), (1, 10.0), (2, 10.0), (3, 10.0),
                       (4, 10.0), (6, 9.0), (8, 5.0), (7, 4.0), (9, 4.0)]:
        exact[pos] = score
    cache._prefill_importance = exact
    tap, past, conv_state = _kv2_multi_inputs(cache)

    out1 = cache.compact_past_kv(past)
    pos_a = getattr(out1[0][0], "_forge_positions")
    pos_b = getattr(out1[3][0], "_forge_positions")
    assert 8 not in pos_a.tolist()                 # cold in full-attention group A
    assert 8 in pos_b.tolist()                     # still hot in trailing group B
    store = cache._cold_store
    assert all(8 in store._layer_positions[i].tolist() for i in (0, 1))
    assert 8 not in store._layer_positions[3].tolist()

    appended = _kv2_append_all(out1, (0, 1, 3), length)
    tap.pointer = 7
    out2 = cache.compact_past_kv([
        appended[0], appended[1], conv_state, appended[3], None])

    assert cache.info()["recall_events"] == 1       # group B was already hot -> no-op
    assert cache.info()["recalled_tokens"] == 2     # run positions 7,8 in group A
    assert 8 in getattr(out2[0][0], "_forge_positions").tolist()
    assert 8 in getattr(out2[3][0], "_forge_positions").tolist()
    assert all(8 not in store._layer_positions[i].tolist() for i in (0, 1))
    assert 8 not in store._layer_positions[3].tolist()


def test_cold_store_per_layer_accounting_and_scoped_remove(monkeypatch):
    _cold_test_env(monkeypatch)
    from forge.engine.kv.kv2_kv import KVColdTierStore

    ka, va = _positioned_span(8, 1)
    kb, vb = _positioned_span(8, 1)
    positions = torch.tensor([8])
    slots = torch.tensor([0])
    row_bytes = 32

    store = KVColdTierStore()
    added, capped = store.admit([(0, ka, va), (1, ka.clone(), va.clone())],
                                positions, slots, cap_bytes=2 * row_bytes)
    assert (added, capped) == (1, False)
    assert store.nbytes == 2 * row_bytes
    added, capped = store.admit([(2, kb, vb)], positions, slots,
                                cap_bytes=3 * row_bytes)
    assert (added, capped) == (1, False)
    assert store.nbytes == 3 * row_bytes
    assert store.positions.tolist() == [8]          # shared logical metadata once

    before = store.nbytes
    added, capped = store.admit([(0, ka, va), (1, ka.clone(), va.clone())],
                                positions, slots, cap_bytes=3 * row_bytes)
    assert (added, capped) == (0, False)            # same layer/position never double-counts
    assert store.nbytes == before

    got = store.gather([8], [0, 1, 2])
    assert got is not None and got[0].tolist() == [8]
    store.remove([8], layer_ids=[0, 1])
    assert store.nbytes == row_bytes                # layer 2's independent row remains
    assert store.positions.tolist() == [8]
    store.remove([8], layer_ids=[0, 1])             # repeated removal is a no-op
    assert store.nbytes == row_bytes
    store.remove([8], layer_ids=[2])
    assert store.nbytes == 0
    assert store.positions.numel() == 0

    blocked = KVColdTierStore()
    blocked.admit([(0, ka, va), (1, ka.clone(), va.clone())],
                  positions, slots, cap_bytes=2 * row_bytes)
    added, capped = blocked.admit([(2, kb, vb)], positions, slots,
                                  cap_bytes=3 * row_bytes - 1)
    assert (added, capped) == (0, True)             # atomic group-position admission
    assert blocked.nbytes == 2 * row_bytes


def test_kv2_multigroup_conflicting_logical_clock_disables_cold(monkeypatch):
    _cold_test_env(monkeypatch)
    multi = _kv2_cold_cache(20)
    k20, v20 = _positioned_kv(20)
    k10, v10 = _positioned_kv(10)
    k20._forge_logical_len = 20
    k10._forge_logical_len = 10      # not one shared logical stream clock
    out = multi.compact_past_kv([(k20, v20), (k10, v10)])
    assert out[0][0].shape[-2] <= multi.budget
    assert out[1][0].shape[-2] <= multi.budget
    assert multi.info()["cold_positions"] == 0
    assert multi._cold_store is None

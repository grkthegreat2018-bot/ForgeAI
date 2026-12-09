"""Engine-level CPU regression tests for copy-pointer + cold-recall KV wiring.

The GPU benchmarks exercise these paths on real checkpoints, but nothing else
checks that the engine still installs the DecodeQueryTap, advances its step
boundaries, resets stream-local scoring state at a new prefill, and preserves
logical positions when live compaction recalls cold K/V.  These tests use
random-init ``forgelm_tiny`` models on CPU.

Coverage seams and honest gaps:
  * The decode loop is driven through ``engine._prefill()`` plus the same
    functional ``model(..., past_key_values=...)`` +
    ``engine._maybe_compact_past_kv()`` seam used by StandardDecoding and by
    the existing KV2 unit tests.  Tokenizer facing ``generate()`` plumbing,
    prefix-cache reuse, speculative/verify decoding, and stop-string handling
    are outside this regression module.
  * CUDA-graph replay, CUDA stream capture suppression, fused CUDA
    QK-norm+RoPE kernels, torch.compile, quantized/preallocated KV caches, and
    real checkpoint weights are not CPU-drivable cheaply (or at all) and are
    deliberately not exercised here.
  * The recall test uses the engine-installed tap object but replaces only its
    attention-reduction method with a deterministic pointer peak.  Hook
    installation, capture, and freshness remain real; the substitution exists
    because a random-init tiny model has no learned induction head that can be
    relied upon to point at a chosen cold span.
"""

import os
from unittest.mock import MagicMock

import pytest
import torch


_ATTENTION_LAYER = 2  # forgelm_tiny layer_types: conv, conv, attention, conv
_N_HEADS = 4
_N_KV_HEADS = 2
_HEAD_DIM = 32
_MAX_SEQ_LEN = 128
_DEFAULT_POINTER_RUN = 32


@pytest.fixture(autouse=True)
def _clean_kv_environment(monkeypatch):
    """Isolate every KV-related env knob; lookahead would defer compaction."""
    for name in list(os.environ):
        if name.startswith("FORGE_KV") or name in {
            "FORGE_LOOPTHINK", "FORGE_FUSED_ROPE_QKNORM",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")


def _tiny_model(attention_layers=1):
    from forge.config import get_config
    from forge.model_loader import ConfigurableResearchLLM

    cfg = get_config("forgelm_tiny")
    cfg.vocab_size = 256
    cfg.device = "cpu"
    cfg.dtype = "float32"
    if attention_layers == 2:
        # Still tiny, but exercises the shared survivor/position wiring across
        # more than one attention entry instead of the stock single layer.
        cfg.layer_types = ["conv", "attention", "attention", "conv"]
    else:
        assert attention_layers == 1
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = ConfigurableResearchLLM(cfg)
    finally:
        torch.set_default_dtype(old)
    model.eval()
    return model


def _init_cache_geometry(cache):
    cache.init(n_heads=_N_HEADS, head_dim=_HEAD_DIM, n_kv_heads=_N_KV_HEADS,
               max_seq_len=_MAX_SEQ_LEN, device="cpu", dtype=torch.float32)
    return cache


def _make_cache(strategy, budget=None, obs=2):
    from forge.engine.kv_backend import build_kv_cache

    if budget is None:
        budget = 6 if strategy == "snapkv" else 8
    if strategy == "snapkv":
        cache = build_kv_cache(strategy, budget=budget, observation_window=obs)
    elif strategy == "kvsquared":
        cache = build_kv_cache(strategy, budget=budget, obs_window=obs)
    else:
        cache = build_kv_cache(strategy)
    return _init_cache_geometry(cache)


def _engine(strategy, *, seed=100, budget=None, obs=2, attention_layers=1):
    from forge.engine.forge_engine import ForgeEngine

    torch.manual_seed(seed)
    model = _tiny_model(attention_layers=attention_layers)
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    eng.kv_cache = _make_cache(strategy, budget=budget, obs=obs)
    return eng, eng.kv_cache


def _ids(length):
    # Deterministic, nonconstant token stream; no RNG consumption means the
    # bit-identity test compares identical model initializations alone.
    return ((torch.arange(length, dtype=torch.long) * 7 + 3) % 256).unsqueeze(0)


def _attention_entries(past_kv):
    entries = []
    for idx, entry in enumerate(past_kv):
        if (isinstance(entry, tuple) and len(entry) == 2
                and torch.is_tensor(entry[0]) and torch.is_tensor(entry[1])):
            entries.append((idx, entry[0], entry[1]))
    assert entries
    return entries


def _attention_k(past_kv):
    return _attention_entries(past_kv)[0][1]


def _decode_one(model, logits, past_kv):
    from forge.model_loader import unpack_output_with_kv

    nxt = logits[:, -1].argmax(-1, keepdim=True)
    with torch.inference_mode():
        return unpack_output_with_kv(
            model(nxt, past_key_values=past_kv, use_cache=True))


def _assert_logical_positions(k, logical_len):
    assert getattr(k, "_forge_logical_len", None) == logical_len
    pos = getattr(k, "_forge_positions", None)
    assert torch.is_tensor(pos)
    assert pos.numel() == k.shape[-2]
    assert pos.device == k.device
    assert pos.unique().numel() == pos.numel()
    assert bool(((pos >= 0) & (pos < logical_len)).all())
    if pos.numel() > 1:
        assert bool((pos[1:] > pos[:-1]).all())
    # The newest token is inside the protected decode tail, so physical order
    # must end at the current logical stream time rather than rewinding.
    assert int(pos[-1]) == logical_len - 1
    return pos


def _assert_shared_logical_positions(past_kv, logical_len, n_entries=None):
    entries = _attention_entries(past_kv)
    if n_entries is not None:
        assert len(entries) == n_entries
    reference = None
    for _idx, k, v in entries:
        assert k.shape[-2] == v.shape[-2]
        pos = _assert_logical_positions(k, logical_len)
        if reference is None:
            reference = pos
        else:
            assert torch.equal(pos, reference)
    return reference, entries


@pytest.mark.parametrize("strategy", ["snapkv", "kvsquared"])
@pytest.mark.parametrize("pointer", ["default", "0"])
def test_pointer_tap_installation_follows_env(monkeypatch, strategy, pointer):
    if pointer == "0":
        monkeypatch.setenv("FORGE_KV_POINTER", "0")

    eng, cache = _engine(strategy, seed=101)
    eng._prefill(_ids(4))  # below the capture threshold: sync still runs first

    tap = getattr(eng, "_kv_query_tap", None)
    hooks = eng.model.blocks[_ATTENTION_LAYER].attn._forward_hooks
    if pointer == "0":
        assert tap is None
        assert cache.pointer_run == 0
        assert not hooks
        return

    assert tap is not None and tap.active
    assert cache._query_tap is tap
    assert cache.pointer_run == _DEFAULT_POINTER_RUN
    assert len(hooks) == 1  # one full-attention layer in forgelm_tiny
    tap.close()
    assert not hooks


def test_pointer_tap_torn_down_when_next_request_uses_standard_cache():
    eng, _cache = _engine("snapkv", seed=102)
    eng._prefill(_ids(4))
    tap = getattr(eng, "_kv_query_tap", None)
    assert tap is not None and tap.active
    attn_mod = eng.model.blocks[_ATTENTION_LAYER].attn
    assert len(attn_mod._forward_hooks) == 1

    eng.kv_cache = _make_cache("standard")
    eng._prefill(_ids(4))  # sync runs before the incapable-cache early return

    assert getattr(eng, "_kv_query_tap", None) is None
    assert not tap.active
    assert not attn_mod._forward_hooks


def test_step_boundary_drops_tap_entries_not_refreshed_through_engine():
    eng, cache = _engine("snapkv", seed=103)
    logits, past = eng._prefill(_ids(4))  # no compaction; just installs the tap
    assert cache.evictions == 0
    tap = getattr(eng, "_kv_query_tap", None)
    assert tap is not None and tap.active

    logits, past = _decode_one(eng.model, logits, past)
    assert _ATTENTION_LAYER in tap._last

    # The first engine boundary consumed the hook freshness bit but keeps the
    # entry.  A second boundary with no intervening hooked decode forward is
    # the hook-less-forward case: the stale query must be dropped.
    eng._maybe_compact_past_kv(past)
    assert _ATTENTION_LAYER in tap._last
    eng._maybe_compact_past_kv(past)
    assert _ATTENTION_LAYER not in tap._last

    # The tap itself remains live; the next real decode hook refreshes it.
    logits, past = _decode_one(eng.model, logits, past)
    assert _ATTENTION_LAYER in tap._last


def test_snapkv_engine_decode_compactions_positions_and_telemetry():
    eng, cache = _engine("snapkv", seed=123, budget=6, obs=2,
                         attention_layers=2)
    prompt_len = 20
    logical_len = prompt_len
    logits, past = eng._prefill(_ids(prompt_len))

    assert cache.evictions == 1
    _pos, entries = _assert_shared_logical_positions(past, logical_len, 2)
    assert all(k.shape[-2] <= cache.max_capacity for _i, k, _v in entries)

    steps = 5
    for _ in range(steps):
        logits, past = _decode_one(eng.model, logits, past)
        logical_len += 1
        past = eng._maybe_compact_past_kv(past)
        _pos, entries = _assert_shared_logical_positions(past, logical_len, 2)
        assert all(k.shape[-2] <= cache.max_capacity for _i, k, _v in entries)

    # With capacity 8, every one-token append crosses compact_over again.
    assert cache.evictions == 1 + steps
    assert getattr(eng, "_kv_query_tap", None) is not None

    info = cache.info()
    telemetry = {
        "pointer_run", "pointer_prefetches", "cold_positions", "cold_bytes",
        "recall_events", "recalled_tokens", "evictions", "stage2_compactions",
    }
    assert telemetry <= set(info)
    assert info["pointer_run"] == _DEFAULT_POINTER_RUN
    assert info["pointer_prefetches"] > 0  # the real tap influenced a compaction
    assert info["cold_positions"] > 0
    assert info["cold_bytes"] > 0
    assert info["recall_events"] >= 0
    assert info["recalled_tokens"] >= 0


@pytest.mark.parametrize("strategy", ["snapkv", "kvsquared"])
def test_next_prefill_resets_stream_local_importance_and_cold_tier(strategy):
    eng, cache = _engine(strategy, seed=104)
    eng._prefill(_ids(20))
    first_importance = cache._prefill_importance
    first_store = cache._cold_store
    assert torch.is_tensor(first_importance)
    assert first_store is not None

    # The strategy object is reused by the engine, but logical position zero
    # means a different token sequence on the next request.  Both the exact
    # importance vector and the cold K/V bytes are therefore stream-local.
    ids2 = (_ids(24) + 37) % 256
    _logits, past = eng._prefill(ids2)

    assert torch.is_tensor(cache._prefill_importance)
    assert cache._prefill_importance is not first_importance
    assert cache._prefill_importance.numel() == 24
    assert cache._cold_store is not None
    assert cache._cold_store is not first_store
    cold_pos = cache._cold_store.positions
    assert cold_pos.unique().numel() == cold_pos.numel()
    assert int(cold_pos.max()) < 24
    hot = set(_attention_k(past)._forge_positions.tolist())
    cold = set(cold_pos.tolist())
    assert hot.isdisjoint(cold)
    assert hot | cold == set(range(24))


@pytest.mark.parametrize("strategy", ["snapkv", "kvsquared"])
def test_cold_env_gate_first_engine_compaction_is_bit_identical(
        monkeypatch, strategy):
    ids = _ids(24)

    def run(enabled):
        monkeypatch.setenv("FORGE_KV_COLD", "1" if enabled else "0")
        eng, cache = _engine(strategy, seed=77)
        logits, past = eng._prefill(ids.clone())
        entry = past[_ATTENTION_LAYER]
        k, v = entry
        keep = cache.last_keep_positions
        assert torch.is_tensor(keep)
        return {
            "logits": logits.detach().clone(),
            "k": k.clone(),
            "v": v.clone(),
            "positions": k._forge_positions.clone(),
            "logical_len": k._forge_logical_len,
            "keep": keep.clone(),
            "cold_positions": cache.info()["cold_positions"],
            "cold_store": cache._cold_store is not None,
            "evictions": cache.evictions,
        }

    enabled = run(True)
    disabled = run(False)

    assert enabled["evictions"] == disabled["evictions"] == 1
    assert enabled["cold_store"] is True
    assert enabled["cold_positions"] > 0
    assert disabled["cold_store"] is False
    assert disabled["cold_positions"] == 0
    assert torch.equal(enabled["logits"], disabled["logits"])
    assert torch.equal(enabled["k"], disabled["k"])
    assert torch.equal(enabled["v"], disabled["v"])
    assert torch.equal(enabled["positions"], disabled["positions"])
    assert torch.equal(enabled["keep"], disabled["keep"])
    assert enabled["logical_len"] == disabled["logical_len"] == 24


def test_engine_recall_augmentation_preserves_cache_stamped_positions():
    # Capacity 10 gives a three-slot pointer run (kept//3).  A 40-token prompt
    # leaves enough cold positions that a hot, non-sink, non-recent pointer
    # with a cold successor is a structural certainty rather than a tuned seed.
    eng, cache = _engine("snapkv", seed=123, budget=8, obs=2,
                         attention_layers=2)
    prompt_len = 40
    logits, past = eng._prefill(_ids(prompt_len))
    assert cache.evictions == 1
    assert cache._cold_store is not None
    assert cache._cold_store.positions.numel() > 0

    first_pos = _attention_k(past)._forge_positions.clone()
    hot = set(first_pos.tolist())
    cold = set(cache._cold_store.positions.tolist())
    newest = int(first_pos.max())
    run = min(cache.pointer_run, max(1, cache.max_capacity // 3))
    choice = None
    for pointer in sorted(hot):
        # mirror pointer_prefetch_scores' sink/recency eligibility exactly
        if pointer < 4 or pointer >= newest - cache.obs_window:
            continue
        targets = [q for q in range(pointer, pointer + run) if q in cold]
        if targets:
            choice = (pointer, targets)
            break
    assert choice is not None
    pointer, targets = choice

    # Decode one real token so the tap has traversed the real engine boundary
    # once, then force only the attention peak.  The forward hooks themselves
    # remain the production DecodeQueryTap hooks.
    logits, past = _decode_one(eng.model, logits, past)
    logical_len = prompt_len + 1
    _assert_logical_positions(_attention_k(past), logical_len)
    tap = getattr(eng, "_kv_query_tap", None)
    assert tap is not None and cache._query_tap is tap

    def controlled_attention(_entries, positions):
        attention = torch.full((int(positions.numel()),), 1e-4,
                               device=positions.device)
        hit = (positions == pointer).nonzero(as_tuple=True)[0]
        if hit.numel():
            attention[hit[0]] = 0.95
        return attention

    tap.newest_attention = controlled_attention

    # Passive spy: record the logical positions the production cache stamped
    # before the engine's post-compaction re-stamping logic gets the output.
    original_compact = cache.compact_past_kv
    cache_stamps = []

    def compact_spy(past_kv):
        out = original_compact(past_kv)
        stamp_map = {}
        for idx, k, _v in _attention_entries(out):
            stamp = getattr(k, "_forge_positions", None)
            stamp_map[idx] = stamp.clone() if torch.is_tensor(stamp) else None
        cache_stamps.append(stamp_map)
        return out

    cache.compact_past_kv = compact_spy
    evictions_before = cache.evictions
    past = eng._maybe_compact_past_kv(past)

    assert cache.evictions == evictions_before + 1
    assert cache.recall_events == 1
    assert cache.recalled_tokens >= 1
    assert cache.last_keep_positions is None  # augmented compaction suppresses it
    assert cache_stamps and len(cache_stamps[-1]) == 2
    assert all(torch.is_tensor(p) for p in cache_stamps[-1].values())

    final_pos, entries = _assert_shared_logical_positions(past, logical_len, 2)
    # This is the regression assertion: with last_keep_positions suppressed,
    # the engine must not reinterpret augmented physical slots through the
    # pre-augmentation index space.  Every layer's output must remain exactly
    # the logical survivor stamp produced by the cache.
    for idx, k, _v in entries:
        assert torch.equal(k._forge_positions, cache_stamps[-1][idx])
    assert torch.equal(final_pos, cache_stamps[-1][entries[0][0]])
    assert final_pos.tolist() == sorted(final_pos.tolist())
    assert any(int(target) in final_pos.tolist() for target in targets)

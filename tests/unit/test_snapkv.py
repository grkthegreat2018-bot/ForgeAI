"""Live SnapKV compaction bridge tests."""

import torch

from forge.engine.kv.snapkv import SnapKVCache


def test_snapkv_registry_init_and_decode_live():
    from forge.engine.kv_backend import build_kv_cache

    cache = build_kv_cache("snapkv", budget=8, observation_window=4)
    cache.init(n_heads=4, head_dim=8, n_kv_heads=2, max_seq_len=64,
               device="cpu", dtype=torch.float32)
    assert cache.decode_live is True
    assert cache.compact_over == 12
    assert hasattr(cache, "compact_past_kv")


def test_snapkv_compact_past_kv_shared_positions_and_passthrough():
    cache = SnapKVCache(budget=8, observation_window=3,
                        n_kv_heads=1, head_dim=4,
                        device="cpu", dtype=torch.float32)
    cache.init(n_heads=1, head_dim=4, n_kv_heads=1, max_seq_len=64,
               device="cpu", dtype=torch.float32)
    T = 20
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
    assert out[0][0].shape[-2] == out[3][0].shape[-2] == 11
    assert torch.equal(out[0][0][0, 0, :, 0], out[3][0][0, 0, :, 0])
    assert (out[0][0][0, 0, 1:, 0] > out[0][0][0, 0, :-1, 0]).all()


def test_snapkv_activation_replay_prefers_observation_heavy_hitters():
    cache = SnapKVCache(budget=4, observation_window=2,
                        n_kv_heads=1, head_dim=4,
                        device="cpu", dtype=torch.float32)
    T = 10
    k = torch.randn(1, 1, T, 4)
    v = torch.randn_like(k)
    needle = 3

    def replay(positions):
        # Observation-window queries attend overwhelmingly to `needle`.
        attn = torch.full((1, 1, positions.numel(), T), 0.001)
        attn[:, :, :, needle] = 1.0
        return [attn / attn.sum(dim=-1, keepdim=True)]

    cache.set_activation_replays({0: replay}, T)
    out = cache.compact_past_kv([(k, v)])
    kept = cache.last_keep_positions.tolist()
    assert needle in kept
    assert kept[-2:] == [T - 2, T - 1]
    assert len(kept) == 6  # budget=4 scored tokens + observation_window=2
    assert cache.stage2_compactions == 1
    assert cache.info()["activation_replay_pending"] is False

    # Repeat compaction after one generated token. `_forge_positions` maps
    # compressed slots back to original prefill positions; cached exact
    # prefill importance must therefore still protect the needle instead of
    # treating slot indices as original token indices.
    first_keep = cache.last_keep_positions.clone()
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


def test_engine_prefill_wires_activation_replay_into_snapkv(monkeypatch):
    monkeypatch.setenv("FORGE_KV_LOOKAHEAD", "0")  # prefill-time replay
    from unittest.mock import MagicMock

    from forge.engine.forge_engine import ForgeEngine
    from forge.engine.kv_backend import build_kv_cache

    torch.manual_seed(17)
    model = _tiny_capture_model()
    tok = MagicMock()
    tok.eos_token_id = 0
    eng = ForgeEngine(model, tok, device="cpu")
    cache = build_kv_cache("snapkv", budget=6, observation_window=2)
    cache.init(n_heads=4, head_dim=32, n_kv_heads=2, max_seq_len=128,
               device="cpu", dtype=torch.float32)
    eng.kv_cache = cache

    ids = torch.randint(0, 256, (1, 20))
    _logits, past = eng._prefill(ids)
    assert past[2][0].shape[-2] <= 8
    assert cache.stage2_compactions == 1
    assert cache.info()["activation_replay_pending"] is False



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


def _snapkv_cold_cache(length=10):
    cache = SnapKVCache(budget=4, observation_window=2,
                        n_kv_heads=1, head_dim=4,
                        device="cpu", dtype=torch.float32)
    cache.init(n_heads=1, head_dim=4, n_kv_heads=1, max_seq_len=64,
               device="cpu", dtype=torch.float32)
    exact = torch.zeros(length)
    exact[0] = 8.0
    exact[4] = 10.0
    cache._prefill_importance = exact
    return cache


def test_snapkv_cold_recall_roundtrip_iso_budget_and_ordering(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 10
    cache = _snapkv_cold_cache(length)
    tap = _ColdPointerTap(6)       # first compaction points away from position 5
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    k, v = _positioned_kv(length)
    conv_state = {"conv": torch.zeros(2)}
    past = [(k, v), conv_state, (k.clone(), v.clone())]

    out1 = cache.compact_past_kv(past)
    assert torch.is_tensor(cache.last_keep_positions)   # no augmentation yet
    first_keep = cache.last_keep_positions.clone()
    assert out1[0][0].shape[-2] == cache.max_capacity
    assert 5 not in out1[0][0][0, 0, :, 0].tolist()
    assert 5 in cache._cold_store.positions.tolist()
    # The tier itself is host-resident and dtype-preserving.
    assert cache._cold_store.positions.device.type == "cpu"
    assert all(ck.device.type == "cpu" and cv.device.type == "cpu"
               for ck, cv in cache._cold_store.kv.values())
    assert all(ck.dtype == torch.float32 and cv.dtype == torch.float32
               for ck, cv in cache._cold_store.kv.values())
    assert cache.info()["cold_positions"] == length - cache.max_capacity

    # Simulate the engine's position re-stamping plus one generated token.
    next0 = _append_generated(out1[0], first_keep, length)
    next2 = _append_generated(out1[2], first_keep, length)
    tap.pointer = 4                # run 4..5: logical position 5 is cold
    out2 = cache.compact_past_kv([next0, conv_state, next2])

    assert out2[1] is conv_state
    assert out2[0][0].shape[-2] == cache.max_capacity   # iso-budget
    assert cache.last_keep_positions is None            # augmented compaction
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


def test_snapkv_cold_admission_without_tap_and_multi_group(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 10
    cache = _snapkv_cold_cache(length)
    k, v = _positioned_kv(length)
    out = cache.compact_past_kv([(k, v)])
    evicted = length - out[0][0].shape[-2]
    assert evicted > 0
    assert cache.info()["cold_positions"] == evicted
    assert cache.info()["recall_events"] == 0
    assert torch.is_tensor(cache.last_keep_positions)

    # Multiple sequence-length groups now keep the temporal channel:
    # compactions admit per-layer cold rows independently.
    multi = _snapkv_cold_cache(20)
    k20, v20 = _positioned_kv(20)
    k10, v10 = _positioned_kv(10)
    out_multi = multi.compact_past_kv([(k20, v20), (k10, v10)])
    assert out_multi[0][0].shape[-2] <= multi.max_capacity
    assert out_multi[1][0].shape[-2] <= multi.max_capacity
    assert multi.info()["cold_positions"] > 0
    assert multi._cold_store is not None


def test_snapkv_cold_env_disable_is_bit_identical(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 10
    k, v = _positioned_kv(length)

    # The first enabled compaction cannot recall yet (the tier starts empty),
    # so it is a strict baseline for the disabled legacy path. Admission is
    # post-selection and must not perturb either bits or keep indices.
    enabled = _snapkv_cold_cache(length)
    tap_enabled = _ColdPointerTap(6)
    enabled.set_query_tap(tap_enabled, max_run=4, threshold=0.05)
    out_enabled = enabled.compact_past_kv([(k.clone(), v.clone())])
    assert enabled.info()["cold_positions"] > 0

    monkeypatch.setenv("FORGE_KV_COLD", "0")
    disabled = _snapkv_cold_cache(length)
    tap_disabled = _ColdPointerTap(6)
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




def test_snapkv_cold_cap_blocks_admission_but_not_recall(monkeypatch):
    _cold_test_env(monkeypatch)
    monkeypatch.setenv("FORGE_KV_COLD_MB", "0")
    length = 10
    blocked = _snapkv_cold_cache(length)
    k, v = _positioned_kv(length)
    out = blocked.compact_past_kv([(k, v)])   # must not raise at the cap
    assert out[0][0].shape[-2] == blocked.max_capacity
    assert blocked.info()["cold_positions"] == 0

    # Positions admitted before the cap was tightened remain recallable:
    # the cap stops new admissions, not use of the existing full-fidelity tier.
    monkeypatch.setenv("FORGE_KV_COLD_MB", "1024")
    cache = _snapkv_cold_cache(length)
    tap = _ColdPointerTap(6)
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


def test_snapkv_clear_drops_cold_store_and_recall_finds_nothing(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 10
    cache = _snapkv_cold_cache(length)
    tap = _ColdPointerTap(6)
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
    exact[4] = 10.0
    cache._prefill_importance = exact
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    tap.pointer = 4
    nxt = _append_generated(out1[0], first_keep, length)
    cache.compact_past_kv([nxt])
    assert cache.info()["recall_events"] == 0
    assert torch.is_tensor(cache.last_keep_positions)


def test_snapkv_engine_metadata_after_recall(monkeypatch):
    """Engine logical-time re-stamping is independent of keep-index mapping."""
    _cold_test_env(monkeypatch)
    from forge.engine.engine_generation import _GenerationMixin

    length = 10
    cache = _snapkv_cold_cache(length)
    tap = _ColdPointerTap(6)
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    eng = _GenerationMixin.__new__(_GenerationMixin)
    eng.kv_cache = cache
    eng._log = lambda *args, **kwargs: None
    k, v = _positioned_kv(length)

    past = eng._maybe_compact_past_kv([(k, v)], force=True)
    first_pos = getattr(past[0][0], "_forge_positions", None)
    assert torch.is_tensor(first_pos)
    assert getattr(past[0][0], "_forge_logical_len", None) == length

    # Simulate the model's one-token functional-cache concatenation. The
    # augmented recall compaction must keep its own true position map while
    # the engine still re-stamps stream time unconditionally.
    k2 = torch.cat([past[0][0], torch.full_like(past[0][0][:, :, :1], float(length))], dim=2)
    v2 = torch.cat([past[0][1], torch.full_like(past[0][1][:, :, :1], float(length) + 1000.0)], dim=2)
    k2._forge_positions = torch.cat([first_pos, torch.tensor([length])])
    k2._forge_logical_len = length + 1
    tap.pointer = 4
    past2 = eng._maybe_compact_past_kv([(k2, v2)], force=True)

    assert cache.last_keep_positions is None
    pos2 = getattr(past2[0][0], "_forge_positions", None)
    assert torch.is_tensor(pos2)
    assert 5 in pos2.tolist()
    assert pos2.tolist() == sorted(pos2.tolist())
    assert getattr(past2[0][0], "_forge_logical_len", None) == length + 1
def _positioned_span(start, length):
    pos = torch.arange(start, start + length, dtype=torch.float32).view(1, 1, length, 1)
    k = pos.expand(1, 1, length, 4).contiguous()
    return k, k + 1000.0


def _snapkv_multi_inputs(cache):
    tap = _ColdPointerTap(-1)
    cache.set_query_tap(tap, max_run=4, threshold=0.05)
    ka, va = _positioned_span(0, 12)
    kb, vb = _positioned_span(4, 8)
    conv_state = {"conv": torch.zeros(2)}
    past = [(ka, va), (ka.clone(), va.clone()), conv_state, (kb, vb), None]
    return tap, past, conv_state


def _snapkv_append_all(out, indices, logical):
    appended = {}
    for idx in indices:
        positions = getattr(out[idx][0], "_forge_positions")
        assert torch.is_tensor(positions)
        appended[idx] = _append_generated(out[idx], positions, logical)
    return appended


def test_snapkv_multigroup_recall_independent_iso_budget_and_passthrough(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 12
    cache = _snapkv_cold_cache(length)
    exact = torch.zeros(length)
    for pos, score in [(0, 10.0), (4, 9.0), (5, 8.0), (7, 7.0), (8, 6.0)]:
        exact[pos] = score
    cache._prefill_importance = exact
    tap, past, conv_state = _snapkv_multi_inputs(cache)

    out1 = cache.compact_past_kv(past)
    assert out1[2] is conv_state and out1[4] is None
    assert out1[0][0].shape[-2] == cache.max_capacity
    assert out1[3][0].shape[-2] == cache.max_capacity
    pos_a = getattr(out1[0][0], "_forge_positions")
    pos_b = getattr(out1[3][0], "_forge_positions")
    assert torch.is_tensor(pos_a) and torch.is_tensor(pos_b)
    assert pos_a.tolist() != pos_b.tolist()
    assert 6 not in pos_a.tolist() and 6 not in pos_b.tolist()
    store = cache._cold_store
    assert store is not None
    assert all(6 in store._layer_positions[i].tolist() for i in (0, 1, 3))

    appended = _snapkv_append_all(out1, (0, 1, 3), length)
    tap.pointer = 5                    # run is capped to max_capacity//3 == 2: positions 5,6
    out2 = cache.compact_past_kv([
        appended[0], appended[1], conv_state, appended[3], None])

    assert out2[2] is conv_state and out2[4] is None
    assert cache.last_keep_positions is None
    assert cache.info()["recall_events"] == 2
    assert cache.info()["recalled_tokens"] == 2
    for idx in (0, 1, 3):
        assert out2[idx][0].shape[-2] == cache.max_capacity
        stamp = getattr(out2[idx][0], "_forge_positions")
        assert torch.is_tensor(stamp)
        assert stamp.tolist() == sorted(stamp.tolist())
        assert 6 in stamp.tolist()
        assert torch.allclose(out2[idx][0][0, 0, :, 0], stamp.float())
        hot = set(stamp.tolist())
        cold = set(store._layer_positions.get(idx, torch.empty(0, dtype=torch.long)).tolist())
        assert not (hot & cold)


def test_snapkv_multigroup_position_hot_in_b_recalls_only_group_a(monkeypatch):
    _cold_test_env(monkeypatch)
    length = 12
    cache = _snapkv_cold_cache(length)
    exact = torch.zeros(length)
    for pos, score in [(0, 10.0), (1, 9.0), (2, 8.0), (5, 7.0), (6, 5.0)]:
        exact[pos] = score
    cache._prefill_importance = exact
    tap, past, conv_state = _snapkv_multi_inputs(cache)

    out1 = cache.compact_past_kv(past)
    pos_a = getattr(out1[0][0], "_forge_positions")
    pos_b = getattr(out1[3][0], "_forge_positions")
    assert 6 not in pos_a.tolist()
    assert 6 in pos_b.tolist()
    store = cache._cold_store
    assert all(6 in store._layer_positions[i].tolist() for i in (0, 1))
    assert 6 not in store._layer_positions[3].tolist()

    appended = _snapkv_append_all(out1, (0, 1, 3), length)
    tap.pointer = 5
    out2 = cache.compact_past_kv([
        appended[0], appended[1], conv_state, appended[3], None])

    assert cache.info()["recall_events"] == 1
    assert cache.info()["recalled_tokens"] == 1
    assert 6 in getattr(out2[0][0], "_forge_positions").tolist()
    assert 6 in getattr(out2[3][0], "_forge_positions").tolist()
    assert all(6 not in store._layer_positions[i].tolist() for i in (0, 1))
    assert 6 not in store._layer_positions[3].tolist()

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

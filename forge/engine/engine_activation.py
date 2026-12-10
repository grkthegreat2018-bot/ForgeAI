"""Feature activation, quantization, and warmup mixin for ForgeEngine."""
import os
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

from .activation import ActivationConfig
from .airllm_streamer import AirLLMStreamer
from .decoding import build_decoding
from .engine_common import (  # noqa: F401
    _CKPT_CACHE_MAX,
    _DEFAULT_CPU_MEMORY_BYTES,
    _DEFAULT_EOS_TOKEN_IDS,
    _QWEN_TOKENIZER_PATH,
    _QWEN_VOCAB,
    _checkpoint_metadata_cache,
    _checkpoint_size_cache,
    _ckpt_cache_lock,
    _is_memory_model,
    _map_gguf_to_forge,
    _min_k_filter,
    _ScalingModelAdapter,
    _tokenizer_for_vocab,
    logger,
)
from .errors import ActivationError, ConfigurationError
from .feature_registry import _FEATURE_REGISTRY
from .innovations import (
    MRLAdaptiveContext,
    ProgressiveKV,
    QuaRotKV,
    V0WarmStart,
)
from .kv.cacheblend import CacheBlend
from .kv_backend import build_kv_cache
from .prefix_cache import (
    ChunkedPrefixCache,
    DiskResumeChunkedPrefixCache,
    LRUPrefixCache,
)
from .resource_policy import evaluate_resource_policy


class _ActivationMixin:
    def _detect_keystack_features(self):
        """Detect which KeyStack transforms are in the checkpoint.

        Degrades gracefully on I/O errors (missing/corrupt checkpoint):
        returns empty features + metadata instead of crashing.
        """
        features = []
        ckpt = Path(self.checkpoint_path) if self.checkpoint_path else None
        metadata = {}
        keys = set()
        if ckpt is None or not ckpt.exists():
            self._log("KeyStack feature detection skipped (no checkpoint)",
                      level="warn")
            self.keystack_features = features
            self._checkpoint_metadata = metadata
            return
        try:
            from safetensors import safe_open
            if ckpt.is_dir():
                shards = sorted(ckpt.glob("model-*.safetensors"))
                if shards:
                    with safe_open(str(shards[0]), framework="pt") as f:
                        keys = set(f.keys())
                        metadata = f.metadata() or {}
            else:
                with safe_open(str(ckpt), framework="pt") as f:
                    keys = set(f.keys())
                    metadata = f.metadata() or {}
        except (OSError, RuntimeError, ValueError, ImportError) as e:
            self._log(
                f"KeyStack feature detection failed: {e} — "
                f"continuing with empty features", level="warn")
            self.keystack_features = features
            self._checkpoint_metadata = metadata
            return

        if "value_residual_v0" in keys:
            features.append("value_residual")
        if "rotorquant_rotations" in keys:
            features.append("rotorquant")
        if "mtp_head.heads.0.weight" in keys:
            features.append("mtp")
        if "_airllm_streamable" in keys:
            features.append("airllm")
        is_bitnet_prequant = metadata.get("_bitnet_prequant") == "1"
        if is_bitnet_prequant:
            features.append("bitnet_prequant")
            self._log(f"Pre-quantized BitNet checkpoint detected "
                      f"(mode={metadata.get('_prequant_mode', 'int8')})")
        # QuaRot/MRL: the BitNet prequant pipeline always applies both; on
        # any other checkpoint require explicit evidence (metadata flag or
        # rotation/MRL tensors). Marking them unconditionally enabled
        # QuaRotKV rotation semantics on weights that were never rotated
        # (EC-098).
        if (is_bitnet_prequant or metadata.get("_quarot") == "1"
                or any("quarot" in k or "hadamard" in k for k in keys)):
            features.append("quarot")
        if (is_bitnet_prequant or metadata.get("_mrl") == "1"
                or any("mrl" in k for k in keys)):
            features.append("mrl")

        self.keystack_features = features
        self._checkpoint_metadata = metadata
        self._log(f"KeyStack features detected: {features}")

    # ── Activation ────────────────────────────────────────────────────────

    def activate_optimal(self, **overrides) -> None:
        """Activate with optimal settings for max VRAM efficiency + speed.

        Picks the best combination of strategies for the current hardware:
          - KV cache bookkeeping object (RotorQuant name kept for QuaRot
            wiring; dormant — decode KV is unquantized past_kv, A2)
          - torch.compile (1.3-2x decode speedup)
          - Fused QK-Norm+RoPE+Cache-Write (5-10% decode speedup)
          - Triton conv kernel (89% conv bottleneck cut)
          - Prefix cache (avoids re-computing repeated prefixes)
          - Chunked prefill (interleaves with decode for long prompts)

        For pre-quantized BitNet checkpoints, weights are already int8 —
        no quantize= needed (the model uses ternary GEMM natively).

        Mamba/SSM hybrids (e.g. ForgeLM V2 Jamba) are routed to a
        validated mamba-safe profile — no torch.compile, no KV-slicing
        caches that assume (k, v) tuple state.

        Args:
            **overrides: Override any activate() parameter.
        """
        config = ActivationConfig.optimal_for(self.config, **overrides)
        return self.activate_config(config)

    def activate(self, **kwargs) -> None:
        """Activate runtime strategies.

        All keyword arguments map directly to ``ActivationConfig`` fields.
        See ``ActivationConfig`` for the full parameter list and defaults.

        Common args:
            kv_cache: "standard", "paged", "rotorquant", "hadamard_int4", "compressed",
                      "streaming", "snapkv", "filler", "snapkv_4bit", "paged_eviction", "xquant",
                      "cpu_offload", "s4r", "hqe_kv", "hyquant",
                      "evo_sparse", "vegas", "hisparse", "capture",
                      "vtoken", "auto_context"
            decoding: "standard", "speculative", "ngram_speculative",
                      "external_draft_speculative", "medusa", "dspark", "eagle3",
                      "mtp_selfspec", "self_speculative_sparse", "specbound"
            quantize: None, "int8", "int4", "fp8", "w8a8", "nvfp4",
                      "forge_quant", "grinqh", "mixllm", "acbq", "quamba2",
                      "awq_fp4", "nanoquant", "btc", "ternary_ptq", "littlebit2"
            acceleration: None, "cuda_graph", "airllm_streaming", "megakernel", "flex_decoding"
            mrl_keep_ratio: if set (e.g. 0.75), truncate to that fraction of dims
            kv_bits: 4 or 8, for KV cache quantization
            use_compile: torch.compile the model for 1.3-2x decode speedup
            use_prefix_cache: cache KV for repeated prompt prefixes
            warmup: pre-run a dummy token to initialize CUDA kernels (avoids
                    first-generation slowdown). Like llama.cpp's graph reservation.

        For the full set of 50+ feature flags, see ``ActivationConfig``.
        """
        self._require_awake()
        config = ActivationConfig.from_kwargs(**kwargs)
        self.activate_config(config)

    def activate_config(self, config: ActivationConfig) -> None:
        """Activate runtime strategies from an ``ActivationConfig``.

        This is the primary activation path — ``activate()`` and
        ``activate_optimal()`` both delegate here.
        """
        self._require_awake()
        feature_flags = config.feature_flags

        # openset-llm serve-style resource policy: memory/context decides
        # whether speculation is safe and which default depth is available.
        # The effective (possibly degraded) decoding is what gets activated.
        self._resource_policy = None
        self._resource_spec_depth = None
        if feature_flags.get("use_resource_policy", False):
            current = getattr(getattr(self, "hotswap", None), "current", None)
            ctx = getattr(current, "max_context_tokens", None)
            policy = evaluate_resource_policy(
                device=self.device, kv_cache=config.kv_cache,
                decoding=config.decoding, context_tokens=ctx,
                kv_bits=config.kv_bits)
            self._resource_policy = policy.to_dict()
            self._resource_spec_depth = policy.spec_depth
            if policy.effective_decoding != config.decoding:
                config = replace(config, decoding=policy.effective_decoding)
                self._log("Resource policy: speculation disabled "
                          f"({policy.reason}); effective decoding=standard",
                          level="warn")
            else:
                self._log(f"Resource policy: {policy.reason}; "
                          f"spec_depth={policy.spec_depth}")

        self._activate_core_innovations(
            config.quantize, config.mrl_keep_ratio, config.kv_cache,
            config.kv_bits, feature_flags)
        self._activate_kv_cache(config.kv_cache, config.kv_cache_tokens,
                                kv_bits=config.kv_bits,
                                kv_v_bits=config.kv_v_bits)
        self._activate_decoding(config.decoding)
        self._activate_acceleration(config.acceleration, feature_flags)
        self._activate_compile_runtime(feature_flags)
        self._apply_feature_registry(feature_flags)
        self._finalize_activation(feature_flags)

        # Store activation parameters for level-2 wake re-activation.
        self._last_activation_params = config.to_dict()

    def resource_policy_report(self) -> dict:
        """Effective OpenSet memory/context policy from the last activation."""
        d = dict(getattr(self, "_resource_policy", None) or {"enabled": False})
        d["active_decoding"] = getattr(getattr(self, "decoding", None),
                                       "name", "standard")
        return d

    def _activate_core_innovations(self, quantize, mrl_keep_ratio, kv_cache,
                                   kv_bits, feature_flags):
        # 1. Quantization
        if quantize:
            # Save original weights before quantization modifies them in-place.
            # This allows restore when activate(quantize=None) is called later.
            if not hasattr(self, '_original_weights') or self._original_weights is None:
                self._save_original_weights()
            # Record the APPLIED mode — the fallback chain may land on a
            # lower-bit mode (or bf16) and self.quantize must not lie
            # about what is actually running (EC-031).
            self.quantize = self._apply_quantization(quantize)
        elif self.quantize is not None:
            # quantize=None but model was previously quantized → restore originals
            self._log(f"Restoring unquantized weights (was: {self.quantize})")
            self._restore_original_weights()
            self.quantize = None

        # 2. MRL adaptive context
        if mrl_keep_ratio and mrl_keep_ratio < 1.0:
            cfg = getattr(self.model, "config", None)
            d_model = getattr(cfg, "d_model", 1536)
            self.mrl_adapter = MRLAdaptiveContext(d_model, mrl_keep_ratio)
            self.mrl_adapter.apply_to_model(self.model)

        # 3. QuaRot-KV
        if "quarot" in self.keystack_features and kv_cache in ("hadamard_int4", "rotorquant"):
            self.quarot_kv = QuaRotKV(bits=kv_bits, has_quarot=True)
            self._log(f"QuaRot-KV active: V pre-rotated, "
                      f"K runtime-Hadamard, {kv_bits}-bit")

        # 4. V0 warm start
        if feature_flags["use_v0_warm"] and "value_residual" in self.keystack_features:
            self.v0_warm = V0WarmStart.from_checkpoint(self.checkpoint_path)
            if self.v0_warm:
                self._log(f"V0-WarmStart active: {self.v0_warm.info()}")
            else:
                self._log("V0-WarmStart: no V_0 found in checkpoint", level="warn")

        # 5. Progressive KV
        if feature_flags["use_progressive_kv"]:
            self.progressive_kv = ProgressiveKV(anchor_bits=8, residual_bits=8)
            self._log(f"ProgressiveKV active: {self.progressive_kv.info()}")

        # 6. R35: AVMP — Asymmetric virtual memory paging for hybrid models
        if feature_flags.get("use_avmp"):
            try:
                from forge.engine.memory.avmp import AVMPManager
                # Budget against FREE VRAM — weights are already resident, so
                # total_memory would oversubscribe the card (0 free → KV
                # forced to CPU offload).
                gpu_budget = 12 * 1024**3  # 12GB default
                if self.device.type == "cuda":
                    free_b, _ = torch.cuda.mem_get_info(0)
                    gpu_budget = int(free_b * 0.85)
                self.avmp = AVMPManager(gpu_budget_bytes=gpu_budget, kv_ratio=0.6)
                self._log(f"AVMP active: KV/SSM pools, "
                          f"{gpu_budget / (1024**3):.1f}GB GPU budget")
            except Exception as e:
                self._log(f"AVMP init failed: {e}", level="warn")

        # 7. R35: Virtual tensor pool for elastic GPU/CPU memory
        if feature_flags.get("use_virtual_tensor"):
            try:
                from forge.engine.memory.virtual_tensor import VirtualTensorPool
                budget = 10 * 1024**3  # 10GB default, leave room for weights
                if self.device.type == "cuda":
                    free_b, _ = torch.cuda.mem_get_info(0)
                    budget = int(free_b * 0.7)
                self.vtensor_pool = VirtualTensorPool(gpu_budget_bytes=budget)
                self._log(f"VirtualTensorPool active: {budget / (1024**3):.1f}GB budget")
            except Exception as e:
                self._log(f"VirtualTensorPool init failed: {e}", level="warn")

    # Fallback order for KV cache init failures (OOM, unsupported backend, etc.)
    _KV_FALLBACK_CHAIN = {
        "rotorquant": ["s4r", "hadamard_int4", "standard", "cpu_offload"],
        "hadamard_int4": ["s4r", "standard", "cpu_offload"],
        "paged": ["s4r", "standard", "cpu_offload"],
        "compressed": ["s4r", "standard", "cpu_offload"],
        "snapkv": ["s4r", "standard", "cpu_offload"],
        "filler": ["snapkv", "s4r", "standard", "cpu_offload"],
        "snapkv_4bit": ["s4r", "standard", "cpu_offload"],
        "paged_eviction": ["s4r", "standard", "cpu_offload"],
        "xquant": ["s4r", "standard", "cpu_offload"],
        "hqe_kv": ["s4r", "standard", "cpu_offload"],
        "spectral": ["s4r", "standard", "cpu_offload"],
        "residual_stream": ["s4r", "standard", "cpu_offload"],
        "hyquant": ["s4r", "hadamard_int4", "standard", "cpu_offload"],
        "evo_sparse": ["snapkv", "s4r", "standard", "cpu_offload"],
        "vegas": ["snapkv", "s4r", "standard", "cpu_offload"],
        "hisparse": ["cpu_offload", "s4r", "standard"],
        "capture": ["cpu_offload", "s4r", "standard"],
        "vtoken": ["paged_eviction", "snapkv", "standard", "cpu_offload"],
        "auto_context": ["s4r", "standard", "cpu_offload"],
        "beacon": ["s4r", "standard", "cpu_offload"],
        "flux": ["beacon", "s4r", "standard", "cpu_offload"],
        "anchor": ["s4r", "standard", "cpu_offload"],
        "metakv": ["s4r", "standard", "cpu_offload"],
        "kvsquared": ["snapkv", "beacon", "s4r", "standard", "cpu_offload"],
        "snapkv": ["beacon", "s4r", "standard", "cpu_offload"],
        "s4r": ["standard", "cpu_offload"],
        "standard": ["cpu_offload"],
        "cpu_offload": [],
        "streaming": [],
    }

    # Strategies that accept constructor kwargs for bit-width config.
    _KV_BIT_STRATEGIES = {"rotorquant", "hadamard_int4"}

    def _activate_kv_cache(self, kv_cache, kv_cache_tokens,
                           kv_bits: int = 4,
                           kv_v_bits: int | None = None):
        cfg = getattr(self.model, "config", None)
        n_heads = getattr(cfg, "n_heads", 12)
        n_kv = getattr(cfg, "n_kv_heads", 2) or n_heads
        head_dim = getattr(cfg, "head_dim", None) or (
            getattr(cfg, "d_model", 1536) // n_heads)
        max_seq = getattr(cfg, "max_seq_len", 4096)
        if kv_cache_tokens is not None and kv_cache_tokens < max_seq:
            self._log(f"KV cache limited to {kv_cache_tokens} tokens "
                      f"(was {max_seq})")
            max_seq = kv_cache_tokens

        # VRAM-aware cap: don't allocate KV cache larger than free VRAM allows
        if self.device.type == "cuda":
            try:
                from forge.runtime.vram_manager import VRAMManager
                n_layers = getattr(cfg, "n_layers", 16)
                dtype_bytes = self.dtype.itemsize if hasattr(self.dtype, 'itemsize') else 2
                # Settle the allocator before probing: activation can run
                # while loader staging / quant-repack blocks are still
                # cached (freed but not released to the driver), so
                # mem_get_info reads ~0 free and starves the cache at the
                # 64-token emergency floor.
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                vram_mgr = VRAMManager(safety_margin_gb=0.5)
                vram_max = vram_mgr.max_gen_tokens(
                    n_layers=n_layers, n_heads=n_kv,
                    head_dim=head_dim, dtype_bytes=dtype_bytes,
                    overhead_mb=256,
                )
                # Floor: a sub-1k cap is never useful (starves 640+ token
                # generations on a bogus near-zero probe). A genuinely tight
                # GPU still fails safely via the init fallback chain below.
                vram_max = max(vram_max, 1024)
                self._log(f"VRAM-aware KV cap: {vram_max} tokens "
                          f"(requested {max_seq})")
                if vram_max < max_seq:
                    max_seq = vram_max
            except Exception as e:
                self._log(f"VRAM-aware KV sizing skipped: {e}", level="warn")

        # Try the requested KV cache, then fall back through progressively
        # simpler caches on OOM or unsupported-backend errors.
        chain = [kv_cache] + self._KV_FALLBACK_CHAIN.get(kv_cache, ["standard"])
        last_error = None
        for try_cache in chain:
            try:
                # Build + init into a local first: self.kv_cache must never
                # reference a half-initialized cache (a concurrent stats()
                # read crashed on missing attributes during the swap).
                # kv_bits/kv_v_bits only reach strategies that consume
                # them — passing them to a fixed-width cache would fail
                # the try and wrongly report the strategy as broken.
                cache_kwargs = {}
                if try_cache in self._KV_BIT_STRATEGIES:
                    cache_kwargs = {"bits": kv_bits}
                    if try_cache == "rotorquant" and kv_v_bits is not None:
                        cache_kwargs["bits_v"] = kv_v_bits
                cache = build_kv_cache(try_cache, **cache_kwargs)
                cache.init(n_heads, head_dim, n_kv, max_seq,
                           str(self.device), self.dtype)
                self.kv_cache = cache
                # R50-4: filler eviction needs the tokenizer's filler id set.
                if try_cache == "filler" and hasattr(cache, "set_filler_ids"):
                    try:
                        from forge.engine.kv.filler_kv import filler_token_ids
                        cache.set_filler_ids(filler_token_ids(self.tokenizer))
                    except Exception as e:
                        self._log(f"Filler id set skipped: {e}", level="warn")
                # Track active KV bits for OOM-recovery fallback (s4r 4-bit, etc.)
                self._active_kv_bits = getattr(cache, "bits", 8)
                self._active_kv_cache_name = try_cache
                if try_cache != kv_cache:
                    self._log(
                        f"KV cache fallback: '{kv_cache}' failed, "
                        f"using '{try_cache}' instead", level="warn")
                self._log(f"KV cache: {cache.info()}")
                return
            except (torch.cuda.OutOfMemoryError, RuntimeError, ImportError,
                    ValueError) as e:
                last_error = e
                self._log(
                    f"KV cache '{try_cache}' init failed: {e}",
                    level="warn")
                self._clear_cuda_cache()
        # All fallbacks failed — this should be extremely rare
        raise ActivationError(
            f"All KV cache strategies failed (last: {last_error})",
            context={"requested": kv_cache, "tried": chain},
            suggestion="Try kv_cache='cpu_offload' or reduce max_seq_len.")

    # ── R65: SuffixMemory sidecar ──────────────────────────────────────

    def enable_suffix_memory(self, gate: float = 1.0,
                             orders=(4, 8, 16, 32, 64),
                             max_cells_per_order: int = 200_000,
                             order_weight: float = 0.7):
        """Attach a FluxLM-style exact-suffix memory to generation.

        Per-order rolling-suffix-hash → successor-count tables observe
        the full token stream (prompt + generated) and add an additive
        logit lift before sampling — verbatim recall of content the KV
        window already evicted.  Bounded host RAM (sparse rows +
        decay-halving cap), O(orders) write per token, one dense (V,)
        lift build per step (~µs).

        The companion to ``kv_cache="flux"``: the cache bounds attention
        context; this preserves recall of what fell out of the window.
        """
        from forge.model.ngram_mem import SuffixMemory
        vocab = getattr(getattr(self.model, "config", None),
                        "vocab_size", None)
        if vocab is None:
            vocab = getattr(self.tokenizer, "vocab_size", 0) or 0
        self._suffix_mem = SuffixMemory(
            int(vocab), orders=orders, gate=gate,
            order_weight=order_weight,
            max_cells_per_order=max_cells_per_order)
        self._log(f"SuffixMemory on: {self._suffix_mem.info()}")
        return self._suffix_mem

    def disable_suffix_memory(self):
        """Detach the suffix sidecar (context lift off; state dropped)."""
        self._suffix_mem = None

    def _suffix_mem_for(self, params):
        """Resolve the sidecar for one request: ``params.suffix_gate``
        overrides the engine-level gate (<=0 disables for the request)."""
        mem = getattr(self, "_suffix_mem", None)
        if mem is None:
            return None
        gate = getattr(params, "suffix_gate", None)
        if gate is not None:
            if gate <= 0:
                return None
            from forge.engine.engine_common import _SuffixMemView
            return _SuffixMemView(mem, float(gate))
        return mem

    def _activate_decoding(self, decoding):
        decode_kwargs = {}
        if decoding == "mtp_selfspec":
            decode_kwargs["k"] = int(getattr(self, "_resource_spec_depth", None) or 4)
            if hasattr(self.model, "mtp_head"):
                decode_kwargs["mtp_module"] = self.model.mtp_head
            else:
                self._log("mtp_selfspec requested but model has no "
                          "mtp_head — silently degrades to standard "
                          "decoding (no speedup)")
        elif decoding == "eagle3":
            if hasattr(self.model, "eagle_head"):
                decode_kwargs["eagle_head"] = self.model.eagle_head
            elif self.checkpoint_path:
                eagle_path = self.checkpoint_path.replace(
                    ".safetensors", ".eagle3.safetensors")
                if os.path.exists(eagle_path):
                    from forge.decoding.eagle import add_eagle3_to_model
                    head = add_eagle3_to_model(self.model)
                    from safetensors.torch import load_file
                    head.load_state_dict(load_file(eagle_path))
                    head = head.to(self.device)
                    decode_kwargs["eagle_head"] = head
                    self._log(f"EAGLE-3 head loaded from {eagle_path}")
            decode_kwargs.setdefault("draft_length", 4)
        elif decoding == "self_speculative_sparse":
            # R39-4: same model as draft+target with sparse attention.
            # Defaults: draft_len=4, sparse_k=64. Can be overridden via
            # engine.activate(decoding="self_speculative_sparse",
            #                  draft_len=8, sparse_k=128).
            decode_kwargs.setdefault("draft_len", 4)
            decode_kwargs.setdefault("sparse_k", 64)
        elif decoding == "uno":
            # R49-1: Uno diffusion-augmented block decoding (arXiv:2609.04010).
            # Lossless Psi-Spec verification; n-gram proposer by default.
            # Overrides: engine.activate(decoding="uno", block_size=8,
            #                            entropy_stop=0.1).
            decode_kwargs.setdefault("block_size", 4)
            decode_kwargs.setdefault("entropy_stop", None)
        elif decoding == "dola":
            # R50-2: DoLa self-contrastive decoding (ICLR 2024). Per-step
            # auto layer selection by default; pin with
            # engine.activate(decoding="dola", early_layer=7) or a custom
            # candidate list via early_candidates=[...].
            decode_kwargs.setdefault("early_layer", None)
            decode_kwargs.setdefault("early_candidates", None)
            decode_kwargs.setdefault("candidate_top_k", 64)
        elif decoding == "specbound":
            # R60-5: SpecBound adaptive bounded self-speculation — the same
            # model drafts via early-exit (layer_indices partial forward),
            # ONE full forward verifies.  Per-exit-layer acceptance EMA
            # picks the deepest confident exit; draft_len adapts in
            # [min_draft, max_draft].  Greedy output is bit-identical to
            # standard decode.  Overrides:
            # engine.activate(decoding="specbound", exit_layer=7,
            #                 draft_len=6, conf_threshold=0.7).
            decode_kwargs.setdefault("exit_layer", None)
            decode_kwargs.setdefault("exit_candidates", None)
            decode_kwargs.setdefault("conf_threshold", 0.6)
            decode_kwargs.setdefault("draft_len", 4)
            decode_kwargs.setdefault("min_draft", 2)
            decode_kwargs.setdefault("max_draft", 8)
            decode_kwargs.setdefault("ema_alpha", 0.3)
            # ReplaySSM is optional — SpecBound's own snapshot+replay
            # repair covers rollback correctness without it.
            decode_kwargs.setdefault(
                "replay_ssm_cache", getattr(self, "_replay_ssm", None))
        elif decoding == "suffix_draft":
            # Zero-VRAM speculative draft: the SuffixMemory sidecar is
            # the draft model — it proposes tokens from its exact-suffix
            # tables and the main model verifies them. Requires
            # enable_suffix_memory() first (the drafter IS the sidecar;
            # a per-request suffix_gate view doesn't affect it).
            mem = getattr(self, "_suffix_mem", None)
            if mem is None:
                raise ActivationError(
                    "decoding='suffix_draft' requires "
                    "engine.enable_suffix_memory() first — the sidecar "
                    "is the draft model")
            from forge.model.ngram_mem import SuffixDraftModel
            decode_kwargs["draft_model"] = SuffixDraftModel(mem)
            decode_kwargs.setdefault("draft_length", 4)
            # confidence_tau is NOT optional for this drafter: when the
            # suffix tables have no row for the tail, the shim's logits
            # are uniform and its argmax is garbage (token-0 spam that
            # the verifier burns a forward rejecting). The shim emits
            # the memory's real successor probability, so tau>0 ends
            # no-opinion rounds before they propose.
            decode_kwargs.setdefault("confidence_tau", 0.3)
            decoding = "external_draft_speculative"
        self.decoding = build_decoding(decoding, **decode_kwargs)
        self._log(f"Decoding: {self.decoding.name}")

    def _activate_acceleration(self, acceleration, feature_flags=None):
        if acceleration == "cuda_graph" and self.device.type == "cuda":
            # AUDIT A2: the legacy CudaGraphRunner captured a decode step
            # with NO past_kv and generation never invoked it — a placebo.
            # Redirect to the live static-KV bucketed graph system
            # (feature_registry._h_breakable_cuda_graph) instead of
            # silently keeping a runner nothing calls.
            if feature_flags is not None:
                feature_flags["use_breakable_cuda_graph"] = True
            self.acceleration = None
            self._graph_runner = None
            self._log("acceleration='cuda_graph' retired — redirected to "
                      "use_breakable_cuda_graph (live static-KV graphs)",
                      level="warn")
        elif acceleration == "megakernel" and self.device.type == "cuda":
            from forge.decoding.megakernel import CompiledMegakernelDecode
            self._megakernel = CompiledMegakernelDecode(
                self.model, device=str(self.device))
            try:
                self._megakernel.capture()
                self.acceleration = "megakernel"
                self._log("Megakernel decode: active (compiled + graph)")
            except Exception as e:
                self._log(f"Megakernel decode: failed ({e}), falling back",
                          level="warn")
                self._megakernel = None
                self.acceleration = None
        elif acceleration == "flex_decoding" and self.device.type == "cuda":
            from forge.engine.attention.flex_decoding import FlexDecodingWrapper
            self._flex_decoding = FlexDecodingWrapper()
            if self._flex_decoding.apply(self.model):
                self.acceleration = "flex_decoding"
            else:
                self._flex_decoding = None
                self.acceleration = None
        elif acceleration == "airllm_streaming":
            AirLLMStreamer.setup(self)
        else:
            self._graph_runner = None
            self.acceleration = None

    @staticmethod
    def _patch_inductor_utf8() -> None:
        """Windows inductor fix: ``codecache.write_atomic`` writes the
        generated wrapper source through ``Path.open`` with the locale
        default (cp1252) and crashes on non-ASCII chars in our docstrings
        (U+2192 arrows are all over forge/). Python source is UTF-8 by
        spec — replace the function with a UTF-8 equivalent (same
        tmp-file + os.replace atomicity, same signature)."""
        try:
            from torch._inductor import codecache as _cc
            if getattr(_cc, "_forge_utf8_patched", False):
                return
            import os
            import tempfile
            from pathlib import Path

            def _write_atomic_utf8(path_, content, make_dirs=False):
                path_ = Path(path_)
                if make_dirs:
                    path_.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(
                    dir=str(path_.parent), prefix=f".{path_.stem}_",
                    suffix=".tmp")
                try:
                    mode = "wb" if isinstance(content, bytes) else "w"
                    kw = {} if mode == "wb" else {"encoding": "utf-8"}
                    with os.fdopen(fd, mode, **kw) as f:
                        f.write(content)
                    os.replace(tmp, str(path_))
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise

            _cc.write_atomic = _write_atomic_utf8

            # Read side: ``_reload_python_module`` loads cached wrapper
            # source via plain ``open()`` (cp1252) and exec's into a
            # loader-less ModuleType that breaks triton's
            # inspect.getsourcelines. Bound in both modules that use it.
            import sys

            def _reload_utf8(key, path, set_sys_modules=True):
                # Stale cache entries written before the patch are
                # locale-encoded — re-encode to UTF-8 so the loader
                # (PEP 263) can read them.
                raw = Path(path).read_bytes()
                try:
                    raw.decode("utf-8")
                except UnicodeDecodeError:
                    import locale
                    Path(path).write_bytes(raw.decode(
                        locale.getpreferredencoding(False)).encode("utf-8"))
                # A real SourceFileLoader (not ModuleType+exec) — triton's
                # @jit inspects getsourcelines() at exec time, which needs
                # a proper loader + sys.modules entry.
                import importlib.util
                name = f"torch._inductor.runtime.compile_tasks.{key}"
                spec = importlib.util.spec_from_file_location(name, path)
                mod = importlib.util.module_from_spec(spec)
                mod.key = key
                if set_sys_modules:
                    sys.modules[name] = mod
                spec.loader.exec_module(mod)
                return mod

            _cc._reload_python_module = _reload_utf8
            from torch._inductor.runtime import compile_tasks as _ct
            _ct._reload_python_module = _reload_utf8
            _cc._forge_utf8_patched = True
        except Exception:
            pass

    def _activate_compile_runtime(self, feature_flags):
        # torch.compile
        if feature_flags["use_compile"] and self.device.type == "cuda":
            self._patch_inductor_utf8()
            try:
                # reduce-overhead MINUS cudagraph trees: the engine's decode
                # loops feed functional past_kv (outputs of run N) back as
                # inputs to run N+1, which cudagraph-trees' shared memory
                # pool rejects ('overwritten by a subsequent run'). Kernel
                # fusion — the bulk of the compile win — is unaffected; the
                # breakable-CUDA-graph system provides graph capture where
                # it can safely do so.
                self.model = torch.compile(
                    self.model, dynamic=True,
                    options={"triton.cudagraphs": False})
                self._log("torch.compile: active (reduce-overhead, no cudagraph trees)")
            except Exception as e:
                self._log(f"torch.compile: failed ({e})", level="warn")

        # Triton fused conv kernel
        if feature_flags["use_triton_conv"] and self.device.type == "cuda":
            try:
                from forge.decoding.triton_conv import patch_conv_layers
                patch_conv_layers(self.model)
            except Exception as e:
                self._log(f"Triton conv: failed ({e})", level="warn")

        # Prefix caching — bounded LRU by default; ChunkedPrefixCache
        # (LMCache-style rolling-hash, R&D14) when use_chunked_prefix_cache.
        # openset-llm ports add cost-aware eviction and sealed disk resume.
        if (feature_flags["use_prefix_cache"]
                or feature_flags.get("use_cost_aware_prefix_cache", False)
                or feature_flags.get("use_disk_prefix_cache", False)):
            use_chunked = (feature_flags.get("use_chunked_prefix_cache", False)
                           or feature_flags.get("use_cost_aware_prefix_cache", False)
                           or feature_flags.get("use_disk_prefix_cache", False))
            if use_chunked:
                eviction = ("cost" if feature_flags.get(
                    "use_cost_aware_prefix_cache", False) else "lru")
                if feature_flags.get("use_disk_prefix_cache", False):
                    model_dtype = getattr(self.model, "dtype", None)
                    if model_dtype is None:
                        try:
                            model_dtype = next(self.model.parameters()).dtype
                        except (StopIteration, AttributeError):
                            model_dtype = ""
                    fp = "|".join(str(x) for x in (
                        getattr(self, "checkpoint_path", ""),
                        getattr(getattr(self.model, "config", None), "name", ""),
                        model_dtype,
                        getattr(self, "quantize", ""),
                    ))
                    if not isinstance(self._prefix_cache, DiskResumeChunkedPrefixCache):
                        self._prefix_cache = DiskResumeChunkedPrefixCache(
                            max_entries=64, eviction=eviction,
                            env_fingerprint=fp, device=str(self.device))
                    self._log("Prefix caching: active (sealed disk resume, "
                              f"{eviction} eviction)")
                elif type(self._prefix_cache) is not ChunkedPrefixCache:
                    self._prefix_cache = ChunkedPrefixCache(
                        max_entries=64, eviction=eviction)
                    self._log("Prefix caching: active (ChunkedPrefixCache, "
                              f"256-token rolling hash, {eviction} eviction)")
                elif self._prefix_cache.eviction != eviction:
                    self._prefix_cache = ChunkedPrefixCache(
                        max_entries=64, eviction=eviction)
            else:
                if not isinstance(self._prefix_cache, LRUPrefixCache):
                    self._prefix_cache = LRUPrefixCache(max_entries=64)
                self._log("Prefix caching: active (LRU, max 64 entries)")
        else:
            self._prefix_cache = None

        # CacheBlend (R&D14): non-prefix KV reuse for RAG / tool-use.
        if feature_flags.get("use_cache_blend", False):
            if not isinstance(self._cache_blend, CacheBlend):
                self._cache_blend = CacheBlend()
            self._log("CacheBlend: active (non-prefix KV reuse)")
        else:
            self._cache_blend = None

        # Chunked prefill — named `_chunked_prefiller` (not
        # `_chunked_prefill`, which is the mixin method it would shadow).
        # `_prefill` dispatches long prompts through it (EC-108).
        self._chunked_prefiller = None
        if (feature_flags["use_chunked_prefill"]
                and not feature_flags["use_hybrid_prefill"]):
            from forge.engine.prefill import ChunkedPrefiller
            self._chunked_prefiller = ChunkedPrefiller(
                self.model, chunk_size=512, device=str(self.device))
            self._log("Chunked prefill: active (chunk_size=512)")

    def _apply_feature_registry(self, feature_flags):
        """Activate all registered inference features in a single pass.

        Iterates ``_FEATURE_REGISTRY`` (see ``feature_registry.py``) and
        invokes each enabled feature's handler.  Replaces the 11 per-category
        ``_activate_*`` methods (~500 lines) with one declarative loop.

        Each handler performs its own lazy import, instantiation, and
        ``.apply(model)`` call, then returns a status message (or ``None``).
        Exceptions are caught per-feature so one failure doesn't block the rest.
        """
        for spec in _FEATURE_REGISTRY:
            if not feature_flags.get(spec.flag, False):
                continue
            if spec.cuda_only and self.device.type != "cuda":
                continue
            try:
                message = spec.handler(self, feature_flags)
                if message:
                    self._log(message)
            except Exception as e:
                self._log(f"{spec.flag}: failed ({e})", level="warn")

    def _finalize_activation(self, feature_flags):
        # Warmup — pre-run a dummy token to initialize CUDA kernels
        if feature_flags["warmup"] and self.device.type == "cuda" and not self._needs_streaming:
            self._warmup()

        if self.device.type == "cuda":
            vram_free, vram_total = torch.cuda.mem_get_info(self.device)
            used_gb = (vram_total - vram_free) / 1e9
            free_gb = vram_free / 1e9
            self._log(f"VRAM: {used_gb:.2f} GB used, {free_gb:.2f} GB free",
                      level="profile")

    @torch.no_grad()
    def _warmup(self):
        """Pre-compile all CUDA kernels with dummy forward passes.

        The first real generation triggers JIT compilation of CUDA kernels,
        cuDNN algorithm selection, and memory pool initialization. This warmup
        runs a multi-token dummy pass through every layer type (conv + attention)
        with KV cache enabled, so all kernel variants are compiled upfront.

        This reduces the Layer 0 cold start from ~300ms (JIT compile) to ~1ms.
        """
        try:
            vocab_size = getattr(self.model, 'config', None)
            vocab_size = getattr(vocab_size, 'vocab_size', 65536) if vocab_size else 65536
            dummy = torch.randint(0, min(vocab_size, 32767), (1, 4),
                                  device=self.device, dtype=torch.long)
            # The use_cache forward fills live conv/SSM buffers with
            # garbage-token state — snapshot before and restore after so
            # live-state readers (gated probes, snapshots) never observe
            # the residue (EC-126).
            from forge.engine.decoding import _spec_restore_recurrent, _spec_snapshot_recurrent
            snap = _spec_snapshot_recurrent(self.model)
            with torch.inference_mode():
                self.model(dummy, use_cache=True)
            _spec_restore_recurrent(snap)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self._log("Warmup: all CUDA kernels pre-compiled "
                      "(conv + attn + KV cache)")
        except Exception as e:
            self._log(f"Warmup: skipped ({e})", level="warn")

    # Fallback order: if a quantization mode fails, try the next lower one.
    _QUANT_FALLBACK_CHAIN = {
        "nvfp4": ["w8a8", "fp8", "int8", "int4", None],
        "awq_fp4": ["nvfp4", "w8a8", "int8", "int4", None],
        "nanoquant": ["awq_fp4", "nvfp4", "int4", None],
        "btc": ["awq_fp4", "nvfp4", "int4", None],
        "littlebit2": ["nanoquant", "awq_fp4", "nvfp4", "int4", None],
        "ternary_ptq": ["awq_fp4", "int4", None],
        "forge_quant": ["nvfp4", "w8a8", "int8", "int4", None],
        "grinqh": ["forge_quant", "int4", None],
        "mixllm": ["forge_quant", "int8", "int4", None],
        "acbq": ["int4", None],
        "w8a8": ["fp8", "int8", "int4", None],
        "fp8": ["int8", "int4", None],
        "int8": ["int4", None],
        "int4": [None],
        # Quamba2: SSM-specific W4A8. Falls back to w8a8 (same bit-budget for
        # non-SSM layers) then the standard chain. If no SSM blocks are found,
        # quantize_model_quamba2 is a no-op (returns 0) and we fall through.
        "quamba2": ["w8a8", "fp8", "int8", "int4", None],
        None: [],
    }

    def _save_original_weights(self):
        """Snapshot model weights + linear modules to CPU RAM before quantization.

        Most quantizers REPLACE module objects (nn.Linear -> ForgeQuantLinear
        etc.), which restructures parameter names — a pure tensor-data snapshot
        cannot restore them. We therefore deep-copy every nn.Linear module
        (one at a time, straight to CPU, so transient GPU overhead is a single
        layer) and snapshot remaining parameters as plain tensors.
        ``activate(quantize=None)`` then swaps the original module objects back.
        """
        import copy as _copy
        self._original_weights = {}
        self._original_modules = {}
        linear_paths = []
        for name, mod in self.model.named_modules():
            if type(mod) is nn.Linear or isinstance(mod, nn.Linear):
                self._original_modules[name] = _copy.deepcopy(mod).cpu()
                linear_paths.append(name + ".")
        for name, param in self.model.named_parameters():
            # params owned by saved linear modules ride along with the module copy
            if any(name.startswith(p) for p in linear_paths):
                continue
            self._original_weights[name] = param.data.cpu().clone()
        self._log(f"Saved {len(self._original_modules)} linear modules + "
                  f"{len(self._original_weights)} loose weight tensors "
                  f"for quantization restore")

    def _restore_original_weights(self):
        """Restore original modules/weights saved by _save_original_weights.

        Swaps quantized replacement modules back to the original nn.Linear
        objects, then restores any remaining loose parameters. This is what
        makes ``activate(quantize=None)`` actually return the model to bf16
        execution rather than just copying tensor bytes into quantized modules.
        """
        if not hasattr(self, '_original_weights') or self._original_weights is None:
            self._log("No original weights snapshot to restore", level="warn")
            return
        device = next(self.model.parameters()).device
        n_swapped = 0
        with torch.no_grad():
            for path, cpu_mod in getattr(self, "_original_modules", {}).items():
                parent_path, _, attr = path.rpartition(".")
                try:
                    parent = (self.model.get_submodule(parent_path)
                              if parent_path else self.model)
                except AttributeError:
                    continue
                current = getattr(parent, attr, None)
                if current is None or type(current) is not type(cpu_mod):
                    setattr(parent, attr, cpu_mod.to(device))
                    n_swapped += 1
            restored = 0
            for name, param in self.model.named_parameters():
                if name in self._original_weights:
                    saved = self._original_weights[name]
                    param.data = saved.to(param.device, dtype=param.dtype)
                    restored += 1
        self._clear_cuda_cache()
        self._log(f"Restored {n_swapped} original modules + {restored} "
                  f"loose weight tensors from snapshot")

    def _apply_quantization(self, mode: str) -> str | None:
        """Apply weight-only quantization with automatic fallback.

        If the requested mode fails (unsupported hardware, OOM, ImportError),
        falls back through progressively lower-bit modes, finally to
        unquantized bf16. Never leaves the model in a broken state.

        Returns the EFFECTIVE applied mode (may differ from ``mode``
        after a fallback — callers must store the return value, not the
        request, in ``self.quantize``).
        """
        chain = [mode] + self._QUANT_FALLBACK_CHAIN.get(mode, [None])
        last_error = None
        for try_mode in chain:
            if try_mode is None:
                self._log(
                    f"Quantization '{mode}' failed; falling back to "
                    f"unquantized bf16 (no compression)",
                    level="warn")
                if last_error:
                    self._log(f"  Last error: {last_error}", level="warn")
                return None  # leave model unquantized
            try:
                self._apply_quantization_single(try_mode)
                # A mode that "succeeds" but quantizes nothing is a silent
                # degrade to bf16 — treat it as failure so the chain falls
                # through (e.g. quamba2 on a model with no SSM blocks).
                from forge.quant.protocol import is_quantized_linear
                n_q = sum(1 for m in self.model.modules()
                          if is_quantized_linear(m))
                if n_q == 0:
                    raise ValueError(
                        f"Quantization '{try_mode}' produced 0 quantized "
                        "linears")
                if try_mode != mode:
                    self._log(
                        f"Quantization fallback: '{mode}' failed, "
                        f"using '{try_mode}' instead — effective mode "
                        f"reported as '{try_mode}'", level="warn")
                return try_mode
            except (ImportError, RuntimeError, ValueError,
                    torch.cuda.OutOfMemoryError) as e:
                last_error = e
                self._log(
                    f"Quantization '{try_mode}' failed: {e}",
                    level="warn")
                self._clear_cuda_cache()
        # Should not reach here (chain always ends with None), but just in case:
        raise ConfigurationError(
            f"All quantization modes failed for '{mode}'",
            context={"mode": mode, "last_error": str(last_error)},
            suggestion="Try quantize=None to run unquantized.")

    def block_reconstruct(
        self,
        model_orig: nn.Module | None = None,
        calibration_data: torch.Tensor | None = None,
        n_iters: int = 50,
        lr: float = 0.05,
        mode: str = "progressive",
        kl_iters: int = 20,
        verbose: bool = True,
    ) -> dict[int, float]:
        """Run block-level reconstruction on the quantized model.

        Optimizes quantized layer parameters (scales + latent binary matrices
        via STE) to minimize block-level output error against the original
        model. This is the key technique from NanoQuant (ICML 2026) for
        improving extreme low-bit PTQ quality.

        Modes:
            - "progressive": sequential block reconstruction (default)
            - "standard": independent block reconstruction
            - "error_mitigation": sequential with error propagation mitigation
              (adjusts targets to account for accumulated quantization errors)
            - "kl_calib": progressive block recon + model-level KL calibration

        Args:
            model_orig: original unquantized model (for targets). If None,
                loads from the same checkpoint.
            calibration_data: (batch, seq_len) input_ids for calibration.
                If None, generates random tokens from the model's vocab.
            n_iters: optimization iterations per block
            lr: learning rate for scale optimization
            mode: reconstruction mode (see above)
            kl_iters: KL calibration iterations (only for "kl_calib" mode)
            verbose: print progress

        Returns:
            dict mapping block_idx → final loss

        Example:
            >>> engine = ForgeEngine.from_checkpoint("model.pt", quantize="nanoquant")
            >>> engine.block_reconstruct(n_iters=50, lr=0.05, mode="kl_calib")
        """
        self._require_awake()
        from forge.engine.quant.block_recon import BlockReconstructor

        # Get or load original model
        if model_orig is None:
            # Reload from checkpoint if available
            ckpt_path = getattr(self, 'checkpoint_path', None)
            cfg = getattr(self, 'config', None)
            if ckpt_path is not None and cfg is not None:
                from forge.model_loader import ModelLoader
                model_orig = ModelLoader.build_model_fast(
                    cfg, checkpoint_path=str(ckpt_path))
            else:
                self._log("block_reconstruct: no original model available "
                          "(need model_orig or checkpoint_path)", level="warn")
                return {}
        model_orig = model_orig.to(self.device).eval()

        # Generate calibration data if not provided
        if calibration_data is None:
            cfg = getattr(self.model, 'config', None)
            vocab_size = getattr(cfg, 'vocab_size', 32000) if cfg else 32000
            calibration_data = torch.randint(0, vocab_size, (4, 128),
                                             device=self.device)
        calibration_data = calibration_data.to(self.device)

        recon = BlockReconstructor(
            model_orig=model_orig,
            model_quant=self.model,
            calibration_data=calibration_data,
            device=str(self.device),
        )

        if mode == "progressive":
            results = recon.reconstruct_progressive(
                n_iters=n_iters, lr=lr, verbose=verbose)
        elif mode == "error_mitigation":
            results = recon.reconstruct_with_error_mitigation(
                n_iters=n_iters, lr=lr, verbose=verbose)
        elif mode == "kl_calib":
            results = recon.reconstruct_progressive(
                n_iters=n_iters, lr=lr, verbose=verbose)
            if kl_iters > 0:
                recon.calibrate_kl(n_iters=kl_iters, lr=lr * 0.1,
                                   verbose=verbose)
        else:
            results = recon.reconstruct(
                n_iters=n_iters, lr=lr, verbose=verbose)

        self._log(f"Block reconstruction complete: {len(results)} blocks, "
                  f"avg loss={sum(results.values())/max(len(results),1):.4f}")
        return results

    def _apply_quantization_single(self, mode: str):
        """Apply a single quantization mode (no fallback). Raises on failure."""
        if mode == "int8":
            from forge.quant.inference_quant import quantize_model_int8
            fast = torch.cuda.is_available()
            quantize_model_int8(self.model, fast=fast)
        elif mode == "int4":
            from forge.quant.inference_quant import quantize_model_int4
            quantize_model_int4(self.model, group_size=128)
        elif mode == "fp8":
            from forge.quant.fp8_infer import quantize_model_fp8
            quantize_model_fp8(self.model)
        elif mode == "w8a8":
            from forge.engine.quant.w8a8_quant import quantize_model_w8a8
            w8a8_mode = getattr(self.model, 'config', None)
            w8a8_mode = getattr(w8a8_mode, 'w8a8_mode', 'int8') if w8a8_mode else 'int8'
            quantize_model_w8a8(self.model, mode=w8a8_mode)
            self._log(f"W8A8 quantization: {w8a8_mode}")
        elif mode == "nvfp4":
            from forge.engine.quant.nvfp4_quant import quantize_model_nvfp4
            cfg = getattr(self.model, 'config', None)
            block_size = getattr(cfg, 'nvfp4_block_size', 32) if cfg else 32
            w4a8 = getattr(cfg, 'nvfp4_w4a8', False) if cfg else False
            quantize_model_nvfp4(self.model, block_size=block_size, w4a8=w4a8)
            self._log(f"NVFP4 quantization: active (Blackwell native FP4, "
                      f"block={block_size}, w4a8={w4a8})")
        elif mode == "forge_quant":
            from forge.engine.quant.forge_quant import quantize_model_forge_quant
            cfg = getattr(self.model, 'config', None)
            gs = getattr(cfg, 'forge_quant_group_size', 128) if cfg else 128
            sr = getattr(cfg, 'forge_quant_sparse_ratio', 0.10) if cfg else 0.10
            n_q = quantize_model_forge_quant(self.model, group_size=gs, sparse_ratio=sr)
            # Warm every layer's dequant cache NOW, before torch.compile /
            # CUDA-graph capture. ForgeQuantLinear.forward lazily mutates
            # _cached_weight (w[sparse_idx] += w_sparse); doing that inside a
            # captured graph window corrupts the cudagraph tree manager and
            # also forces dynamo recompiles (one per parameter shape).
            from forge.engine.quant.forge_quant import ForgeQuantLinear
            w_dtype = getattr(self.model, 'embed', None)
            w_dtype = (w_dtype.weight.dtype if w_dtype is not None
                       and hasattr(w_dtype, 'weight') else torch.bfloat16)
            with torch.no_grad():
                for mod in self.model.modules():
                    if isinstance(mod, ForgeQuantLinear):
                        mod._dequantize_weight(w_dtype, cache=True)
            self._log(f"ForgeQuant: {n_q} layers quantized (INT4 dense + 2-bit sparse, "
                      f"group={gs}, sparse_ratio={sr}). SM120-tuned.")
        elif mode == "grinqh":
            from forge.engine.quant.grinqh import quantize_model_grinqh
            cfg = getattr(self.model, 'config', None)
            gs = getattr(cfg, 'grinqh_group_size', 128) if cfg else 128
            target_bits = getattr(cfg, 'grinqh_target_bits', 2.5) if cfg else 2.5
            n_q = quantize_model_grinqh(model=self.model, group_size=gs,
                                        target_effective_bits=target_bits)
            self._log(f"GRINQH: {n_q} layers quantized (effective {target_bits}-bit, "
                      f"group={gs})")
        elif mode == "mixllm":
            from forge.engine.quant.mixllm import quantize_model_mixllm
            cfg = getattr(self.model, 'config', None)
            gs = getattr(cfg, 'mixllm_group_size', 128) if cfg else 128
            hf = getattr(cfg, 'mixllm_high_fraction', 0.10) if cfg else 0.10
            n_q = quantize_model_mixllm(self.model, group_size=gs, high_fraction=hf)
            self._log(f"MixLLM: {n_q} layers quantized (global mixed-precision, "
                      f"high_fraction={hf})")
        elif mode == "acbq":
            from forge.engine.quant.acbq import quantize_model_acbq
            cfg = getattr(self.model, 'config', None)
            gs = getattr(cfg, 'acbq_group_size', 128) if cfg else 128
            attn_bits = getattr(cfg, 'acbq_attn_bits', 4) if cfg else 4
            ffn_bits = getattr(cfg, 'acbq_ffn_bits', 4) if cfg else 4
            n_q = quantize_model_acbq(self.model, group_size=gs,
                                      attn_bits=attn_bits, ffn_bits=ffn_bits)
            self._log(f"ACBQ: {n_q} layers quantized (adaptive cross-block, "
                      f"attn={attn_bits}bit, ffn={ffn_bits}bit)")
        elif mode == "quamba2":
            from forge.quant.quamba2 import quantize_model_quamba2
            cfg = getattr(self.model, "config", None)
            gs = getattr(cfg, "quamba2_group_size", 128) if cfg else 128
            alpha = getattr(cfg, "quamba2_smoothquant_alpha", 0.5) if cfg else 0.5
            n_q = quantize_model_quamba2(self.model, group_size=gs,
                                         smoothquant_alpha=alpha)
            self._log(f"Quamba2: {n_q} SSM blocks quantized (W4A8, "
                      f"group={gs}, smoothquant_alpha={alpha}). "
                      f"SSM core (A_log, dt, scan) kept in FP16.")
        elif mode == "awq_fp4":
            from forge.engine.quant.novel_quant_r46 import (
                collect_activations as _collect_acts_r46,
            )
            from forge.engine.quant.novel_quant_r46 import (
                quantize_model_awq_fp4,
            )
            # AWQ-FP4 needs calibration data — use a short forward pass
            cfg = getattr(self.model, "config", None)
            block_size = getattr(cfg, "nvfp4_block_size", 32) if cfg else 32
            # Generate calibration input from model's vocab
            vocab_size = getattr(cfg, "vocab_size", 32000) if cfg else 32000
            calib_ids = torch.randint(0, vocab_size, (4, 128))
            self._log("AWQ-FP4: collecting calibration activations...")
            acts = _collect_acts_r46(self.model, calib_ids.to(self.device),
                                     n_samples=128, device=str(self.device))
            n_q = quantize_model_awq_fp4(self.model, acts, block_size=block_size,
                                         verbose=True)
            self._log(f"AWQ-FP4: {n_q} layers quantized (activation-aware FP4, "
                      f"block={block_size}). Best quality FP4 in R&D rounds.")
        elif mode == "nanoquant":
            from forge.engine.quant.novel_quant_r48 import quantize_model_nanoquant
            cfg = getattr(self.model, "config", None)
            rank = getattr(cfg, "nanoquant_rank", 128) if cfg else 128
            n_q = quantize_model_nanoquant(self.model, rank=rank,
                                           admm_iters=50, verbose=True)
            self._log(f"NanoQuant: {n_q} layers quantized (low-rank binary, "
                      f"rank={rank}). Sub-1-bit extreme compression.")
        elif mode == "btc":
            from forge.engine.quant.novel_quant_r48 import quantize_model_btc
            cfg = getattr(self.model, "config", None)
            K = getattr(cfg, "btc_codebook_size", 256) if cfg else 256
            n_q = quantize_model_btc(self.model, codebook_size=K,
                                     use_rotation=True, verbose=True)
            self._log(f"BTC-LLM: {n_q} layers quantized (binary codebook, "
                      f"K={K}). Sub-1-bit via pattern clustering.")
        elif mode == "littlebit2":
            from forge.engine.quant.littlebit2 import (
                load_littlebit2_state, quantize_model_littlebit2,
                save_littlebit2_state)
            cfg = getattr(self.model, "config", None)
            eff = getattr(cfg, "littlebit2_eff_bit", 1.0) if cfg else 1.0
            sdim = getattr(cfg, "littlebit2_split_dim", None) if cfg else None
            res = getattr(cfg, "littlebit2_residual", False) if cfg else False
            itq = getattr(cfg, "littlebit2_use_itq", True) if cfg else True
            iters = getattr(cfg, "littlebit2_iters", 50) if cfg else 50
            kvr = getattr(cfg, "littlebit2_kv_ratio", None) if cfg else None
            # Sidecar cache: conversion is ~7min of SVD+ITQ on a 3B; keyed
            # to the checkpoint file so promoted candidates get their own.
            _ck = getattr(self, "checkpoint_path", None)
            _sidecar = (f"{_ck}.lb2_e{eff:g}_r{int(res)}"
                        f"_i{int(itq)}.safetensors") if _ck else None
            if _sidecar and os.path.exists(_sidecar):
                n_q = load_littlebit2_state(self.model, _sidecar)
                self._log(f"LittleBit-2: {n_q} factorized layers loaded "
                          f"from sidecar (skipped SVD+ITQ)")
            else:
                n_q = quantize_model_littlebit2(
                    self.model, split_dim=sdim, eff_bit=eff, residual=res,
                    use_itq=itq, itq_n_iter=iters, kv_ratio=kvr,
                    verbose=True)
                if _sidecar:
                    try:
                        save_littlebit2_state(self.model, _sidecar)
                    except Exception as _se:
                        self._log(f"LittleBit-2 sidecar save failed: {_se}")
            self._log(f"LittleBit-2: {n_q} layers quantized (latent binary "
                      f"factors, eff_bit={eff}, residual={res}, itq={itq}). "
                      "Sub-1-bit via Dual-SVID + Joint-ITQ. QAT-ready; PTQ "
                      "quality at <1 BPW is limited without finetuning.")
            # Freeze factors for inference: snaps latents to +/-1 in the
            # model's compute dtype (halves the fp32-factor footprint and
            # kills a per-step int8->bf16 materialization on every layer).
            from forge.engine.quant.littlebit2 import LittleBitLinear
            _emb = getattr(getattr(self.model, "embed", None), "weight",
                           None)
            _dt = _emb.dtype if _emb is not None else torch.bfloat16
            for _m in self.model.modules():
                if isinstance(_m, LittleBitLinear):
                    _m.freeze_binarized(dtype=_dt)
        elif mode == "ternary_ptq":
            from forge.engine.quant.novel_quant_r48 import (
                quantize_model_ternary_ptq,
            )
            cfg = getattr(self.model, "config", None)
            vocab_size = getattr(cfg, "vocab_size", 32000) if cfg else 32000
            calib_ids = torch.randint(0, vocab_size, (4, 128))
            # R46's collector is the calibration source (the r48 call used
            # to run an identical pass first, then get overwritten —
            # a full wasted calibration forward).
            from forge.engine.quant.novel_quant_r46 import collect_activations as _ca46
            acts = _ca46(self.model, calib_ids.to(self.device),
                         n_samples=128, device=str(self.device))
            n_q = quantize_model_ternary_ptq(self.model, activations=acts,
                                             refine_iters=20, verbose=True)
            self._log(f"TernaryPTQ: {n_q} layers quantized (1.58-bit ternary, "
                      f"Hessian-refined scales). BitNet-style PTQ.")
        else:
            raise ConfigurationError(
                f"Unknown quantization mode: {mode}",
                context={"mode": mode},
                suggestion="Use one of: int8, int4, fp8, w8a8, nvfp4, "
                           "forge_quant, grinqh, mixllm, acbq, quamba2, "
                           "awq_fp4, nanoquant, btc, ternary_ptq")

    # ── Generation ────────────────────────────────────────────────────────

    _LOW_VRAM_THRESHOLD_BYTES = 500 * 1024 * 1024  # 500 MB

    def _check_vram_and_offload_if_needed(self):
        """Proactively check free VRAM and switch to CPU offload KV if low.

        If free VRAM drops below 500 MB, switches the KV cache strategy to
        ``cpu_offload`` before an OOM can occur. This avoids the expensive
        OOM recovery path (which retries the entire generation).
        """
        if self.device.type != "cuda":
            return
        # Memory models (FluxLM) have no KV cache — nothing to offload
        if _is_memory_model(self.model):
            return
        try:
            free, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return
        if free < self._LOW_VRAM_THRESHOLD_BYTES:
            # The old code swapped kv_cache to 'cpu_offload' — a backend
            # the decode path never calls, so the "rescue" was a placebo.
            # What actually bounds KV VRAM:
            #   1. the live compaction watermark — shrinking it makes
            #      _maybe_compact_past_kv evict aggressively per step;
            #   2. the context budget for FUTURE prompts (hotswap cap).
            cache = getattr(self, "kv_cache", None)
            if cache is not None and getattr(cache, "compact_over", None):
                wm = max(512, int(cache.compact_over) // 4)
                cache.compact_over = wm
                self._log(
                    f"Low VRAM ({free / 1e9:.2f} GB free) — shrank KV "
                    f"compaction watermark to {wm} tokens; decode-loop "
                    "eviction now runs aggressively", level="warn")
                self._clear_cuda_cache()
            else:
                self.hotswap.set_context_limit(4096)
                kv_info = cache.info() if cache else {}
                kv_type = kv_info.get("type", kv_info.get("name", "none"))
                self._log(
                    f"Low VRAM ({free / 1e9:.2f} GB free) — capped "
                    f"context at 4096 tokens for future requests; "
                    f"kv_cache '{kv_type}' has no live compaction hook, "
                    "so an in-flight long generation can still OOM. "
                    "For a hard bound use an evicting cache "
                    "(streaming/beacon/anchor)", level="warn")
                self._clear_cuda_cache()



"""Generation, batching, tool-calling, streaming, and logprobs mixin for ForgeEngine."""
import dataclasses
import json
import os
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from forge.engine.forge_engine import ForgeEngine

from forge.model_loader import unpack_output_with_kv

from .airllm_streamer import AirLLMStreamer
from .lookahead_decode import lookahead_config, lookahead_generate
from .cascade import ModelCascade
from .crash_recovery import _CHECKPOINT_INTERVAL as _RECOVERY_CKPT_EVERY
from .engine_common import (  # noqa: F401
    _CKPT_CACHE_MAX,
    _DEFAULT_CPU_MEMORY_BYTES,
    _DEFAULT_EOS_TOKEN_IDS,
    _QWEN_TOKENIZER_PATH,
    _QWEN_VOCAB,
    SamplingParams,
    _apply_dry,
    _checkpoint_metadata_cache,
    _checkpoint_size_cache,
    _ckpt_cache_lock,
    _dry_penalties,
    _hash_multinomial,
    _is_memory_model,
    _map_gguf_to_forge,
    _min_k_filter,
    _ScalingModelAdapter,
    _StopMatcher,
    _repeat_cycle_period,
    _tokenizer_for_vocab,
    _truncate_at_stop,
    logger,
)
from .errors import ConfigurationError, GenerationOOMError
from .kv.cacheblend import CacheBlend
from .prefix_cache import (
    cache_prompt_prefix as _cache_prompt_prefix,
)
from .prefix_cache import (
    generate_from_prefix_cache as _generate_from_prefix_cache,
)
from .decoding import (
    _MUTABLE_RECURRENT_ATTRS,
    _defer_restore_recurrent,
    _spec_snapshot_recurrent,
    _spec_state_holders,
)
from .test_time_scaling import (
    BeamSearch,
    FirstFinishSearch,
    MCTSDecoder,
)

# R60: decode-step throttle for the live KV-compaction bridge
# (_maybe_compact_past_kv).  Strategies exposing compact_past_kv
# (beacon/anchor/metakv) run when an attention-layer entry grows past
# the strategy's compact_over watermark, or at least once every N
# decode steps so EMA-style statistics stay fresh.
_KV_COMPACT_EVERY = 32

# Default copy-pointer prefetch run for FORGE_KV_POINTER (see kv2_kv
# pointer_prefetch_scores). Sweep-tunable — keep one source of truth.
_KV_POINTER_DEFAULT_RUN = 32


class _GenerationMixin:

    # ---------------- controller-head routing (memory models) --------

    def attach_head(self, head) -> None:
        """Attach a zero-gradient controller head (KnobHead) to a
        FluxLM model.  Afterwards every prediction — generate, eval,
        teach probes — routes through ``head.remix(lg, cap)``: the head
        re-mixes the channel distributions read off the weight tables,
        keyed by (dominant channel, confidence) pattern cells.

        The head holds counting tables only (knobs layer): inspectable
        via ``head.report()``, removable via ``head.remove_pattern``,
        checkpointable, and persisted inside .flux snapshots."""
        if not _is_memory_model(self.model):
            raise TypeError("attach_head requires a memory model "
                            "(FluxLM) — KV-cache models have no channel "
                            "evidence surface")
        self.model.attach_head(head)

    def detach_head(self) -> None:
        if _is_memory_model(self.model):
            self.model.detach_head()

    def head_report(self) -> str:
        head = getattr(self.model, "_head", None)
        return head.report() if head is not None else "(no head)"

    # ---------------- cooperative cancellation (Phase 6b) ---------------

    def request_cancel(self):
        """Signal the in-flight generation to stop at the next token.

        Cooperative: the decode loops check ``self._gen_cancel`` per
        iteration and break out with their partial output — no model or
        KV-cache state is corrupted, and the flag is cleared at the start
        of the next ``generate``/``generate_raw``/``generate_stream``
        call.  Cheap and idempotent; safe to call from any thread.
        """
        self._gen_cancel = True

    def cancel_generation(self):
        """Alias for :meth:`request_cancel` (server abort contract)."""
        self.request_cancel()

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 100,
                 temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int = 80, repetition_penalty: float = 1.05,
                 finish_sentence: bool = True,
                 context_limit: int | None = None,
                 skip_special_tokens: bool = True,
                 min_p: float = 0.0, min_k: float = 0.0,
                 dry_multiplier: float = 0.0, dry_base: float = 1.75,
                 dry_allowed_length: int = 2, dry_penalty_last_n: int = 512,
                 json_schema: dict | None = None,
                 logits_processor=None,
                 stop: list[str] | None = None,
                 logprobs: int | None = None,
                 prompt_logprobs: int | None = None,
                 return_logprobs: bool = False,
                 learn: bool | None = None,
                 mem_bias: float | None = None,
                 suffix_gate: float | None = None,
                 seed: int | None = None,
                 loop_detect: bool = True) -> str | dict:
        """Generate text from a prompt using active strategies.

        Args:
            top_k: LFM2.5-recommended top-k sampling (only applied when
                temperature > 0; ignored for greedy decoding).
            repetition_penalty: LFM2.5-recommended repetition penalty (only
                applied when temperature > 0; ignored for greedy decoding).
            finish_sentence: If True, when max_new_tokens is hit mid-sentence,
                continue generating up to 32 extra tokens to reach a natural
                stopping point (period, newline, code block close, EOS).
            context_limit: Override max context tokens for this request only.
                If None, uses the hotswap current setting. Set to a large
                number (e.g. 1_000_000) for infinite context with eviction.
            skip_special_tokens: If True (default), strips special tokens from
                output. Set to False for tool-call parsing (preserves
                <|tool_call_start|>/<|tool_call_end|> markers).
            min_p: Min-p sampling threshold (0 = disabled). Filters tokens
                below min_p * max_prob. Temperature-invariant.
            min_k: Min-k semantic-cliff sampling sensitivity (0 = disabled).
                Detects sharp logit transitions for dynamic truncation.
                Temperature-invariant (ACL 2026).
            dry_multiplier: DRY n-gram repetition penalty (0 = disabled,
                llama.cpp ``dry_multiplier``). Penalizes tokens that would
                continue a repeated suffix longer than
                ``dry_allowed_length``; penalty grows as
                ``dry_base ** excess``. Scans prompt + generated context
                over the trailing ``dry_penalty_last_n`` tokens.
            json_schema: Optional JSON schema dict for constrained decoding.
                When provided, an XGrammarConstrainer is built and used as a
                logits processor to mask tokens that would produce
                schema-invalid JSON. Bypasses prefix cache / CacheBlend /
                AirLLM paths (constrained decoding needs per-step masking).
            logits_processor: optional callback ``(logits, token_ids) -> logits``
                applied per decode step BEFORE top-k/temperature — same seam
                ``generate_stream`` exposes (server-side penalties/logit_bias
                on the non-stream path).  Like ``json_schema`` it routes the
                decode through the per-step ``_decode_tokens`` loop and
                bypasses prefix cache / CacheBlend / AirLLM.  ``json_schema``
                takes precedence when both are given.
            learn: memory-model gate (FluxLM only). ``False`` runs the whole
                call observe-only — no prompt ingestion, no decode-time
                writes, no journal entries — so held-out evaluation cannot
                contaminate live memory.  ``None``/``True`` keeps the
                default live-learning behavior.  Ignored by KV-cache models.
            mem_bias: recall<->generation dial (FluxLM only). Scales the
                gcell/gsyn lift weights for this call — <1 leans on
                verbatim recall, >1 leans on generalized generation.
                ``None`` keeps the model default. Ignored by KV-cache models.
            suffix_gate: per-request override for the SuffixMemory sidecar
                (``enable_suffix_memory``).  ``None`` = engine default,
                <=0 disables the lift for this call, >0 scales it.
        """
        params = SamplingParams(
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty, min_p=min_p,
            min_k=min_k, dry_multiplier=dry_multiplier, dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n, stop=stop,
            skip_special_tokens=skip_special_tokens, learn=learn,
            mem_bias=mem_bias, suffix_gate=suffix_gate, seed=seed,
            loop_detect=loop_detect)
        with self._gen_lock:
            # Memory-model request overrides.  learn=False and mem_bias
            # must compose: the old two-if layout applied only the FIRST
            # set flag (early return skipped the other), so
            # learn=False + mem_bias silently dropped the bias.
            saved = None
            if _is_memory_model(self.model):
                saved = {}
                if params.learn is False:
                    saved["learning"] = self.model.learning
                    self.model.learning = False
                if params.mem_bias is not None:
                    saved["gen_bias"] = self.model._gen_bias
                    self.model._gen_bias = float(params.mem_bias)
            self._gen_cancel = False  # new call clears a stale abort flag
            try:
                return self._generate_with_oom_recovery(
                    self._generate_impl, prompt, params,
                    finish_sentence, context_limit,
                    json_schema=json_schema,
                    logits_processor=logits_processor,
                    logprobs=logprobs,
                    prompt_logprobs=prompt_logprobs,
                    return_logprobs=return_logprobs)
            finally:
                if saved is not None:
                    if "learning" in saved:
                        self.model.learning = saved["learning"]
                    if "gen_bias" in saved:
                        self.model._gen_bias = saved["gen_bias"]

    def _generate_impl(self, prompt, params: SamplingParams,
                       finish_sentence, context_limit,
                       json_schema: dict | None = None,
                       logits_processor=None,
                       logprobs: int | None = None,
                       prompt_logprobs: int | None = None,
                       return_logprobs: bool = False) -> str | dict:
        """Internal generate implementation (no OOM wrapper)."""
        self._require_awake()
        self._validate_generation_params(prompt, params)
        self._check_vram_and_offload_if_needed()

        # Clear per-request decode captures — a strategy that never sets
        # these must not pair this request's prompt with the previous
        # request's KV/logits (stale-state corruption on cache miss).
        if self.model is not None:
            self.model._forge_last_kv = None
            self.model._forge_last_logits = None
            self.model._forge_prefill_kv = None

        # Apply pending hot-swap changes before generation
        self.hotswap.apply_pending()

        # Library lorebook injection: augment prompt with relevant entries
        if self._library_enabled and self.library is not None:
            prompt = self.library.inject(
                prompt, max_tokens=self._library_injection_budget)

        # Per-request context limit override.  context_limit <= 0 is an
        # explicit "no cap" (the old `or` silently turned it into the
        # hotswap default); only None falls back to the default.
        if context_limit is None:
            ctx_limit = self._effective_prompt_cap(1)
        elif context_limit <= 0:
            ctx_limit = None
        else:
            ctx_limit = min(context_limit, self._effective_prompt_cap(1))

        _t0 = time.perf_counter()
        # Models with unbounded_context (e.g. FluxLM) never truncate —
        # the context sketch has no maximum length by construction.
        unbounded = getattr(self.model, "unbounded_context", False)
        ids = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=not unbounded,
            max_length=None if unbounded else ctx_limit,
            add_special_tokens=True,  # BOS <|startoftext|> — required for sane raw prompts
        ).input_ids.to(self.device)

        # Logprobs capture: record raw (pre-sampling) logits per decode
        # step via step_observer — avoids the old second full generation
        # pass, and on memory models (FluxLM) avoids re-ingesting the
        # sequence into live memory (which silently double-counted every
        # token and appended duplicate journal entries).
        lp_steps: list[dict] = []
        lp_observer = None
        if logprobs is not None and logprobs > 0:
            def lp_observer(lg, tid):
                lp = torch.log_softmax(lg[0].float(), dim=-1)
                n = min(logprobs, lp.shape[-1])
                tv, ti = lp.topk(n)
                lp_steps.append({
                    "token_id": tid, "token_lp": float(lp[tid]),
                    "top_ids": ti.tolist(), "top_vals": tv.tolist()})

        # Per-step decode paths: constrained decoding (json_schema),
        # caller logits_processors, logprobs capture and LoopThink share
        # the _decode_tokens loop — the schema/processor masks per step, the
        # observer records raw logits per step.  All bypass prefix
        # cache / CacheBlend / AirLLM (those fast paths can't run
        # per-step processors or observers).
        if (json_schema is not None or lp_observer is not None
                or logits_processor is not None
                or self._loopthink_config() is not None):
            processor = (self._build_xgrammar_processor(json_schema)
                         if json_schema is not None else logits_processor)
            eos_set = self._eos_token_ids()
            generated_ids: list[int] = []
            logits, past_kv = self._prefill(ids)
            gen_tokens = []
            for next_token, _stop, is_eos in self._decode_tokens(
                logits, past_kv, params, eos_set, generated_ids, processor,
                context_ids=ids[0].tolist(), step_observer=lp_observer,
            ):
                # Drop EOS (StandardDecoding parity) but keep stop-string
                # tokens — post-hoc truncation needs the full stop text.
                if not is_eos:
                    gen_tokens.append(next_token)
            if gen_tokens:
                output_ids = torch.cat([ids] + [
                    t.unsqueeze(0) if t.dim() == 1 else t for t in gen_tokens
                ], dim=1)
            else:
                output_ids = ids
        else:
            # CacheBlend (R&D14): non-prefix KV reuse for RAG / tool-use.
            # Attempted before prefix caching; on a productive blend it
            # assembles a KV buffer from pre-computed chunks and decodes the
            # suffix, skipping most of the prefill.  Falls through to the
            # prefix-cache / standard path on a miss (zero overhead).
            output_ids = None
            if (self._cache_blend is not None
                    and self.acceleration != "airllm_streaming"):
                blend_result = self._cache_blend.blend_prefill(self, ids)
                if blend_result is not None:
                    blend_kv, covered_len = blend_result
                    suffix = ids[:, covered_len:]
                    if suffix.shape[1] > 0 and blend_kv is not None:
                        with torch.inference_mode():
                            out = self.model(
                                suffix, past_key_values=blend_kv,
                                use_cache=True, logits_last_only=True)
                            logits, past_kv = unpack_output_with_kv(out)
                        output_ids = self._decode_with_kv(
                            ids, logits, past_kv, params)
                        self._log(f"CacheBlend HIT (reused {covered_len} "
                                  f"tokens, suffix {suffix.shape[1]} to "
                                  f"prefill)")

            # Streaming must be checked BEFORE the prefix cache: a cached
            # prompt would route through the standard decoder while layer
            # params are aliased to ring slots it never refreshes.
            if output_ids is None and self.acceleration == "airllm_streaming":
                output_ids = AirLLMStreamer.generate(
                    self, ids, params.max_new_tokens, params.temperature,
                    top_k=params.top_k, top_p=params.top_p,
                    repetition_penalty=params.repetition_penalty)
            # Lookahead decode (R71/B6): n-gram draft + batched verify —
            # lossless parallel decode, greedy only. 2.5-4.2x on code.
            # Excluded when stop strings are set (no stop-matcher) and on
            # any sampler that can alter argmax beyond rep-penalty parity.
            _la = lookahead_config()
            if (output_ids is None and _la is not None
                    and params.temperature <= 0
                    and not params.stop):
                output_ids = lookahead_generate(
                    self, ids, params.max_new_tokens, k=_la[0], w=_la[1],
                    repetition_penalty=params.repetition_penalty)
            # Prefix caching: check if we've seen this prompt prefix before
            if output_ids is None:
                output_ids = _generate_from_prefix_cache(
                    self, ids, params)
            if output_ids is None:
                output_ids = self.decoding.generate(
                    self.model, ids, params.max_new_tokens,
                    params.temperature, params.top_p,
                    top_k=params.top_k,
                    repetition_penalty=params.repetition_penalty,
                    min_p=params.min_p, min_k=params.min_k,
                    dry_multiplier=params.dry_multiplier,
                    dry_base=params.dry_base,
                    dry_allowed_length=params.dry_allowed_length,
                    dry_penalty_last_n=params.dry_penalty_last_n,
                    stop=params.stop, tokenizer=self.tokenizer,
                    kv_compact=self._maybe_compact_past_kv,
                    suffix_mem=self._suffix_mem_for(params),
                    prefill_capture_begin=self._kv2_activation_capture_begin,
                    prefill_capture_finish=self._kv2_activation_capture_finish,
                    seed=params.seed,
                    # Seam for strategy loops: honored by decoders that
                    # support cooperative abort, harmlessly **_ignored
                    # by the rest — engine-side loops check the flag
                    # directly via getattr(self, "_gen_cancel").
                    cancel_check=lambda: getattr(
                        self, "_gen_cancel", False))

        # Capture KV cache from decoding step for fast finish-to-stop path
        captured_kv = getattr(self.model, '_forge_last_kv', None)

        # Smart cutoff: if we hit max_new_tokens without EOS, extend to next
        # natural stopping point (up to 32 extra tokens). Not under
        # airllm_streaming — the standard-path decode would read layer
        # params aliased to stale ring slots (verified: emits garbage).
        if (finish_sentence and self.acceleration != "airllm_streaming"
                and output_ids.shape[1] - ids.shape[1] >= params.max_new_tokens):
            output_ids = self._finish_to_stop(
                output_ids, ids.shape[1], params,
                extra_budget=32, past_kv=captured_kv)

        # Store prefix KV cache for future reuse — reuse the KV captured
        # during decoding instead of paying a second full prefill.
        _cache_prompt_prefix(self, ids, captured_kv)

        # Free per-request decode captures — _forge_last_kv/_forge_prefill_kv
        # pin the entire prompt+generation KV (~1 GB at 8k ctx) on the model
        # between requests.  Their consumers (_finish_to_stop,
        # _cache_prompt_prefix) have already run.
        if self.model is not None:
            self.model._forge_last_kv = None
            self.model._forge_last_logits = None
            self.model._forge_prefill_kv = None

        n_gen = output_ids.shape[1] - ids.shape[1]
        self._record_generation(n_gen)
        prompt_len = ids.shape[1]
        generated_ids = output_ids[0, prompt_len:]
        result = self.tokenizer.decode(generated_ids, skip_special_tokens=params.skip_special_tokens)

        # Stop-string truncation: cut at the EARLIEST occurrence across all
        # stop strings (OpenAI API spec — the first stop hit ends output).
        # The decode loop already stops early via _StopMatcher; this is
        # the backstop for strategies that ignore stop + trims the match.
        result = _truncate_at_stop(result, params.stop)

        _gen_ms = (time.perf_counter() - _t0) * 1000
        self._record_output(prompt, result, n_gen, _gen_ms,
                            params.temperature)

        # Logprobs extraction (OpenAI API compat). Any logprobs request
        # returns the dict form — str cannot carry an attribute, so the
        # previous _forge_logprobs attach crashed on this line.
        if return_logprobs or logprobs is not None or prompt_logprobs is not None:
            lp_data = self._extract_logprobs(
                ids, output_ids, logprobs, prompt_logprobs,
                captured_steps=lp_steps)
            return {"text": result, "logprobs": lp_data}

        # Save semantic KV anchors for future reuse (FreeToken-style)
        try:
            anchors = self.semantic_anchors.detect_anchors(prompt + result)
            if anchors and captured_kv is not None:
                for a in anchors[:3]:  # Save up to 3 anchors per generation
                    self.semantic_anchors.save_anchor(
                        token_pos=ids.shape[1],  # approximate
                        text_pos=a["text_pos"],
                        anchor_type=a["type"],
                        # kv_state=None: storing captured_kv pinned the
                        # full request KV per anchor (16 anchors ≈ GBs)
                        # and nothing reads it back.
                        kv_state=None,
                        source_text=prompt,
                    )
        except Exception:
            logger.debug("Failed to save semantic KV anchors", exc_info=True)
        return result

    # ── Test-time scaling & cascade routing (R39-6 / R39-8) ──────────────

    def generate_with_scaling(self, prompt: str, strategy: str = "ffs",
                              n_samples: int = 8, beam_width: int = 4,
                              n_iterations: int = 32, max_tokens: int = 512,
                              **kwargs) -> str:
        """Generate with test-time scaling.

        Trades extra inference FLOPs for higher answer quality by running
        a search strategy (FFS / beam search / MCTS) over the engine.

        Args:
            strategy: ``"ffs"`` (first-finish search), ``"beam"`` (beam
                search), or ``"mcts"`` (Monte-Carlo tree search).
            n_samples: Number of parallel samples for FFS.
            beam_width: Beam width for beam search.
            n_iterations: MCTS iterations.
            max_tokens: Maximum tokens per sample / beam / rollout.
            **kwargs: Forwarded to the underlying ``generate()`` calls
                (e.g. ``temperature``, ``top_p``).

        Returns:
            The best-scoring generation as a string.
        """
        adapter = _ScalingModelAdapter(self, **kwargs)
        if strategy == "ffs":
            scaler = FirstFinishSearch(
                n_samples=n_samples, max_tokens=max_tokens,
                temperature=kwargs.get("temperature", 0.8),
                top_p=kwargs.get("top_p", 0.95))
        elif strategy == "beam":
            scaler = BeamSearch(
                beam_width=beam_width, max_tokens=max_tokens)
        elif strategy == "mcts":
            scaler = MCTSDecoder(
                n_iterations=n_iterations, max_tokens=max_tokens)
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}; expected "
                "'ffs', 'beam', or 'mcts'")
        return scaler.generate(adapter, prompt)

    def generate_cascade(self, prompt: str, small_engine: "ForgeEngine",
                         difficulty_threshold: float = 0.5,
                         **kwargs) -> str:
        """Generate using model cascade — routes easy queries to small_engine.

        Wraps ``self`` (the large engine) and ``small_engine`` in the
        string-based ``generate(prompt, **kwargs) -> str`` interface that
        :class:`ModelCascade` expects, then delegates routing to it.

        Args:
            prompt: The input prompt.
            small_engine: A smaller/cheaper ``ForgeEngine`` for easy queries.
            difficulty_threshold: Queries with estimated difficulty >=
                threshold go to ``self`` (large); the rest to ``small_engine``.
            **kwargs: Forwarded to the underlying ``generate()`` call.

        Returns:
            The generated string from the routed model.
        """
        small_adapter = _ScalingModelAdapter(small_engine, **kwargs)
        large_adapter = _ScalingModelAdapter(self, **kwargs)
        cascade = ModelCascade(
            small_model=small_adapter,
            large_model=large_adapter,
            difficulty_threshold=difficulty_threshold)
        return cascade.generate(prompt)

    # ── CacheBlend public API (R&D14) ────────────────────────────────

    def enable_cache_blend(self, chunk_size: int = 256,
                           max_chunks: int = 512) -> CacheBlend:
        """Enable CacheBlend non-prefix KV reuse at runtime.

        Returns the ``CacheBlend`` instance so the caller can register
        chunks via ``register_chunk`` / ``register_text``.
        """
        if not isinstance(self._cache_blend, CacheBlend):
            self._cache_blend = CacheBlend(
                chunk_size=chunk_size, max_chunks=max_chunks)
        self._log("CacheBlend: enabled (non-prefix KV reuse)")
        return self._cache_blend

    def register_blend_chunk(self, text: str) -> int:
        """Pre-compute and store a chunk's KV for CacheBlend reuse."""
        if self._cache_blend is None:
            self.enable_cache_blend()
        return self._cache_blend.register_text(self, text)

    @torch.no_grad()
    def generate_adaptive(
        self,
        prompt: str,
        think_max_tokens: int = 512,
        no_think_max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 80,
        repetition_penalty: float = 1.05,
        think_prefix: str = "Let me think about this step by step.\n",
    ) -> tuple[str, bool]:
        """Adaptive thinking generation (RPO-trained models).

        Uses the model's root token to decide whether to think or not:
        1. Forward pass on prompt to get root token logits
        2. If root token indicates thinking → generate with think_prefix
           and higher token budget
        3. If root token indicates direct answer → generate without
           think_prefix and lower token budget

        This gives ~50% token reduction on easy problems while maintaining
        accuracy on hard ones (ACL 2026, Kim et al.).

        Args:
            think_max_tokens: token budget when thinking is triggered
            no_think_max_tokens: token budget for direct answers
            think_prefix: text prepended when thinking mode is selected

        Returns:
            (generated_text, did_think) tuple
        """
        self._require_awake()
        self._check_vram_and_offload_if_needed()

        # Step 1: Forward pass on prompt to get root token logits
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=("cuda" in str(self.device)),
        ):
            logits, _ = self.model(ids)

        root_logits = logits[0, -1, :].float()
        root_token = root_logits.argmax().item()

        # Step 2: Decide think vs no-think based on root token
        # After RPO training, the root token encodes this decision.
        # Heuristic: if the root token matches common thinking markers,
        # use thinking mode; otherwise direct answer.
        think_markers = set()
        for marker in ["Let", "Let me", "First", "To solve", "I need"]:
            t_ids = self.tokenizer(marker, add_special_tokens=False).input_ids
            if t_ids:
                think_markers.add(t_ids[0])

        did_think = root_token in think_markers

        # Step 3: Generate with appropriate budget
        if did_think:
            full_prompt = prompt + think_prefix
            result = self.generate(
                full_prompt, max_new_tokens=think_max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty)
            return result, True
        else:
            result = self.generate(
                prompt, max_new_tokens=no_think_max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty)
            return result, False

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 80,
        repetition_penalty: float = 1.05,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_ks: list[int] | None = None,
        repetition_penalties: list[float] | None = None,
        seeds: list[int | None] | None = None,
        stops: list[list[str] | None] | None = None,
        logits_processors: list | None = None,
        skip_special_tokens: bool = True,
        prompt_rewards: bool = True,
        cf_topk: int = 0,
        suppress_ids: list[int] | None = None,
    ) -> list[str]:
        """Generate text for multiple prompts in a single batched forward pass.

        Uses BatchedDecoding for 3-5x throughput vs serial generation.
        All prompts are processed simultaneously — the model's KV cache
        handles all sequences in parallel.

        Args:
            prompts: list of prompt strings (1-8 recommended for 12GB VRAM)
            max_new_tokens: max tokens to generate per prompt
            temperature: sampling temperature (0 = greedy)
            top_p: nucleus sampling threshold
            top_k: top-k sampling limit
            repetition_penalty: repetition penalty
            temperatures / top_ps / top_ks / repetition_penalties / seeds /
                stops: optional per-sequence overrides (same length as
                prompts). Each sequence in the batch gets its own
                sampling parameters, RNG seed, and stop strings.
            logits_processors: optional per-sequence callables
                ``(logits, generated_ids) -> logits`` — same contract as
                generate_raw's logits_processor (e.g. think-cap /
                structural-token bans). Applied before sampling.
            skip_special_tokens: decode flag. Pass False when callers need
                structural markers preserved (e.g. ``</think>`` for
                reasoning-split post-processing).
            prompt_rewards: FluxLM only — ``False`` skips the per-prompt-token
                reward gather during pool prefill (faster; stream-internal
                hedge drift only — canonical memory is never touched and
                packets are re-ingested on apply anyway). Ignored by
                KV-cache models.
            suppress_ids: optional token ids forced to -inf every step on
                every sequence — GPU-side structural ban (special/control
                tokens). One index_fill per step for the whole batch;
                prefer this over a logits_processor for static ban sets
                (processors force a growing gen_ids .tolist() D2H every
                step — quadratic CPU cost that flattens throughput).
            cf_topk: FluxLM only — >0 logs each generated token's top-k
                alternative propensities into ``FluxPacket.alts`` for
                counterfactual credit (``reinforce_alts``).

        Returns:
            list of generated text strings (same order as prompts)
        """
        self._require_awake()
        self.hotswap.apply_pending()
        self._check_vram_and_offload_if_needed()

        with self._gen_lock:
            if _is_memory_model(self.model):
                return self._generate_batch_flux(
                    prompts, max_new_tokens, temperature, top_p, top_k,
                    repetition_penalty,
                    temperatures=temperatures, top_ps=top_ps,
                    top_ks=top_ks,
                    repetition_penalties=repetition_penalties,
                    seeds=seeds, stops=stops,
                    logits_processors=logits_processors,
                    skip_special_tokens=skip_special_tokens,
                    prompt_rewards=prompt_rewards,
                    cf_topk=cf_topk)
            return self._generate_batch_impl(
                prompts, max_new_tokens, temperature, top_p, top_k,
                repetition_penalty,
                temperatures=temperatures, top_ps=top_ps, top_ks=top_ks,
                repetition_penalties=repetition_penalties,
                seeds=seeds, stops=stops,
                logits_processors=logits_processors,
                skip_special_tokens=skip_special_tokens,
                suppress_ids=suppress_ids)

    def _generate_batch_flux(
        self, prompts, max_new_tokens, temperature, top_p, top_k,
        repetition_penalty, temperatures=None, top_ps=None, top_ks=None,
        repetition_penalties=None, seeds=None, stops=None,
        logits_processors=None,
        skip_special_tokens=True,
        prompt_rewards: bool = True,
        cf_topk: int = 0,
    ) -> list[str]:
        """FluxLM batched generation via shared-memory stream pool.

        Standard LLM batching for a memory model: all learned state is
        read-only at predict time, so N prompts run as N independent
        streams over the SAME tables — one batched [N,V] logits step per
        round on the model's device (no clones, no serialization, no
        VRAM multiplication; ~1MB of context state per stream).

        Streams are predict-only: the canonical model is never mutated,
        no journal writes, no revert pass.  Each stream instead emits a
        ``FluxPacket`` (prompt+gen ids under a tag); the single learning
        process applies selected packets via ``model.apply_packets`` —
        available on ``self.last_flux_packets`` after the call, applied
        with ``self.apply_flux_packets(accept)``.

        Per-prompt temperature/top_p/top_k/repetition_penalty/seed/
        stops/logits_processors are honoured.  ``flux_batch_workers``
        caps pool width (0/None = all prompts in one batch);
        ``flux_workers_device`` is retained for compatibility but the
        pool always runs on the model's own device.
        """
        from forge.model.flux_stream import FluxStreamPool

        n = len(prompts)
        if n == 0:
            return []
        pool = getattr(self, "_flux_pool", None)
        if pool is None or pool.model is not self.model:
            pool = FluxStreamPool(self.model)
            self._flux_pool = pool

        max_par = getattr(self, "flux_batch_workers", 0) or 0
        if max_par <= 0:
            max_par = n

        norm = []
        for p in prompts:
            ids = self.tokenizer(
                p, return_tensors="pt", add_special_tokens=True,
            ).input_ids[0].tolist()
            norm.append([int(t) for t in ids])

        eos_ids = self._eos_token_ids()
        outs: list[list[int]] = [[] for _ in range(n)]
        packets = []
        for off in range(0, n, max_par):
            chunk = norm[off:off + max_par]
            idx = list(range(off, off + len(chunk)))
            def sub(name_list, idx=idx):
                return ([name_list[i] for i in idx]
                        if name_list else None)
            o, pk = pool.generate(
                chunk,
                max_new_tokens=max_new_tokens,
                temperatures=sub(temperatures)
                or ([temperature] * len(chunk)
                    if temperature is not None else None),
                top_ps=sub(top_ps)
                or ([top_p] * len(chunk) if top_p is not None else None),
                top_ks=sub(top_ks)
                or ([top_k] * len(chunk) if top_k is not None else None),
                repetition_penalties=sub(repetition_penalties)
                or ([repetition_penalty] * len(chunk)
                    if repetition_penalty is not None else None),
                seeds=sub(seeds),
                stops=sub(stops),
                logits_processors=sub(logits_processors),
                tokenizer=self.tokenizer,
                eos_ids=eos_ids,
                tag_fn=lambda j, off=off: f"batch:{off + j}",
                prompt_rewards=prompt_rewards,
                cf_topk=cf_topk,
            )
            for j, gi in enumerate(o):
                outs[off + j] = gi
            packets.extend(pk)
        self.last_flux_packets = packets
        return [self.tokenizer.decode(g,
                                      skip_special_tokens=skip_special_tokens)
                for g in outs]

    def apply_flux_packets(self, accept=None) -> dict:
        """Apply selected packets from the last flux batch through the
        model's single learning process (``FluxLM.apply_packets``).

        ``accept``: None = all, bool list aligned with the last batch's
        prompt order, or predicate ``accept(packet) -> bool``.
        """
        packets = getattr(self, "last_flux_packets", None) or []
        return self.model.apply_packets(packets, accept=accept)

    def _effective_prompt_cap(self, n_prompts: int) -> int:
        """Max prompt length this engine can actually serve.

        min(user context ceiling, KV token cap, model max_seq_len, and a
        ~4GiB pad-bias budget that shrinks with batch width — the batch
        prefill builds a [B,1,T,T] additive mask, so T is quadratic in
        memory). Anything past these bounds either OOMs or lands decode
        positions beyond the RoPE/KV tables (async gather/index asserts
        that poison the whole CUDA context).
        """
        cur = self.hotswap.current
        cap = cur.max_context_tokens or 32768
        kv_cap = getattr(cur, "kv_cache_tokens", None)
        if kv_cap:
            cap = min(cap, kv_cap)
        cfg_cap = getattr(getattr(self.model, "config", None),
                          "max_seq_len", None)
        if cfg_cap:
            cap = min(cap, cfg_cap)
        bias_cap = max(2048, ((1 << 32) // (max(n_prompts, 1) * 4)) ** 0.5)
        return int(min(cap, bias_cap))

    def _generate_batch_impl(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_ks: list[int] | None = None,
        repetition_penalties: list[float] | None = None,
        seeds: list[int | None] | None = None,
        stops: list[list[str] | None] | None = None,
        logits_processors: list | None = None,
        skip_special_tokens: bool = True,
        suppress_ids: list[int] | None = None,
    ) -> list[str]:
        if not prompts:
            return []

        # For single prompt, fall back to regular generate — generate_raw
        # only when stops have multi-token ids (the batched path checks
        # the stop's LAST token id per step; _StopMatcher does proper
        # incremental suffix matching on decoded text). Suppression sets
        # and processors are both handled GPU-side / per-row by
        # BatchedDecoding, which keeps O(1) KV appends via the b1 graphs
        # — generate_raw's functional path grows KV by torch.cat (O(L²)).
        if len(prompts) == 1:
            _multi_tok_stops = False
            if stops and stops[0] and self.tokenizer is not None:
                for s in stops[0]:
                    ids = self.tokenizer(
                        s, add_special_tokens=False).input_ids
                    if len(ids) > 1:
                        _multi_tok_stops = True
                        break
            if _multi_tok_stops:
                return [self.generate_raw(
                    prompts[0], max_new_tokens=max_new_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    logits_processor=(
                        logits_processors[0] if logits_processors else None),
                    skip_special_tokens=skip_special_tokens,
                    suppress_ids=suppress_ids,
                    stop=stops[0] if stops else None)]
            if not ((logits_processors
                     and logits_processors[0] is not None)
                    or suppress_ids or (stops and stops[0])):
                return [self.generate(
                    prompts[0], max_new_tokens=max_new_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    repetition_penalty=repetition_penalty)]
            # Single-token stops / suppress_ids / processors fall through
            # to BatchedDecoding below (graph path, O(1) KV appends).

        # Tokenize all prompts, clamped to the engine's real limits (see
        # _effective_prompt_cap — a pathological 22k-token prompt made the
        # batch pad_bias ~48GiB → OOM → serial fallback → positions past
        # the RoPE/KV cap → vectorized-gather device assert, 2026-11-24).
        prompt_cap = self._effective_prompt_cap(len(prompts))
        all_ids = []
        for p in prompts:
            ids = self.tokenizer(
                p, return_tensors="pt", truncation=True,
                max_length=prompt_cap
            ).input_ids.to(self.device)
            all_ids.append(ids)

        # Use BatchedDecoding — pass the engine's resolved EOS set so
        # per-sequence termination honors this model's real stop tokens
        # (Jamba V2: <|endoftext|>=2, <|im_end|>=519 — the legacy default
        # {7, 151643, 151645} never fires).
        from forge.engine.batched_decoding import BatchedDecoding
        batched = BatchedDecoding(eos_token_ids=self._eos_token_ids())

        n = len(prompts)
        # One call for the whole request — BatchedDecoding runs a
        # ≤32-slot graph window and refills freed slots from the pending
        # queue (continuous batching). The old per-32 wave split stays
        # only as the OOM fallback path.
        max_wave = getattr(self, "batch_max_width", 0) or 32
        _t0 = time.perf_counter()
        output_ids = []
        try:
            output_ids = batched.generate_batch(
                self.model, all_ids,
                max_tokens_list=[max_new_tokens] * n,
                temperatures=(temperatures if temperatures
                              else [temperature] * n),
                top_ps=(top_ps if top_ps else [top_p] * n),
                top_k_list=(top_ks if top_ks else [top_k] * n),
                repetition_penalty_list=(
                    repetition_penalties if repetition_penalties
                    else [repetition_penalty] * n),
                seed_list=seeds,
                stop_list=stops,
                tokenizer=self.tokenizer,
                processor_list=logits_processors,
                suppress_ids=suppress_ids,
            )
        except torch.cuda.OutOfMemoryError:
            self._log(
                f"Batched OOM ({n} prompts), falling back to per-wave "
                "serial", level="warn")
            self._clear_cuda_cache()
            for off in range(0, n, max_wave):
                hi = min(off + max_wave, n)
                for j in range(off, hi):
                    output_ids += batched.generate_batch(
                        self.model, all_ids[j:j + 1],
                        max_tokens_list=[max_new_tokens],
                        temperatures=[
                            (temperatures or [temperature] * n)[j]],
                        top_ps=[(top_ps or [top_p] * n)[j]],
                        top_k_list=[(top_ks or [top_k] * n)[j]],
                        repetition_penalty_list=[
                            (repetition_penalties
                             or [repetition_penalty] * n)[j]],
                        seed_list=[seeds[j]] if seeds else None,
                        stop_list=[stops[j]] if stops else None,
                        tokenizer=self.tokenizer,
                        processor_list=(
                            [logits_processors[j]]
                            if logits_processors else None),
                        suppress_ids=suppress_ids,
                    )

        # Decode each output
        results = []
        for i, ids in enumerate(output_ids):
            prompt_len = all_ids[i].shape[1]
            generated = ids[0, prompt_len:]
            text = self.tokenizer.decode(
                generated, skip_special_tokens=skip_special_tokens)
            results.append(text)

        _gen_ms = (time.perf_counter() - _t0) * 1000
        # Token count, not character count — len(str) inflated the
        # throughput log ~4x.
        total_tokens = sum(
            int(ids.shape[1]) - all_ids[i].shape[1]
            for i, ids in enumerate(output_ids))
        self._record_generation(total_tokens)
        self._log(
            f"Batch generate: {len(prompts)} prompts, "
            f"{total_tokens} tokens, {_gen_ms:.0f}ms",
            source="batch")

        return results

    @torch.no_grad()
    def generate_with_tools(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        max_tool_rounds: int = 5,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 80,
        repetition_penalty: float = 1.05,
        extra_tools: list[dict] | None = None,
    ) -> dict:
        """Agentic generation loop with built-in tool execution.

        The model generates a response. If it makes tool calls, they are
        executed server-side and the results are fed back. This continues
        for up to `max_tool_rounds` rounds or until the model stops
        calling tools.

        Built-in tools available to the model:
          - library_save/search/lookup/get/delete/stats/optimize/set_config
          - engine_set_kv_cache/decoding/context_limit/infinite_context/
            generation_params/feature/apply_changes
          - engine_get_settings/stats/pending
          - engine_batch_generate
          - engine_generate_adaptive

        Args:
            prompt: the user's prompt
            max_new_tokens: max tokens per generation round
            max_tool_rounds: max number of tool execution rounds
            temperature: sampling temperature
            extra_tools: additional tool definitions from the caller

        Returns:
            dict with:
              - "content": final text response
              - "tool_calls": list of all tool calls made
              - "tool_results": list of all tool results
              - "rounds": number of rounds executed
        """
        from forge.self_play.discovery.qwen_adapter import (
            qwen_parse_tool_calls,
            qwen_render_messages,
        )

        # Build tool definitions: built-in + extra
        tool_defs = self.tools.get_tool_defs()
        if extra_tools:
            tool_defs.extend(extra_tools)

        all_tool_calls: list[dict] = []
        all_tool_results: list[dict] = []
        messages = [
            {"role": "user", "content": prompt}
        ]

        for round_idx in range(max_tool_rounds):
            # Render conversation with tools
            rendered = qwen_render_messages(
                messages, tools=tool_defs, add_generation_prompt=True)

            # Library injection on the full conversation
            if self._library_enabled and self.library is not None:
                rendered = self.library.inject(
                    rendered, max_tokens=self._library_injection_budget)

            # Generate
            raw = self.generate(
                rendered, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty)

            # Parse tool calls
            tool_calls, content = qwen_parse_tool_calls(raw)
            # Convert to OpenAI format if needed
            if tool_calls:
                parsed_calls = []
                for tc in tool_calls:
                    if isinstance(tc, dict) and "name" in tc:
                        parsed_calls.append(tc)
                    elif isinstance(tc, dict) and "function" in tc:
                        fn = tc["function"]
                        args = fn.get("arguments", {})
                        if not isinstance(args, dict):
                            try:
                                args = json.loads(args or "{}")
                            except (json.JSONDecodeError, TypeError):
                                self._log(
                                    f"Malformed tool arguments for "
                                    f"{fn.get('name', '?')}: {args!r:.120}",
                                    level="warn")
                                args = {}
                        if not isinstance(args, dict):
                            args = {}
                        parsed_calls.append({
                            "name": fn.get("name", ""),
                            "arguments": args,
                        })
                tool_calls = parsed_calls

            # Add assistant message to conversation
            messages.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": tool_calls or None,
            })

            if not tool_calls:
                # No more tool calls — we're done
                break

            # Execute tool calls
            results = self.tools.execute_calls(tool_calls)
            all_tool_calls.extend(tool_calls)
            all_tool_results.extend(results)

            # Feed results back to the model
            for call, result in zip(tool_calls, results):
                tool_name = call.get("name", "tool")
                messages.append({
                    "role": "tool",
                    "name": tool_name,
                    "content": json.dumps(result, ensure_ascii=False),
                })

        return {
            "content": content or "",
            "tool_calls": all_tool_calls,
            "tool_results": all_tool_results,
            "rounds": round_idx + 1,
        }

    def _tokenize(self, prompt: str,
                  add_special_tokens: bool = True) -> torch.Tensor:
        """Tokenize a prompt and move token IDs to the engine's device.

        Shared by ``generate_raw`` and ``generate_stream`` so they use
        identical tokenization semantics. Special tokens (BOS
        ``<|startoftext|>``) are added by default — the model was trained
        with a BOS-prefixed sequence and raw prompts tokenize to garbage
        without it.
        """
        return self.tokenizer(
            prompt, return_tensors="pt",
            add_special_tokens=add_special_tokens).input_ids.to(self.device)

    def _kv2_activation_capture_begin(self, seq_len: int, batch_size: int = 1):
        """Install one-shot KV² prefill activation capture when worthwhile.

        Capture is limited to prompts that will actually compact. Storage is
        pinned CPU by default (mixed CPU/GPU memory path); ``gpu`` is available
        for latency probes and ``off`` disables stage-2 reconstruction. The
        default 2GB cap covers a 16K-token ForgeLM-scale prompt while keeping
        host RAM bounded on the 32GB box.
        """
        self._kv2_drop_lookahead()
        cache = getattr(self, "kv_cache", None)
        if cache is not None and hasattr(cache, "compact_past_kv"):
            # The strategy object is engine-owned and outlives requests, but
            # survivor positions, exact prefill importance, and the cold tier
            # are all indexed by stream-local logical position.  Without a
            # request boundary reset, the next prompt both scores itself with
            # the previous prompt's importance vector and dedupes/recalls
            # foreign K/V bytes at the same small positions.
            cache.clear()
        self._kv_pointer_sync()
        if cache is None or not hasattr(cache, "set_activation_replays"):
            return None
        capture_threshold = getattr(
            cache, "activation_capture_threshold", getattr(cache, "budget", 0))
        if seq_len <= capture_threshold:
            return None
        mode = os.environ.get("FORGE_KV2_ACT_CAPTURE", "cpu").strip().lower()
        if mode in ("0", "off", "false", "none", "disable", "disabled"):
            return None
        if mode not in ("cpu", "gpu"):
            self._log(f"Unknown FORGE_KV2_ACT_CAPTURE={mode!r}; using cpu",
                      level="warn")
            mode = "cpu"
        try:
            max_mb = int(os.environ.get("FORGE_KV2_ACT_MAX_MB", "2048"))
        except ValueError:
            max_mb = 2048
        try:
            from forge.engine.kv.kv2_kv import KV2ActivationCapture
            capture = KV2ActivationCapture(
                self.model, store_device=mode,
                max_bytes=max_mb * 1024 * 1024,
                prompt_tokens=seq_len * max(1, batch_size))
            if capture.start():
                return capture
            if (capture.skip_reason and "exceeds cap" in capture.skip_reason
                    and not getattr(self, "_kv2_capture_cap_warned", False)):
                self._log(f"KV2 activation replay disabled: {capture.skip_reason}; "
                          "falling back to KeyDiff scoring", level="warn")
                self._kv2_capture_cap_warned = True
        except Exception as e:
            self._log(f"KV2 activation capture disabled: {e}", level="warn")
        return None

    def _kv2_lookahead_steps(self) -> int:
        """``FORGE_KV_LOOKAHEAD``: decode steps the first compaction waits.

        Default 16. LFM3 teacher-forced KL, scored from step 16 for every
        variant (8 docs): 16 vs 0 cuts 2%/5% budgets by 0.16-0.23/0.13 nats
        and is neutral at 10%; 20-token passkey needle 0/36 -> 8/36 at 8.
        Disabled for the engine after a capture missed decode steps.
        """
        if getattr(self, "_kv2_lookahead_off", False):
            return 0
        try:
            return max(0, int(os.environ.get("FORGE_KV_LOOKAHEAD", "16")))
        except ValueError:
            return 0

    def _kv2_drop_lookahead(self):
        """Release a lookahead capture a finished/aborted request left."""
        pending = getattr(self, "_kv2_lookahead", None)
        self._kv2_lookahead = None
        if pending is not None:
            pending["capture"].close()

    def _kv_pointer_settings(self) -> tuple[int, float]:
        """``FORGE_KV_POINTER`` copy-pointer prefetch run and threshold.

        Default run ``_KV_POINTER_DEFAULT_RUN`` (32 after the 2026-12-08
        sweep: F16 18/36 -> F32 23/36 on the 32-char passkey needle, F64
        identical because the run caps at kept//3); 0 disables. Returns
        ``(max_run, threshold)``.
        """
        try:
            run = int(os.environ.get("FORGE_KV_POINTER",
                                     str(_KV_POINTER_DEFAULT_RUN)))
        except ValueError:
            run = 0
        try:
            thr = float(os.environ.get("FORGE_KV_POINTER_THR", "0.05"))
        except ValueError:
            thr = 0.05
        return run, thr

    def _kv_pointer_sync(self):
        """Install or tear down the copy-pointer DecodeQueryTap.

        Runs at the top of every prefill capture begin — before any early
        return — so switching to a cache without ``set_query_tap`` (or
        disabling the feature) tears the tap down on the next request.
        The engine owns the tap; caches only read it during compaction.
        """
        run, thr = self._kv_pointer_settings()
        cache = getattr(self, "kv_cache", None)
        tap = getattr(self, "_kv_query_tap", None)
        capable = cache is not None and hasattr(cache, "set_query_tap")
        if cache is None or not capable or run <= 0 or self.model is None:
            if tap is not None:
                tap.close()
                self._kv_query_tap = None
            if capable:
                cache.set_query_tap(None)
            return
        try:
            if tap is None or tap.model is not self.model:
                if tap is not None:
                    tap.close()
                from forge.engine.kv.kv2_kv import DecodeQueryTap
                tap = DecodeQueryTap(self.model)
                self._kv_query_tap = tap
            tap.clear()
            cache.set_query_tap(tap, max_run=run, threshold=thr)
        except Exception as e:
            self._log(f"KV pointer prefetch disabled: {e}", level="warn")
            tap = getattr(self, "_kv_query_tap", None)
            if tap is not None:
                tap.close()
                self._kv_query_tap = None
            try:
                cache.set_query_tap(None)
            except Exception:
                pass

    def _kv2_activation_capture_finish(self, capture, past_kv):
        """Build and install reconstruction callbacks after prefill.

        With ``FORGE_KV_LOOKAHEAD=d`` (LAQ-style lookahead observation) the
        hooks stay installed for ``d`` single-token decode forwards and the
        first compaction waits for them: the scoring queries then include
        the real queries of the first generated tokens. The observation
        window only sees the prompt end; e.g. at a copy answer it attends
        to the entity's first subtoken, while the next queries read its
        successors. Peak memory is unchanged (the full prefill cache
        already existed); it lives ``d`` steps longer.
        """
        if capture is None:
            return
        if past_kv is None:
            capture.close()
            return
        steps = self._kv2_lookahead_steps()
        if steps > 0 and capture.extend_for_lookahead(steps):
            self._kv2_lookahead = {"capture": capture, "remaining": steps,
                                   "steps": steps}
            return
        self._kv2_install_replays(capture, past_kv)

    def _kv2_install_replays(self, capture, past_kv, lookahead: int = 0):
        cache = getattr(self, "kv_cache", None)
        try:
            replays, meta = capture.build_replays(past_kv)
            meta["lookahead"] = int(lookahead)
            if lookahead and any("activation length" in str(m[1])
                                 for m in meta.get("mismatches", [])):
                # The hooks missed decode forwards (graph-replayed or
                # multi-token steps). Self-heal: later requests replay at
                # prefill again instead of degrading to KeyDiff each time.
                self._kv2_lookahead_off = True
                self._log("KV lookahead capture missed decode steps; "
                          "FORGE_KV_LOOKAHEAD disabled for this engine",
                          level="warn")
            if cache is not None and replays and hasattr(cache, "set_activation_replays"):
                cache.set_activation_replays(
                    replays, meta.get("seq_len", 0), meta=meta)
                self._log(
                    "KV2 activation replay captured: "
                    f"{len(replays)}/{len(meta.get('attention_layers', []))} layers, "
                    f"{meta.get('capture_bytes', 0) / 1e6:.0f}MB "
                    f"on {meta.get('store_device', 'cpu')}")
            if meta.get("mismatches"):
                self._log(f"KV2 activation replay partial/invalid: "
                          f"{meta['mismatches'][:3]}", level="warn")
        except Exception as e:
            self._log(f"KV2 activation replay setup failed: {e}", level="warn")
        finally:
            capture.close()

    def _prefill(self, ids: torch.Tensor):
        """Run prefill: process ``ids`` through the model with KV cache.

        Returns ``(logits, past_kv)`` — the full-sequence logits and the KV
        cache state ready for autoregressive decoding.

        Shared by ``generate_raw``, ``generate_stream``, and
        ``_finish_to_stop`` (slow path) to avoid duplicating the
        ``model(ids, use_cache=True) + unpack`` pattern.

        When ``use_chunked_prefill`` wired ``self._chunked_prefiller``,
        long prompts go through the chunked path so a single huge prompt
        doesn't hold the decode loop in one blocking forward (EC-108).
        Hybrid prefiller only chunks while decode is active.
        """
        prefiller = getattr(self, "_chunked_prefiller", None)
        if (prefiller is not None
                and ids.shape[1] > prefiller.chunk_size
                and getattr(prefiller, "_decode_active", True)):
            logits, past_kv = self._chunked_prefill(
                ids, chunk_size=prefiller.chunk_size)
            self.model._forge_prefill_kv = past_kv
            return logits, past_kv
        lt = self._loopthink_config()
        if lt is not None:
            from forge.exp.loopdepth import (VerifierGate,
                                             looped_prefill_verified)
            lo, hi, iters, margin, gates = lt
            logits, past_kv, st = looped_prefill_verified(
                self.model, ids, lo, hi, max_iters=iters,
                gates=gates, gate=VerifierGate(min_margin=margin))
            logits = logits[:, -1:]
            self.model._forge_prefill_kv = past_kv
            self._log(f"LoopThink L{lo}-{hi} iters={st['iters_run']} "
                      f"({st['stop_reason']})")
            return logits, past_kv
        capture = self._kv2_activation_capture_begin(
            ids.shape[1], ids.shape[0])
        try:
            with torch.inference_mode():
                out = self.model(ids, use_cache=True, logits_last_only=True)
                logits, past_kv = unpack_output_with_kv(out)
                self.model._forge_prefill_kv = past_kv
        except BaseException:
            if capture is not None:
                capture.close()
            raise
        # finish() owns the hooks: it closes them, or keeps them for
        # FORGE_KV_LOOKAHEAD decode steps.
        self._kv2_activation_capture_finish(capture, past_kv)
        # R60: the prompt just landed in the cache — compact once if
        # it already exceeds the strategy's budget (force bypasses
        # the every-N decode throttle; the strategy still no-ops
        # when T fits). KV² consumes its one-shot activation replay here.
        past_kv = self._maybe_compact_past_kv(past_kv, force=True)
        return logits, past_kv

    def _loopthink_config(self):
        """Parse FORGE_LOOPTHINK once: "lo,hi[,iters[,margin[,gates.pt]]]".

        Returns (lo, hi, max_iters, margin, gates_tensor|None) or None.
        Gates file: torch.save'd LoopGates state_dict or raw tensor —
        a few hundred bytes, swappable per-domain.
        """
        cached = getattr(self, "_lt_cfg", "unset")
        if cached != "unset":
            return cached
        import os
        spec = os.environ.get("FORGE_LOOPTHINK", "").strip()
        cfg = None
        if spec:
            try:
                p = spec.split(",")
                lo, hi = int(p[0]), int(p[1])
                iters = int(p[2]) if len(p) > 2 else 4
                margin = float(p[3]) if len(p) > 3 else 0.15
                gates = None
                if len(p) > 4 and p[4]:
                    g = torch.load(p[4], map_location="cpu",
                                   weights_only=True)
                    gates = (g["g"] if isinstance(g, dict) and "g" in g
                             else g.get("state_dict", g)
                             if isinstance(g, dict) else g)
                    if isinstance(gates, dict):
                        gates = next(iter(gates.values()))
                    gates = gates.to(next(self.model.parameters()).device,
                                     torch.float32)
                cfg = (lo, hi, iters, margin, gates)
            except Exception as e:  # bad spec -> warn once, don't break gen
                self._log(f"FORGE_LOOPTHINK parse failed ({e}); disabled")
        self._lt_cfg = cfg
        return cfg

    def _maybe_compact_past_kv(self, past_kv, *, force=False):
        """Run the active KV strategy's ``compact_past_kv`` hook, if any.

        R60 live bridge: the strategy zoo (``beacon``/``anchor``/
        ``metakv``) is registry-visible but was previously dead — decode
        never called the strategies' append/get.  Strategies that work
        on the model's per-layer ``presents`` list instead expose
        ``compact_past_kv(past_kv) -> past_kv``, which evicts positions
        from attention-layer ``(k, v)`` tuple entries only; ``None``,
        dicts and other conv/SSM state pass through untouched.

        No-op unless ``self.kv_cache`` exists and exposes the hook.
        Non-forced calls are throttled: the hook runs when any tuple
        entry's T exceeds the strategy's ``compact_over`` watermark, or
        every ``_KV_COMPACT_EVERY`` steps (keeps EMA/FPS statistics
        fresh under the watermark).  ``force=True`` — used once after
        prefill — skips the throttle; the strategy still decides
        internally whether T warrants eviction.

        Never raises: a compact failure is warn-logged and the
        unmodified cache returned, so generation continues.
        """
        cache = getattr(self, "kv_cache", None)
        compact = getattr(cache, "compact_past_kv", None)
        if compact is None or past_kv is None:
            return past_kv
        tap = getattr(self, "_kv_query_tap", None)
        if tap is not None:
            tap.step_boundary()
        try:
            pending = getattr(self, "_kv2_lookahead", None)
            if pending is not None:
                # Lookahead observation: the first compaction waits until
                # the capture also holds the first decode queries.
                if force:
                    return past_kv
                pending["remaining"] -= 1
                if pending["remaining"] > 0:
                    return past_kv
                self._kv2_lookahead = None
                self._kv2_install_replays(pending["capture"], past_kv,
                                          lookahead=pending["steps"])
                force = True
            if not force:
                ctr = getattr(self, "_kv_compact_ctr", 0) + 1
                self._kv_compact_ctr = ctr
                watermark = getattr(cache, "compact_over", None)
                over = (watermark is not None
                        and isinstance(past_kv, (list, tuple)) and any(
                    isinstance(e, tuple) and len(e) == 2
                    and torch.is_tensor(e[0]) and e[0].dim() >= 3
                    and e[0].shape[-2] > watermark
                    for e in past_kv))
                due = (ctr % _KV_COMPACT_EVERY) == 0
                if not (over or due):
                    return past_kv
            logical_lens = {}
            logical_positions = {}
            if isinstance(past_kv, (list, tuple)):
                for i, e in enumerate(past_kv):
                    if (isinstance(e, tuple) and len(e) == 2
                            and torch.is_tensor(e[0]) and e[0].dim() >= 3):
                        pos = getattr(e[0], "_forge_positions", None)
                        if not (torch.is_tensor(pos) and pos.numel() == e[0].shape[-2]):
                            pos = torch.arange(e[0].shape[-2], device=e[0].device)
                        logical_positions[i] = pos
                        # The input to compaction may already include a
                        # newly concatenated decode token. Derive stream
                        # time from the newest survivor position rather
                        # than the pre-concatenation cache length; using
                        # the latter rewinds RoPE by one step on every
                        # post-prefill compaction.
                        logical_lens[i] = (int(pos.max().item()) + 1
                                           if pos.numel() else
                                           int(getattr(e[0], "_forge_logical_len",
                                                       e[0].shape[-2])))
            with torch.no_grad():  # replay scoring must never record autograd
                compacted = compact(past_kv)
            keep = getattr(cache, "last_keep_positions", None)
            # Physical eviction must not rewind RoPE time. Re-stamp each
            # surviving K tensor with the logical pre-compaction length;
            # Attention concatenation increments that metadata per token.
            if isinstance(compacted, (list, tuple)):
                for i, logical_len in logical_lens.items():
                    if i >= len(compacted):
                        continue
                    e = compacted[i]
                    if (isinstance(e, tuple) and len(e) == 2
                            and torch.is_tensor(e[0])):
                        try:
                            # A recall-aware strategy may have stamped the
                            # true logical survivor map itself (multi-length
                            # groups make one global keep index meaningless).
                            # Never let the pre-compaction arange fallback
                            # rewind stream time below that stamped map.
                            engine_logical_len = logical_len
                            out_pos = getattr(e[0], "_forge_positions", None)
                            if (torch.is_tensor(out_pos)
                                    and out_pos.numel() == e[0].shape[-2]
                                    and out_pos.numel()):
                                try:
                                    engine_logical_len = max(
                                        engine_logical_len,
                                        int(out_pos.max().item()) + 1)
                                except Exception:
                                    pass
                            e[0]._forge_logical_len = engine_logical_len
                            pos = logical_positions.get(i)
                            if (torch.is_tensor(keep) and pos is not None
                                    and keep.numel() == e[0].shape[-2]
                                    and keep.device == pos.device
                                    and int(keep.max().item()) < pos.numel()):
                                e[0]._forge_positions = pos[keep]
                        except Exception:
                            pass
            return compacted
        except Exception as e:
            self._log(f"KV compaction skipped (strategy error): {e}",
                      level="warn")
            return past_kv

    def _sample_next_token(self, logits: torch.Tensor, temperature: float,
                           top_k: int, top_p: float,
                           repetition_penalty: float,
                           generated_ids: list[int],
                           min_p: float = 0.0,
                           min_k: float = 0.0,
                           dry_penalties: dict[int, float] | None = None,
                           seed: int | None = None,
                           sample_pos: int | None = None
                           ) -> torch.Tensor:
        """Sample the next token from logits with top-k / top-p / rep-penalty.

        Centralised sampling used by generate_raw, generate_stream,
        _decode_with_kv and _finish_to_stop so they all share identical
        filtering semantics.

        Args:
            logits: (batch, vocab) already-sliced logits for the next
                position (i.e. ``logits[:, -1, :]`` from the model output).
            temperature: 0 = greedy argmax, >0 = probabilistic sampling.
            top_k: top-k filter (0 = disabled).
            top_p: nucleus filter (1.0 = disabled).
            repetition_penalty: divisor applied to last 64 generated tokens.
            generated_ids: token IDs generated so far (for rep penalty).
            min_p: minimum-probability sampling (0 = disabled). Tokens with
                probability < min_p * max_prob are filtered. Temperature-
                invariant dynamic truncation (Min-p sampling paper, 2024).
            min_k: Min-k semantic-cliff sampling (0 = disabled). Analyzes
                local shape of sorted logit distribution to find "semantic
                cliffs" — sharp transitions from high-confidence to long-tail.
                Temperature-invariant (ACL 2026, Ding et al.). Range [0, 1]:
                0 = disabled, higher = more aggressive cliff detection.

        Returns:
            next_token tensor of shape (batch, 1).
        """
        if repetition_penalty <= 0:
            raise ConfigurationError("repetition_penalty must be positive")

        # Repetition penalty BEFORE temperature (HF ordering; also applies
        # to greedy argmax). One index_copy instead of a kernel per unique
        # token; clone first since `logits` may be an inference tensor.
        next_logits = logits
        if repetition_penalty != 1.0 and generated_ids:
            next_logits = logits.clone()
            repeated = torch.tensor(
                tuple(set(generated_ids[-64:])), device=logits.device)
            next_logits.index_copy_(
                -1, repeated,
                next_logits.index_select(-1, repeated) / repetition_penalty)
        if temperature <= 0:
            return next_logits.argmax(-1, keepdim=True)
        next_logits = next_logits / temperature

        # DRY penalty: precomputed {token_id: penalty} logit subtraction
        # for tokens that would continue a repeated n-gram suffix.
        if dry_penalties:
            next_logits = _apply_dry(next_logits, dry_penalties)

        # Min-p sampling: filter tokens below min_p * max_prob.
        # Temperature-invariant because it's applied in probability space
        # relative to the top token. Applied early as a coarse filter.
        if min_p > 0.0:
            probs = torch.softmax(next_logits, dim=-1)
            max_prob = probs.max(dim=-1, keepdim=True).values
            threshold = min_p * max_prob
            next_logits = torch.where(
                probs < threshold,
                torch.full_like(next_logits, float("-inf")),
                next_logits,
            )

        # Min-k sampling: detect semantic cliffs in sorted logit distribution.
        # Temperature-invariant — operates on relative logit dynamics, not
        # absolute probabilities. Finds the sharpest transition from
        # high-confidence core to uncertain long-tail and truncates there.
        if min_k > 0.0:
            next_logits = _min_k_filter(next_logits, min_k)

        # Top-k filtering
        if top_k > 0:
            candidate_logits, candidate_ids = torch.topk(
                next_logits, min(top_k, next_logits.shape[-1]), dim=-1)
        else:
            candidate_logits = next_logits
            candidate_ids = torch.arange(
                next_logits.shape[-1], device=logits.device).expand_as(next_logits)
        # Top-p filtering
        if top_p < 1.0:
            candidate_logits, order = torch.sort(
                candidate_logits, descending=True, dim=-1)
            candidate_ids = candidate_ids.gather(-1, order)
            cumulative_probs = torch.cumsum(
                torch.softmax(candidate_logits, dim=-1), dim=-1)
            remove = cumulative_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            candidate_logits = candidate_logits.masked_fill(
                remove, float("-inf"))
        probs = torch.softmax(candidate_logits, dim=-1)
        if seed is not None:
            # DeepInfer seq_seed path — position-keyed hash draw,
            # reproducible across runs and chunkings (bs=1 batch
            # invariance without RNG-order bookkeeping).
            pos = torch.tensor(
                [0 if sample_pos is None else sample_pos],
                dtype=torch.int64, device=probs.device)
            sampled = _hash_multinomial(probs, seed, pos)
        else:
            sampled = torch.multinomial(probs, num_samples=1)
        return candidate_ids.gather(-1, sampled)

    def _eos_token_ids(self, custom_ids=None) -> set[int]:
        # Custom EOS ids MERGE with the defaults — replacing them would
        # silently unstop <|im_end|> etc. (a request passing a lone FIM
        # or reasoning terminator still wants EOS honored).
        token_ids = set(self._default_eos_ids())
        if custom_ids:
            token_ids.update(custom_ids)
        sources = (
            self.tokenizer,
            self.model,
            getattr(self.model, "config", None),
        )
        for source in sources:
            token_id = getattr(source, "eos_token_id", None)
            if isinstance(token_id, (list, tuple, set, frozenset)):
                token_ids.update(token_id)
            elif token_id is not None:
                token_ids.add(token_id)
        return token_ids

    def _default_eos_ids(self) -> frozenset:
        """``_DEFAULT_EOS_TOKEN_IDS`` filtered to ids that are special
        tokens on THIS tokenizer.

        The default set unions every supported model family's eos ids
        (Jamba 2/519, LFM 7, Qwen 151xxx, Llama 128xxx). On a different
        vocab the same integer ids are ordinary BPE tokens — granite:
        2='#', 7='(', 519='ant' — so an unfiltered union terminates
        generation the first time the model emits one (observed: every
        parable AZR proposal died at its first '#'). Keep an id iff this
        tokenizer marks it an added token, or its token string is
        control-looking (<|...|>), covering wrappers without
        get_added_vocab."""
        cache = getattr(self, "_default_eos_cache", None)
        if cache is not None:
            return cache
        keep: set[int] = set()
        added: set[int] | None = None
        try:
            added = set(self.tokenizer.get_added_vocab().values())
        except Exception:
            added = None
        for tid in _DEFAULT_EOS_TOKEN_IDS:
            if added is not None and tid in added:
                keep.add(tid)
                continue
            tok_str = None
            try:
                tok_str = self.tokenizer.convert_ids_to_tokens(tid)
            except Exception:
                try:
                    tok_str = self.tokenizer.decode([tid])
                except Exception:
                    tok_str = None
            if (isinstance(tok_str, str) and len(tok_str) > 4
                    and tok_str.startswith("<|") and tok_str.endswith("|>")):
                keep.add(tid)
        self._default_eos_cache = frozenset(keep)
        return self._default_eos_cache

    def _decode_tokens(
        self, logits, past_kv, params: SamplingParams,
        stop_token_ids, generated_ids=None,
        logits_processor=None, context_ids: list[int] | None = None,
        hidden_observer=None, step_observer=None,
        check_stop: bool = True,
    ):
        generated_ids = generated_ids if generated_ids is not None else []
        dry_ctx = context_ids if context_ids is not None else []
        completed = False
        # R65: suffix sidecar — ingest the prompt, then lift logits +
        # observe each accepted token.  Reset per generation: the table
        # describes THIS context stream, not a persistent store.
        suffix_mem = self._suffix_mem_for(params)
        if suffix_mem is not None:
            suffix_mem.reset_state()
            suffix_mem.feed(dry_ctx)
        # Incremental stop-string matching inside the decode loop —
        # otherwise generate() burns max_new_tokens and truncates the
        # decoded text after the fact (wasted decode + leaked tokens
        # when a stop string appears mid-generation).  check_stop=False
        # for callers (generate_stream) that already run a cumulative
        # decode + find() per step — a second matcher would decode the
        # tail twice per token.
        stop_matcher = (
            _StopMatcher(self.tokenizer, params.stop,
                         params.skip_special_tokens)
            if params.stop and check_stop else None)
        _loop_last = 0
        _sup_t = None
        # Zero-overhead scheduling (plan 4.6 + DeepInfer ZOS): each
        # step's forward launches BEFORE the .item() sync, so stop
        # checks/observers overlap GPU work.  Hybrid models snapshot
        # their mutable recurrent buffers per step so a stop can undo
        # the speculative forward (see StandardDecoding for the same
        # pattern); pure-attention and dict-presents (mamba) models
        # need no snapshot — the pending results are just discarded.
        _defer_snap = self.model is not None and any(
            callable(getattr(h, "snapshot_state", None))
            or any(getattr(h, a, None) is not None
                   for a in _MUTABLE_RECURRENT_ATTRS)
            for h in _spec_state_holders(self.model))
        try:
            for _ in range(params.max_new_tokens):
                # Cooperative abort (Phase 6b): request_cancel() sets the
                # flag; break with the partial sequence like an EOS stop.
                if getattr(self, "_gen_cancel", False):
                    break
                raw_logits = logits[:, -1, :]
                next_logits = raw_logits

                # Constrained decoding: apply logits processor BEFORE sampling
                if logits_processor is not None:
                    next_logits = logits_processor(next_logits, generated_ids)
                # GPU-side structural ban — one index_fill per step, no
                # Python callback + no generated_ids D2H round-trip.
                if params.suppress_ids:
                    if _sup_t is None:
                        _sup_t = torch.tensor(
                            params.suppress_ids, dtype=torch.long,
                            device=next_logits.device)
                    next_logits = next_logits.index_fill(
                        -1, _sup_t, float("-inf"))
                if suffix_mem is not None:
                    next_logits = next_logits + suffix_mem.lift_last(
                        device=next_logits.device, dtype=next_logits.dtype)

                dry_pen = (
                    _dry_penalties(
                        dry_ctx + generated_ids, params.dry_penalty_last_n,
                        params.dry_allowed_length, params.dry_multiplier,
                        params.dry_base)
                    if params.dry_multiplier > 0.0 else None
                )
                next_token = self._sample_next_token(
                    next_logits, params.temperature, params.top_k,
                    params.top_p, params.repetition_penalty, generated_ids,
                    params.min_p, params.min_k, dry_penalties=dry_pen,
                    seed=params.seed,
                    sample_pos=len(dry_ctx) + len(generated_ids))

                # Launch forward(N+1) BEFORE the .item() sync — the
                # D2H + bookkeeping below overlaps this GPU step.  A
                # break discards _pend_* and restores _snap.
                _snap = _spec_snapshot_recurrent(self.model) \
                    if _defer_snap else None
                with torch.inference_mode():
                    kw = {"past_key_values": past_kv, "use_cache": True}
                    if hidden_observer is not None:
                        kw["return_hidden"] = True
                    _pend = self.model(next_token, **kw)
                    _pend_logits, _pend_kv = unpack_output_with_kv(_pend)

                token_id = next_token.item()
                generated_ids.append(token_id)
                if suffix_mem is not None:
                    suffix_mem.feed_one(token_id)
                # Verbatim-loop detection: checked every 16 tokens past
                # 64 generated; ~O(49k) int compares amortized — free.
                if (params.loop_detect
                        and len(generated_ids) >= 64
                        and len(generated_ids) - _loop_last >= 16):
                    _loop_last = len(generated_ids)
                    _p = _repeat_cycle_period(generated_ids)
                    if _p is not None:
                        self._log(
                            f"[loop-stop] verbatim cycle period={_p} "
                            f"after {len(generated_ids)} tokens")
                        break
                if step_observer is not None:
                    # Raw (pre-processor, pre-temperature) logits + the
                    # actually-sampled id — logprobs capture needs both.
                    step_observer(raw_logits, token_id)
                is_eos = token_id in stop_token_ids
                is_stop = False
                if not is_eos and stop_matcher is not None:
                    is_stop = stop_matcher.push(token_id)
                should_stop = is_eos or is_stop
                # 3-tuple: stop-string tokens must stay in the caller's
                # output (post-hoc find() trims the full stop text —
                # dropping the completing token would orphan its head);
                # EOS tokens are dropped to match StandardDecoding.
                try:
                    yield next_token, should_stop, is_eos
                except GeneratorExit:
                    _defer_restore_recurrent(_snap)
                    raise
                if should_stop:
                    _defer_restore_recurrent(_snap)
                    break

                # Crash recovery: checkpoint generation + KV snapshot.
                # _safe_decode_ids is O(n) — only run it on the same
                # %32 boundary checkpoint_generation writes at, otherwise
                # detokenization alone is O(n^2) across the generation.
                n_gen = len(generated_ids)
                if hasattr(self, '_recovery') and self._recovery.enabled:
                    if n_gen % _RECOVERY_CKPT_EVERY == 0:
                        partial = self._safe_decode_ids(
                            generated_ids, skip_special_tokens=False)
                        self._recovery.checkpoint_generation(
                            "", partial, n_gen)  # prompt filled by caller
                    self._recovery.snapshot_kv_cache(n_gen)

                # Commit the already-finished forward — logits/KV were
                # produced while the CPU did the stop checks above.
                logits = _pend_logits
                # R60 live bridge: give the active KV strategy a
                # chance to compact the per-layer (k, v) tuples
                # (throttled inside the helper — ~zero cost when the
                # cache is under its watermark).
                past_kv = self._maybe_compact_past_kv(_pend_kv)
                if hidden_observer is not None:
                    # hidden of the just-consumed token (the state that
                    # will produce the next logits); generated_ids
                    # already includes it — ForgeGate conv/doom probes
                    # score exactly this per-step hidden.
                    hidden_observer(_pend[-1][0, -1], generated_ids)
            completed = True
        finally:
            # Only publish last-KV/logits on normal completion — an
            # aborted or crashed generator would leak a half-generated
            # sequence's state into the next request reading them.
            if completed and self.model is not None:
                self.model._forge_last_kv = past_kv
                self.model._forge_last_logits = logits

    def _build_xgrammar_processor(self, schema: dict):
        """Build an XGrammar logits processor from a JSON schema.

        Creates an :class:`XGrammarConstrainer` compiled with the given
        schema and returns a closure compatible with the
        ``logits_processor`` parameter of ``_decode_tokens``.

        The closure signature is ``(logits, generated_ids) -> logits``,
        matching the existing logits-processor pattern.  At each call:

        1. If ``generated_ids`` is non-empty, the constrainer's FSM is
           advanced with the last generated token (reflecting the token
           selected in the *previous* step).  On the first call the FSM
           is at its initial state (set by ``compile_json`` → ``reset``).
        2. A boolean mask ``(vocab_size,)`` is obtained from
           ``constrainer.get_mask``.
        3. Disallowed tokens are masked to ``-inf``.
        4. The modified logits are returned for sampling.

        Args:
            schema: JSON schema dict (e.g. ``{"type": "object", ...}``).

        Returns:
            A callable ``logits_processor(logits, generated_ids) -> logits``.
        """
        from forge.engine.structured import XGrammarConstrainer

        vocab_size = getattr(self.config, "vocab_size", None)
        if vocab_size is None:
            # Fallback: derive from the model's embedding/output layer.
            vocab_size = getattr(self.model, "vocab_size", 65536)
        constrainer = XGrammarConstrainer(vocab_size, self.tokenizer)
        constrainer.compile_json(schema)

        def logits_processor(logits, generated_ids):
            # Advance the FSM with the last generated token (if any).
            # On the first call generated_ids is empty → FSM stays at START.
            if generated_ids:
                constrainer.advance(generated_ids[-1])
            # Get the allowed-token mask for the current FSM state.
            mask = constrainer.get_mask(
                generated_ids[-1] if generated_ids else 0)
            mask = mask.to(logits.device)
            # Mask out disallowed tokens (set to -inf).
            if logits.dim() > 1:
                # (batch, vocab) — broadcast mask across batch dim.
                logits = logits.masked_fill(
                    ~mask.unsqueeze(0), float("-inf"))
            else:
                logits = logits.masked_fill(~mask, float("-inf"))
            return logits

        return logits_processor

    @torch.no_grad()
    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for the input text.

        Uses the model's last hidden state (mean-pooled) as the embedding.
        Falls back to a hash-based pseudo-embedding if the model doesn't
        expose hidden states.
        """
        ids = self.tokenizer(text, return_tensors="pt",
                             truncation=True, max_length=512).input_ids.to(self.device)
        # A no-cache forward still resets live conv/recurrent buffers —
        # serialize against in-flight generation.
        with self._gen_lock, torch.inference_mode():
            out = self.model(ids, use_cache=False, return_hidden=True)
            # return_hidden puts hidden LAST in every tuple shape:
            # (logits, loss, hidden) — use_cache=False — or
            # (logits, loss, presents, hidden) — use_cache=True.
            # The old len>=4 / out[3] check missed the 3-tuple form and
            # silently pooled LOGITS into the "embedding".
            if isinstance(out, tuple):
                hidden = out[-1] if len(out) >= 3 else out[0]
            elif hasattr(out, 'last_hidden_state'):
                hidden = out.last_hidden_state
            else:
                # Fallback: use logits as pseudo-embedding
                hidden = out.logits
            if hidden.dim() != 3:
                # Degenerate return (e.g. loss scalar) — fall back to
                # logits rather than crashing mean(dim=0) on a 0-d tensor.
                hidden = out[0] if isinstance(out, tuple) else out.logits
            # Mean-pool over sequence dimension
            emb = hidden[0].float().mean(dim=0)
            # L2 normalize
            emb = emb / emb.norm().clamp(min=1e-8)
        return emb.cpu().tolist()

    @torch.no_grad()
    def rerank(self, query: str, document: str) -> float:
        """Score the relevance of a document to a query.

        Uses cross-attention scoring: concatenates query + document,
        runs a forward pass, and uses the final hidden state's cosine
        similarity between query and document segments as the relevance score.
        """
        # Simple approach: embed both and compute cosine similarity
        q_emb = torch.tensor(self.embed(query), device=self.device)
        d_emb = torch.tensor(self.embed(document), device=self.device)
        score = torch.cosine_similarity(q_emb.unsqueeze(0), d_emb.unsqueeze(0)).item()
        return score

    def decide(self, state, questions: dict, context_limit: int | None = None,
               max_batch: int = 32, scorer=None) -> dict:
        """System One-style typed decisions (TypeSafe API-compatible).

        Evaluates typed questions (noul / choice / score) against ``state``
        via candidate-continuation scoring — single forward passes, no
        generation, no parsing.

        When ``scorer`` (a DecisionScorer, or one loaded via
        ``load_decision_scorer``) is present, candidate probabilities come
        from the trained verifier head — calibrated Tier-1.  Otherwise
        probabilities are raw LM softmax values: consistent within a
        question but NOT calibrated.

        Args:
            state: text or JSON object the questions are about.
            questions: {key: {"type": "noul"|"choice"|"score",
                              "instructions"?, "criteria"?}} — see
                forge/engine/decide.py for the wire contract.
            context_limit: max prompt tokens per question (state is
                truncated to fit). Default 8192.
            max_batch: candidate rows per forward pass.
            scorer: DecisionScorer override (defaults to the engine's
                loaded scorer, if any).

        Returns:
            {"model": "", "answers": {...},
             "usage": {"billing_units": n, "input_tokens": n,
                       "output_tokens": 0}}
        """
        # _gen_lock held for the whole batch: the model keeps mutable
        # per-layer state that concurrent forwards would corrupt.
        scorer = scorer if scorer is not None else getattr(
            self, "_decision_scorer", None)
        with self._gen_lock:
            self._require_awake()
            evaluator = getattr(self, "_system_one", None)
            if evaluator is None or evaluator.max_batch != max_batch:
                from .decide import SystemOneEvaluator
                evaluator = SystemOneEvaluator(
                    self.model, self.tokenizer, self.device,
                    max_batch=max_batch)
                self._system_one = evaluator
            evaluator.scorer = scorer
            return evaluator.evaluate(
                state, questions, context_limit=context_limit)

    def load_decision_scorer(self, path: str) -> None:
        """Load a trained DecisionScorer for calibrated decide() calls."""
        from .decision_head import DecisionScorer
        self._decision_scorer = DecisionScorer.load(path, self.device)

    def load_gate_probes(self, path: str) -> None:
        """Load the ForgeGate probe bundle (route/doom/convergence)."""
        from .gated import GateProbes
        self._gate_probes = GateProbes.load(path, self.device)

    def generate_gated(self, question: str, cfg=None,
                       return_result: bool = False):
        """ForgeGate cascade: route -> monitored direct -> escalate ->
        convergence-exit think. Requires load_gate_probes() first.

        Chat-mode fast path: wraps `question` in the chat template the
        probes were trained on. Returns GateResult (or its text)."""
        if getattr(self, '_gate_probes', None) is None:
            raise ConfigurationError(
                "generate_gated requires load_gate_probes(path) first")
        from .gated import GatedDecoder
        dec = GatedDecoder(self.model, self.tokenizer, self.device,
                           self._gate_probes, cfg)
        res = dec.generate(question)
        return res if return_result else res.text

    @torch.no_grad()
    def generate_raw(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 1.0,
        top_k: int = 80,
        repetition_penalty: float = 1.05,
        logits_processor=None,
        eos_token_ids: list[int] | None = None,
        skip_special_tokens: bool = False,
        min_p: float = 0.0,
        min_k: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = 512,
        json_schema: dict | None = None,
        seed: int | None = None,
        suppress_ids: list[int] | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Generate text with raw control — for self-play / agentic loops.

        Unlike ``generate()``, this method:
          - Supports a ``logits_processor`` callback for constrained decoding
            (e.g. xgrammar bitmask for tool-call JSON).
          - Returns the decoded string with configurable ``skip_special_tokens``
            (self-play needs special tokens preserved for tool-call parsing).
          - Does NOT do prefix caching or finish_sentence extension (the
            agentic loop manages its own stopping logic).
          - Uses the active KV cache strategy + Triton conv + torch.compile
            if activated on the engine.

        Args:
            prompt: input prompt string
            max_new_tokens: max tokens to generate
            temperature: sampling temperature (0 = greedy)
            top_p: nucleus sampling threshold
            top_k: top-k sampling
            repetition_penalty: repetition penalty
            logits_processor: optional callback ``(logits, token_ids) -> logits``
                called BEFORE top-k/temperature. Use for grammar constraints.
            eos_token_ids: custom EOS token IDs to stop on. If None, uses
                {7, 151643, 151645} (LFM2.5 + Qwen2.5 defaults).
            skip_special_tokens: if True, strips special tokens from output.
                Self-play needs False to preserve tool-call markers.
            min_p: Min-p sampling threshold (0 = disabled).
            min_k: Min-k semantic-cliff sampling (0 = disabled).
            suppress_ids: optional token ids forced to -inf every step —
                GPU-side structural ban (special/control tokens) without
                a per-step Python logits_processor callback.
            stop: optional stop strings — output ends at the earliest
                occurrence (same semantics as ``generate``).
            json_schema: Optional JSON schema dict for constrained decoding.
                When provided (and logits_processor is None), an
                XGrammarConstrainer is built and used as the logits
                processor to mask tokens that would produce schema-invalid
                JSON. If both json_schema and logits_processor are given,
                json_schema takes precedence.

        Returns:
            Decoded string of generated tokens (not including prompt).
        """
        self._require_awake()
        params = SamplingParams(
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty, min_p=min_p,
            min_k=min_k, dry_multiplier=dry_multiplier, dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            skip_special_tokens=skip_special_tokens, seed=seed,
            suppress_ids=suppress_ids, stop=stop)
        self._validate_generation_params(prompt, params)
        self._check_vram_and_offload_if_needed()
        self.hotswap.apply_pending()

        # Build XGrammar logits processor from JSON schema if provided.
        # Takes precedence over a caller-supplied logits_processor.
        if json_schema is not None:
            logits_processor = self._build_xgrammar_processor(json_schema)

        def _run():
            ids = self._tokenize(prompt)
            eos_set = self._eos_token_ids(eos_token_ids)
            generated_ids: list[int] = []

            logits, past_kv = self._prefill(ids)
            for _ in self._decode_tokens(
                logits, past_kv, params, eos_set, generated_ids,
                logits_processor,
                context_ids=ids[0].tolist(),
            ):
                pass

            self._record_generation(len(generated_ids))
            return self._safe_decode_ids(generated_ids, skip_special_tokens)

        with self._gen_lock:
            self._gen_cancel = False  # clear a stale abort flag at entry
            return self._generate_with_oom_recovery(_run)

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 80,
        repetition_penalty: float = 1.05,
        skip_special_tokens: bool = True,
        logits_processor=None,
        eos_token_ids: list[int] | None = None,
        min_p: float = 0.0,
        min_k: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = 512,
        stop: list[str] | None = None,
        hidden_observer=None,
        seed: int | None = None,
        loop_detect: bool = True,
    ) -> Iterator[str]:
        """Token-by-token streaming generator.

        Yields decoded text chunks (one per generated token) as they are
        produced, enabling true token-level SSE streaming with low
        time-to-first-token.

        Mirrors :meth:`generate_raw` decoding logic but yields each token's
        decoded text incrementally instead of collecting all tokens first.

        Args:
            logits_processor: optional callback ``(logits, token_ids) -> logits``
                called BEFORE top-k/temperature. Use for grammar constraints.
            eos_token_ids: custom EOS token IDs to stop on. If None, uses
                {7, 151643, 151645} (LFM2.5 + Qwen2.5 defaults).
            min_p: Min-p sampling threshold (0 = disabled).
            min_k: Min-k semantic-cliff sampling (0 = disabled).
            dry_multiplier: DRY n-gram repetition penalty (0 = disabled).
            stop: optional stop strings — output ends at the earliest
                occurrence (OpenAI semantics, same as ``generate``).
                Matching holds back up to ``max(len(s))`` decoded chars so
                a stop string spanning chunks is still caught.
        """
        self._require_awake()
        params = SamplingParams(
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty, min_p=min_p,
            min_k=min_k, dry_multiplier=dry_multiplier, dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n, stop=stop,
            skip_special_tokens=skip_special_tokens, seed=seed,
            loop_detect=loop_detect)
        self._validate_generation_params(prompt, params)
        self._check_vram_and_offload_if_needed()
        self.hotswap.apply_pending()

        # Note: OOM recovery wraps the entire generator, but since generators
        # can't be retried mid-yield, we wrap the setup + first yield.
        # If OOM occurs, the generator raises GenerationOOMError.
        #
        # _gen_lock is held for the WHOLE iteration (acquired on first
        # next(), released on close/exhaustion) — the model's mutable
        # conv/recurrent state must not interleave with another request.
        # Callers that stop early should close() the generator.
        self._gen_lock.acquire()
        try:
            self._gen_cancel = False  # clear a stale abort flag at entry
            ids = self._tokenize(prompt)
            eos_set = self._eos_token_ids(eos_token_ids)
            generated_ids: list[int] = []

            # Stop-string holdback: never emit the last ``holdback``
            # decoded chars until a stop check passes — a match may start
            # inside that tail (stop strings can span token boundaries).
            holdback = (max((len(s) for s in stop if s), default=0)
                        if stop else 0)
            emitted = 0  # chars of decoded text already yielded
            text = ""

            logits, past_kv = self._prefill(ids)
            for _next_token, _stop, _eos in self._decode_tokens(
                logits, past_kv, params, eos_set, generated_ids,
                logits_processor,
                context_ids=ids[0].tolist(),
                hidden_observer=hidden_observer,
                check_stop=False,  # cumulative find() below covers it
            ):
                # Cumulative decode — decoding each token alone turns
                # multi-byte UTF-8 sequences split across BPE tokens into
                # \ufffd mojibake; decoding the running id list keeps
                # partial sequences intact.  (generated_ids is appended
                # inside _decode_tokens.)
                text = self._safe_decode_ids(
                    generated_ids, skip_special_tokens)
                if stop:
                    cut = -1
                    for s in stop:
                        if not s:
                            continue
                        idx = text.find(s)
                        if idx != -1 and (cut == -1 or idx < cut):
                            cut = idx
                    if cut != -1:
                        if cut > emitted:
                            yield text[emitted:cut]
                        return
                avail = len(text) - holdback
                if avail > emitted:
                    yield text[emitted:avail]
                    emitted = avail
            if len(text) > emitted:
                yield text[emitted:]

            self._record_generation(len(generated_ids))
        except torch.cuda.OutOfMemoryError as e:
            self._clear_cuda_cache()
            vram = self.vram_usage() if self.device.type == "cuda" else {}
            raise GenerationOOMError(
                f"OOM during streaming generation: {e}",
                context={"vram": vram},
                suggestion=("Use generate_raw() instead of generate_stream() "
                            "for OOM recovery, or reduce max_new_tokens."),
            ) from e
        finally:
            # Free per-request decode captures — they pin the request's
            # full KV on the model until the next request clears them.
            if self.model is not None:
                self.model._forge_last_kv = None
                self.model._forge_last_logits = None
                self.model._forge_prefill_kv = None
            self._kv2_drop_lookahead()
            self._gen_lock.release()

    def _record_generation(self, n_gen: int):
        """Update generation counters (shared by all generate methods)."""
        self.generation_count += 1
        self.total_tokens_generated += n_gen

    def _validate_generation_params(self, prompt: str,
                                    params: SamplingParams):
        """Validate generation parameters before starting.

        Raises ``ConfigurationError`` or ``GenerationError`` on invalid input.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ConfigurationError("prompt must be a non-empty string")
        if params.max_new_tokens <= 0:
            raise ConfigurationError(
                f"max_new_tokens must be positive, got {params.max_new_tokens}")
        if params.max_new_tokens > 100_000:
            raise ConfigurationError(
                f"max_new_tokens={params.max_new_tokens} is unreasonably large "
                f"(max 100000)", suggestion="Use a smaller value or add a timeout.")
        if not (0 <= params.temperature <= 2.0):
            raise ConfigurationError(
                f"temperature must be in [0, 2.0], got {params.temperature}")
        if not (0 < params.top_p <= 1.0):
            raise ConfigurationError(
                f"top_p must be in (0, 1.0], got {params.top_p}")
        # top_k=0 disables the top-k filter (llama.cpp/HF convention);
        # only negatives are invalid — the samplers already gate on >0.
        if params.top_k < 0:
            raise ConfigurationError(
                f"top_k must be >= 0 (0 disables), got {params.top_k}")
        if params.repetition_penalty <= 0:
            raise ConfigurationError(
                f"repetition_penalty must be positive, got {params.repetition_penalty}")
        if not (0 <= params.min_p <= 1.0):
            raise ConfigurationError(
                f"min_p must be in [0, 1.0], got {params.min_p}")
        if not (0 <= params.min_k <= 1.0):
            raise ConfigurationError(
                f"min_k must be in [0, 1.0], got {params.min_k}")
        if params.dry_multiplier < 0:
            raise ConfigurationError(
                f"dry_multiplier must be >= 0, got {params.dry_multiplier}")

        # Check prompt length vs model max_seq_len (warn, don't block —
        # tokenizer may handle truncation, and estimate is rough)
        # With infinite context mode, the limit is the KV cache budget
        # (adjustable via hotswap.set_context_limit()).
        max_seq = self.hotswap.current.max_context_tokens
        est_prompt_tokens = len(prompt) // 4
        if est_prompt_tokens > max_seq and not self.hotswap.current.infinite_context:
            self._log(
                f"Prompt ~{est_prompt_tokens} tokens may exceed max_seq_len "
                f"({max_seq}). Generation may truncate.",
                level="warn")

    def _generate_with_oom_recovery(self, generate_fn, *args, **kwargs):
        """Wrap a generation function with OOM detection and auto-degradation.

        If ``torch.cuda.OutOfMemoryError`` is raised during generation, this
        attempts recovery by:
          1. Clearing CUDA cache and retrying
          2. Reducing KV bits to 4 and switching to S4R cache
          3. Switching to CPU offload KV cache
          4. Giving up with a helpful error message
        """
        try:
            return self._generate_oom_ladder(generate_fn, *args, **kwargs)
        finally:
            # A request that ended inside the KV lookahead window must not
            # leave capture hooks (and pinned prompt activations) behind.
            self._kv2_drop_lookahead()

    def _generate_oom_ladder(self, generate_fn, *args, **kwargs):
        if self.device.type != "cuda":
            return generate_fn(*args, **kwargs)

        try:
            return generate_fn(*args, **kwargs)
        except torch.cuda.OutOfMemoryError as e:
            self._log(f"OOM during generation: {e}", level="error")
            self._clear_cuda_cache()

            # Attempt 1: retry after cache clear
            try:
                self._log("Retrying after CUDA cache clear...")
                return generate_fn(*args, **kwargs)
            except torch.cuda.OutOfMemoryError:
                pass

            # Attempt 2: switch to beacon — a LIVE compaction strategy
            # (AUDIT A2: s4r/cpu_offload are dormant — swapping the
            # bookkeeping object never touched the real past_kv, so the
            # old retry ladder was a placebo. beacon's compact_past_kv
            # actually shrinks decode KV on watermark crossings).
            # Snapshot ALL state _activate_kv_cache touches so a failed
            # retry restores a consistent engine (EC-114).
            old_kv = self.kv_cache
            old_bits = self._active_kv_bits
            old_name = self._active_kv_cache_name
            try:
                self._log("Retrying with beacon KV compaction...")
                self._activate_kv_cache("beacon", None)
                result = generate_fn(*args, **kwargs)
                self._kv_downgrade = {"from": old_name, "to": "beacon",
                                      "reason": "oom_recovery"}
                self._log("OOM recovery successful (beacon compaction) — "
                          "engine now on the downgraded KV strategy; "
                          "recorded in stats(). kv_downgrade", level="warn")
                return result
            except torch.cuda.OutOfMemoryError:
                self.kv_cache = old_kv
                self._active_kv_bits = old_bits
                self._active_kv_cache_name = old_name

            # All recovery attempts failed
            vram = self.vram_usage()
            raise GenerationOOMError(
                f"Out of memory after all recovery attempts. "
                f"VRAM: {vram['used_gb']:.1f}/{vram['total_gb']:.1f} GB used.",
                context={"vram_used_gb": vram["used_gb"],
                         "vram_total_gb": vram["total_gb"],
                         "model": getattr(self.config, "name", "unknown")},
                suggestion=("Try engine.sleep(1) to offload weights to CPU, "
                            "or use quantize='int4' for 4x weight compression.")
            ) from e

    def _safe_decode_ids(self, token_ids: list[int],
                         skip_special_tokens: bool = True) -> str:
        """Decode token IDs, clamping to tokenizer vocab range.

        The model vocab may be larger than the tokenizer vocab (e.g. padding
        for tensor-parallel alignment). This clamps out-of-range IDs to the
        last valid token before decoding, preventing IndexError.

        Shared by ``generate_raw`` and ``generate_stream``.
        """
        tok_vocab = len(self.tokenizer)
        # Clamp BOTH ends — negative ids used to pass straight through to
        # decode() (C++ tokenizer treats -1 as a giant unsigned id →
        # mojibake or a native crash).
        safe_ids = [
            t if 0 <= t < tok_vocab else (0 if t < 0 else tok_vocab - 1)
            for t in token_ids
        ]
        return self.tokenizer.decode(
            safe_ids, skip_special_tokens=skip_special_tokens)

    def _record_output(self, prompt, result, n_gen, gen_ms, temperature):
        """Record output + timing event for diagnostics."""
        kv_cache_info = self.kv_cache.info() if self.kv_cache else {}
        self.outputs.record(
            prompt, result, n_gen, gen_ms, temperature=temperature,
            kv_cache=kv_cache_info.get("name", kv_cache_info.get("type", "none")),
            decoding=self.decoding.name,
        )
        self.events.log(f"generate: {n_gen} tokens in {gen_ms:.0f}ms",
                        source="engine", level="profile",
                        tokens=n_gen, time_ms=round(gen_ms, 1),
                        tok_s=round(n_gen / (gen_ms / 1000), 1) if gen_ms > 0 else 0)

    @torch.no_grad()
    def _chunked_prefill(self, ids: torch.Tensor, chunk_size: int = 512,
                         past_kv=None) -> tuple:
        """Chunked prefill: process prompt in chunks, mixing with decode.

        vLLM V1 / SGLang-style chunked prefill splits long prompts into
        chunks and processes them incrementally, interleaving with decode
        steps from other requests. This prevents a single long prompt from
        blocking the batch.

        Args:
            ids: full prompt token ids [1, seq_len]
            chunk_size: tokens per prefill chunk (default 512)
            past_kv: optional existing KV cache to extend

        Returns:
            (logits, past_kv) after processing all chunks
        """
        seq_len = ids.shape[1]
        capture = (self._kv2_activation_capture_begin(seq_len, ids.shape[0])
                   if past_kv is None else None)
        try:
            if seq_len <= chunk_size:
                # Short prompt — single pass
                with torch.inference_mode():
                    out = self.model(ids, past_key_values=past_kv,
                                     use_cache=True, logits_last_only=True)
                    logits, past_kv = unpack_output_with_kv(out)
                self._kv2_activation_capture_finish(capture, past_kv)
                past_kv = self._maybe_compact_past_kv(
                    past_kv, force=True)
                return logits, past_kv

            # Process in chunks
            offset = 0
            kv = past_kv
            logits = None
            with torch.inference_mode():
                while offset < seq_len:
                    end = min(offset + chunk_size, seq_len)
                    chunk = ids[:, offset:end]
                    out = self.model(chunk, past_key_values=kv,
                                     use_cache=True, logits_last_only=True)
                    logits, kv = unpack_output_with_kv(out)
                    offset = end
        except BaseException:
            if capture is not None:
                capture.close()
            raise
        self._kv2_activation_capture_finish(capture, kv)
        # R60: compact once after the last chunk lands — long
        # chunked prompts can exceed the strategy budget mid-prefill.
        kv = self._maybe_compact_past_kv(kv, force=True)
        # Return logits from the last chunk (last position)
        return logits, kv

    def _decode_with_kv(self, ids, logits, past_kv,
                        params: SamplingParams):
        """Standard autoregressive decode from existing KV cache state.

        Used by prefix cache fast path: prefill already done, just decode.
        """
        eos_set = self._eos_token_ids()
        generated_ids: list[int] = []
        generated_tokens = []

        for next_token, _stop, is_eos in self._decode_tokens(
            logits, past_kv, params, eos_set, generated_ids,
            context_ids=ids[0].tolist(),
        ):
            if not is_eos:
                generated_tokens.append(next_token)

        if not generated_tokens:
            return ids
        return torch.cat([ids, *generated_tokens], dim=-1)

    # Token IDs for natural stopping points (Qwen2.5)
    def _get_stop_tokens(self) -> set[int]:
        """Get token IDs that indicate natural sentence/code boundaries."""
        if self._stop_tokens is not None:
            return self._stop_tokens
        tok = self.tokenizer
        stops = self._eos_token_ids()
        for text in [".", "!", "?", ".\n", "!\n", "?\n", ".\"", "!", "?",
                     "```\n", "```\n\n", ")\n", ")\n\n", "}\n", "}\n\n"]:
            ids = tok.encode(text, add_special_tokens=False)
            if ids:
                stops.add(ids[-1])
        self._stop_tokens = stops
        return stops

    @torch.no_grad()
    def _extract_logprobs(self, prompt_ids: torch.Tensor,
                          output_ids: torch.Tensor,
                          logprobs: int | None,
                          prompt_logprobs: int | None,
                          captured_steps: list[dict] | None = None) -> dict:
        """Extract token logprobs for OpenAI API compatibility.

        ``captured_steps`` carries per-step records made during decode by
        ``step_observer`` (raw logits + sampled id) — the normal path, so
        extraction costs zero extra forwards.  Legacy callers passing
        ``None`` fall back to re-running generation; on memory models the
        re-run is wrapped in a journal mark + ``revert_since`` so the
        model's live memory is restored afterwards (forward() learns).

        Returns dict with:
          - content: list of {token, logprob, bytes, top_logprobs} per
            generated token (up to ``logprobs`` top alternatives each)
          - prompt: list of {token, logprob, bytes, top_logprobs} per
            prompt token (up to ``prompt_logprobs`` alternatives each)
        """
        prompt_len = prompt_ids.shape[1]
        gen_ids = output_ids[0, prompt_len:]

        content_logprobs = []
        prompt_lp = []

        def _lp_entry(token_id: int, logprob: float) -> dict:
            # OpenAI logprobs contract: "bytes" is the UTF-8 byte list of
            # the token's text — the old code emitted the token id.
            tok = self.tokenizer.decode([token_id])
            return {"token": tok, "logprob": logprob,
                    "bytes": list(tok.encode("utf-8"))}

        # Memory models learn on every forward — journaled writes are
        # undone via revert_since; predict-only pushes leave no journal
        # entries, so the stream scalars are snapshotted directly too
        # (ring/H bytes are position-keyed and unreachable once _count
        # is restored — documented harmless in _undo_entry).
        mem = _is_memory_model(self.model)
        saved = None
        if mem and hasattr(self.model, "journal"):
            saved = {"mark": len(self.model.journal.entries),
                     "count": self.model._count,
                     "c": self.model._c.clone(),
                     "proto": self.model._proto.clone()}
            if self.model._gpu:
                saved["pos_g"] = self.model._pos_g.clone()
        try:
            with torch.inference_mode():
                # Prompt logprobs: one forward pass over the prompt
                if prompt_logprobs is not None and prompt_logprobs > 0:
                    out = self.model(prompt_ids, use_cache=False)
                    logits = out[0] if isinstance(out, tuple) else out.logits
                    log_probs = F.log_softmax(logits[0].float(), dim=-1)
                    for i in range(min(prompt_len, len(log_probs))):
                        token_id = prompt_ids[0, i].item()
                        lp = log_probs[i, token_id].item()
                        top_n = min(prompt_logprobs, log_probs.shape[-1])
                        top_vals, top_ids = log_probs[i].topk(top_n)
                        top_lp = [
                            _lp_entry(tid.item(), lp_val.item())
                            for tid, lp_val in zip(top_ids, top_vals)
                        ]
                        prompt_lp.append(
                            {**_lp_entry(token_id, lp),
                             "top_logprobs": top_lp})

                if logprobs is not None and logprobs > 0 and len(gen_ids) > 0:
                    if captured_steps is not None:
                        # Zero-cost path: logits were recorded at decode.
                        for st in captured_steps[:len(gen_ids)]:
                            top_lp = [
                                _lp_entry(tid, lv)
                                for tid, lv in zip(st["top_ids"],
                                                   st["top_vals"])
                            ]
                            content_logprobs.append(
                                {**_lp_entry(st["token_id"],
                                             st["token_lp"]),
                                 "top_logprobs": top_lp})
                    else:
                        # Legacy: re-run generation for per-step logits.
                        ids = prompt_ids.clone()
                        past_kv = None
                        for step in range(min(len(gen_ids), output_ids.shape[1] - prompt_len)):
                            with torch.inference_mode():
                                if past_kv is not None:
                                    out = self.model(ids[:, -1:], past_key_values=past_kv, use_cache=True, logits_last_only=True)
                                else:
                                    out = self.model(ids, use_cache=True, logits_last_only=True)
                                logits = out[0] if isinstance(out, tuple) else out.logits
                                past_kv = out[2] if isinstance(out, tuple) and len(out) > 2 else out.past_key_values
                            log_probs = F.log_softmax(logits[0, -1].float(), dim=-1)
                            token_id = gen_ids[step].item()
                            lp = log_probs[token_id].item()
                            top_n = min(logprobs, log_probs.shape[-1])
                            top_vals, top_ids = log_probs.topk(top_n)
                            top_lp = [
                                _lp_entry(tid.item(), lp_val.item())
                                for tid, lp_val in zip(top_ids, top_vals)
                            ]
                            content_logprobs.append(
                                {**_lp_entry(token_id, lp),
                                 "top_logprobs": top_lp})
                            ids = torch.cat([ids, gen_ids[step:step+1].unsqueeze(0)], dim=1)
        finally:
            if saved is not None:
                # Undo the scoring-pass writes — restore live memory to
                # exactly its pre-extraction state.
                n_new = len(self.model.journal.entries) - saved["mark"]
                if n_new > 0:
                    self.model.revert_since(n_new)
                self.model._count = saved["count"]
                self.model._c.copy_(saved["c"])
                self.model._proto.copy_(saved["proto"])
                if "pos_g" in saved:
                    self.model._pos_g.copy_(saved["pos_g"])

        return {"content": content_logprobs, "prompt": prompt_lp}

    def _finish_to_stop(self, output_ids, prompt_len,
                        params: SamplingParams, extra_budget=32,
                        past_kv=None):
        """Continue generation until a natural stopping point or extra_budget.

        If past_kv is provided (captured from the decoding step), skips the
        expensive full-sequence re-run and continues directly from the last state.
        Otherwise falls back to a full prefill to recover KV cache state.
        """
        stop_tokens = self._get_stop_tokens()
        generated_ids = output_ids[0, prompt_len:].tolist()

        # The decode loop already consumed the last emitted token into
        # past_kv — its next-position logits were captured alongside.
        # Re-feeding the token would append its KV a second time
        # (duplicate position → corrupted continuation).
        last_logits = getattr(self.model, "_forge_last_logits", None)
        if past_kv is not None and last_logits is not None:
            logits = last_logits
        elif _is_memory_model(self.model) and \
                hasattr(self.model, "_predict"):
            # Memory models already learned every generated token during
            # decode — a re-prefill would double-ingest the whole sequence
            # into live memory.  The next-token distribution comes
            # straight from the current sketch at zero cost.
            with torch.inference_mode():
                logits = self.model._predict()[None, None, :]
        else:
            logits, past_kv = self._prefill(output_ids)

        budget_params = dataclasses.replace(
            params, max_new_tokens=extra_budget)
        generated_tokens = [
            next_token
            for next_token, _stop, _eos in self._decode_tokens(
                logits, past_kv, budget_params, stop_tokens, generated_ids,
                context_ids=output_ids[0, :prompt_len].tolist(),
            )
        ]
        if not generated_tokens:
            return output_ids
        return torch.cat([output_ids, *generated_tokens], dim=-1)


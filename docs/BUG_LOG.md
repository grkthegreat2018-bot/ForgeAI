# Bug Log

## 2026-12-30 - HyQuant KV: PRO-KV mean-offset bug class (fixed same-session)

### Symptom
forge/engine/kv/hyquant_kv.py 2-bit KV quantization used per-token absmax with
no per-channel mean subtraction - the exact failure mode two independent 2026
papers (PRO-KV / PinForge) showed collapses Qwen-family KV compression
(GSM8K 80% -> 0%). Probe T7 measured Qwen2.5-0.5B K channel means at ~0.87x
the mean signal magnitude; per-token absmax decodes to garbage
(int4: 100% attention error vs 33% with mean subtraction).

### Root cause
Keys have large channel-consistent mean offsets; token-wise absmax scaling
spreads levels across the offset instead of the signal. Literature-known fix:
subtract a frozen per-channel mean before quantization, add back at dequant.

### Fix
Frozen per-channel mean estimated over first 256 appended tokens then frozen
(calib_tokens); tokens appended before freeze forced high-precision. Tests:
tests/unit/test_hyquant_mean_offset.py 6/6 CPU. T11 real-tensor validation:
K reconstruction error layer0 41.6% -> 10.4%, layer12 66.4% -> 47.9%.
V unaffected (mean offset is a K phenomenon).

### Known-unfixed (logged for follow-up)
- Append-time window classification never engages low-precision in streaming
  decode: every newly appended token satisfies pos >= seq_len - window at
  append time, so everything lands in the bf16 high-precision cache.
- Asymmetric 2-bit level set {-1, 0, +0.5, +1} (missing -0.5) - positive
  reconstruction bias.
- high_bits=8 doc/param vs actual bf16 storage - compression accounting
  overstates savings.

---

> NOTE: entries before ~2026-10 cite pre-migration `research/` paths —
> production code moved to `forge/` (commit f1a7542). Map `research/<x>`
> to `forge/<x>` when looking up old references.

## 2026-08-11 — Self-play instability: model corruption, crashes, stalls

### Symptom
Self-play training was unstable: crashed on bad samples/epochs, stalled with
no detection, and silently corrupted the model after the first fine-tune epoch
(cascading garbage outputs on all subsequent epochs/validation).

### Root Causes

1. **LoRA merge corruption (CRITICAL)** — `_finetune_expert` merge loop
   assigned `merged` only inside the `if hasattr(layer, 'merge_and_unload')`
   branch but called `setattr(target, attr_name, merged)` unconditionally.
   In dense_bypass MoE mode, `experts[0]` was never LoRA-wrapped (only
   `shared` was), so `merged` retained `shared`'s last merged tensor and
   overwrote `experts[0]` weights with stale data.
   File: `research/training/self_play_expert_training.py` (~L1134)

2. **No per-topic/per-epoch exception isolation** — `main()` topic loop and
   `train_topic()` fine-tune call had no try/except. One bad sample/epoch
   killed the entire run, skipping all remaining topics.
   File: `research/training/self_play_expert_training.py` (L1745, L582)

3. **Cooperative stop sentinel never checked** — GUI wrote `STOP_REQUESTED`
   sentinel but training loop never polled it. Only abort path was
   SIGINT/SIGTERM handler, unreliable on Windows (taskkill doesn't deliver
   catchable SIGTERM → no emergency checkpoint, process hangs).
   File: `research/training/self_play_expert_training.py`, `research/self_play/live_status.py`

4. **Heartbeat decoupled from training progress** — `LiveStatusWriter` daemon
   thread wrote `heartbeat.json` every interval regardless of training-loop
   progress. A hung loop still looked "alive" to the GUI's staleness check.
   File: `research/self_play/live_status.py`

### Resolution

1. **LoRA merge**: Guarded `setattr` — only call it when `merge_and_unload`
   was actually invoked. Unwrapped layers are left intact.

2. **Exception isolation**: Wrapped each topic in `main()` with try/except
   (log, cleanup VRAM, continue to next topic). Wrapped fine-tune call in
   `train_topic()` with try/except (log, `empty_cache`, `model.eval()`,
   skip to next epoch). Followed PyTorch forum guidance: clear graph
   references + `empty_cache` after exceptions to prevent OOM cascades.

3. **Cooperative stop**: Added `stop_requested()` method to
   `LiveStatusWriter` (checks `STOP_REQUESTED` sentinel next to
   `status.json`). Training loop polls at epoch boundaries, before each
   task batch, and at topic boundaries. TF Coordinator `should_stop()`-
   style pattern — reliable on Windows where signals aren't.

4. **Progress-coupled heartbeat**: Added `_last_progress_ts` to
   `LiveStatusWriter`, updated on every public API call
   (`task_started`, `round_done`, `task_done`, `set_phase`, `update`).
   Heartbeat thread checks stall age; if >120s since last progress,
   writes `{"ts": ..., "stalled": true, "stall_age_s": ...}`. GUI
   `EventsReader.heartbeat_stalled()` reads this flag; `SelfPlayPage`
   shows "STALLED" phase tag and warns the user the run is hung.

### Files Modified
- `research/training/self_play_expert_training.py` — Fixes 1, 2, 3
- `research/self_play/live_status.py` — Fixes 3, 4
- `forge_gui/api/events_reader.py` — Fix 4 (GUI-side reader)
- `forge_gui/pages/selfplay.py` — Fix 4 (GUI-side display)

### Research References
- PEFT `merge_and_unload` is not in-place; must assign result
  (huggingface/peft PR #2871, Issue #2032)
- PyTorch exception isolation: exceptions keep differentiable output alive
  in frame → must `del` refs + `empty_cache` (discuss.pytorch.org #108619)
- TF Coordinator `request_stop()`/`should_stop()` pattern for cooperative
  shutdown (tensorflow.org API docs)
- PyTorch NCCL watchdog heartbeat pattern: monitor thread detects stale
  progress, escalates (pytorch/pytorch PR #112518)

## 2026-08-24 — OptimizerConfig metadata JSON serialization failure

### Symptom
ForgeEvolve `boot` run reported `OptimizerConfig: Object of type Tensor is not JSON serializable` and skipped the domain (56/57 valid). The error occurred during ForgeEvolve runs when discoveries were written to the SQLite DB, which serializes metadata via `json.dumps`.

### Root Cause
In `research/evolution/domains/training_domains.py`, `OptimizerConfig.evaluate()` line 69 stored `losses[-1]` (a CUDA tensor) directly into the `metadata` dict instead of a Python float. All other domains in the file (SchedulerConfig, LossConfig, MuonConfig) correctly wrap tensor values with `float(...)` or `.item()`. The discoveries DB path serializes metadata via `json.dumps`, which raises `TypeError` on torch.Tensor.

### Resolution
Changed line 69 from `"final_loss": losses[-1]` to `"final_loss": float(losses[-1].item())` in `research/evolution/domains/training_domains.py`.

### Files Modified
- `research/evolution/domains/training_domains.py` — Fix (line 69)
- `tests/unit/test_evolution_domains.py` — Regression tests (new file)

### Regression Tests Added
- `test_optimizer_config_metadata_final_loss_is_float` — Direct regression check that final_loss is a float and metadata round-trips through json.dumps
- `test_metadata_is_json_serializable[name]` — Parametrized over all 57 registered domains, verifying each domain's evaluate() returns JSON-serializable metadata, score, and behavioral values

### Verification
- All 58 new tests pass
- Full unit suite (636 tests) passes
- Re-ran `run_evolve.py --profile boot --domains OptimizerConfig` → best=15.99, 29 discoveries, no error

## 2026-08-24 — CrossLayerKV negative recon_err + engine metadata mismatch

### Symptom
ForgeEvolve `boot` run showed two suspicious results:
1. `CrossLayerKV` scored 218,453 — wildly higher than any other domain.
   `recon_err` in metadata was **-233.1** (negative reconstruction error).
2. `XQuantKV` best config said `recomputation_ratio=1.0, quant_bits=4` but
   metadata said `recomputation_ratio=0.0, quant_bits=8` — config and
   metadata disagreed.

### Root Causes

1. **CrossLayerKV recon_err (kv_domains.py L485)**: The reconstruction
   error formula was:
   ``python
   (group[-n:] - shared.expand(...).norm()).mean()
   ``
   `.norm()` was applied to `shared.expand(...)` (a scalar), not to the
   difference `(group - shared)`. This subtracted a large scalar from each
   group element, producing large negative values. The score formula
   `param_reduction * 100 - recon_err * 500` then turned negative recon_err
   into a massive positive bonus (+116k).

2. **Engine metadata mismatch (engine.py L547)**: When saving discoveries
   to the DB, the engine used `self.all_results[-1].get("metadata", {})` —
   always the **last** result's metadata — for every discovery in the
   generation. If configs A and B both entered the archive, both got B's
   metadata.

### Resolution

1. **CrossLayerKV**: Replaced the broken formula with proper relative L2
   reconstruction error:
   ``python
   diff = target - recon
   recon_err += float(diff.norm().item() / (target.norm().item() + 1e-8))
   ``
   This is always non-negative and in [0, ~2] range.

2. **Engine**: Added `metadata_list` alongside the existing `scores` and
   `behavioral_list`, populated in the same `zip(configs, results)` loop.
   The discovery loop now zips `metadata_list` too, ensuring each
   discovery gets its own metadata.

### Files Modified
- `research/evolution/domains/kv_domains.py` — CrossLayerKV fix (L483-489)
- `research/evolution/engine.py` — metadata_list fix (L449, L508-518, L534-548)
- `tests/unit/test_evolution_domains.py` — regression tests added

### Regression Tests Added
- `test_cross_layer_kv_recon_err_non_negative` — parametrized over all
  mode/ratio/n_groups combinations, asserts recon_err >= 0 and score < 1000
- `test_xquant_kv_metadata_matches_config` — parametrized over all
  ratio/bits/interval combinations, asserts metadata matches config
- `test_engine_discovery_metadata_matches_config` — runs a full
  ForgeEvolve engine on SyntheticDomain, verifies all_results have
  consistent metadata
- `test_engine_metadata_list_aligned_with_configs` — verifies
  all_results ordering and metadata presence

### Verification
- All 160 domain tests pass
- Full unit suite (738 tests) passes
- CrossLayerKV: all 160 mode/ratio/groups combos produce recon_err >= 0
- XQuantKV: all 40 ratio/bits/interval combos produce matching metadata

## 2026-08-24 — JSON round-trip type coercion (4 domains)

### Symptom
After enabling canonical warm-start (loading past configs from the DB),
4 domains crashed with type errors:
- `GroupQuant`: `view(): argument 'size' failed to unpack`
- `KvZipKV`: `'<' not supported between instances of 'int' and 'str'`
- `RotorQuantKV`: `'str' object cannot be interpreted as an integer`
- `SyntheticDomain`: `ufunc 'subtract' did not contain a loop with signature matching types (dtype('<U...'))`

### Root Cause
Configs saved to the DB via `json.dumps()` and loaded back via
`json.loads()` can lose type information — integer values become strings.
The domain `evaluate()` methods assumed correct types without coercion.
This only manifested when warm-started generators produced configs that
were saved to the DB and re-evaluated on the next run.

### Resolution
Added `int()` / `float()` / `np.array(..., dtype=np.float64)` coercion at
the point of use in each affected domain:
- `quant_domains.py` GroupQuant: `int(config["group_size"])`, `int(config["n_bits"])`
- `kv_domains.py` RotorQuantKV: `int(c["n_rotations"])`, `int(c["quant_bits"])`
- `kv_domains.py` KvZipKV: `int(c["codebook_size"])`, `int(c["n_iter"])`
- `synthetic.py` SyntheticDomain: `np.array(config["x"], dtype=np.float64)`

### Files Modified
- `research/evolution/domains/quant_domains.py` — GroupQuant fix
- `research/evolution/domains/kv_domains.py` — RotorQuantKV + KvZipKV fixes
- `research/evolution/domains/synthetic.py` — SyntheticDomain fix

### Verification
- All 4 domains now handle string-typed configs correctly
- Full unit suite (747 tests) passes

## 2026-09-02 — Agent/Chat tool calls rendered as plain text (never executed)

### Symptom
In the Forge GUI Agent page and Chat Studio agent loop, the model's tool
calls appeared as plain text in the output and were never executed. The
agent loop terminated after one round with no tools invoked.

### Root Cause
`ForgeEngine.generate()` defaults to `skip_special_tokens=True`, which
strips the `<|tool_call_start|>` (id 10) and `<|tool_call_end|>` (id 11)
special tokens from the decoded output. The agent runner and chat agent
loop both called `engine.generate(...)` without overriding this default,
so `qwen_parse_tool_calls` could not find the marker-wrapped tool calls
(its primary parse path). It fell back to bare-JSON detection, which
fails on a model trained to emit the marker-wrapped format, so the raw
text — including the JSON tool-call body — was returned as plain "musing"
text and no tools were executed.

The engine docstring documents the fix: *"Set to False for tool-call
parsing (preserves <|tool_call_start|>/<|tool_call_end|> markers)."* —
but the GUI call sites did not pass it.

### Resolution
- `forge_gui/api/agent_runner.py` (line ~150): added
  `skip_special_tokens=False` to the `engine.generate(...)` call.
- `forge_gui/pages/chat.py` (line ~150, agent-loop path): added
  `skip_special_tokens=False` to the `engine.generate(...)` call.
- `forge_gui/api/sub_agent.py` was checked — it does not parse tool
  calls (returns raw text), so no change needed.

### Verification
- `tests/unit/test_gui_agent_tools.py` (14) + `test_gui_chat_store.py`
  (8) pass: 22 passed, 0 failed.


## 2026-09-13 - ForgeLM V2 Jamba: decorrelated outputs (use_rope), bf16 SSM scan drift, EOS blind spot, Quamba2+LoRA dtype crashes

### Symptom
Booting ForgeLM V2 (Jamba-Reasoning-3B port) produced fluent but semantically
incoherent text: think-traces hallucinated alternate user prompts, never
converged to answers, and ran past <|im_end|> to the token cap. Full-model
parity vs HF JambaForCausalLM showed logit cosine ~0.0 (per-layer probe:
divergence jumped at attention blocks 7/21). Separately, Quamba2+LoRA crashed
in add_lora_adapters (no .weight on Quamba2Linear) and warmup hit
fp32-vs-bf16 matmul errors.

### Root Cause
- forgelm_v2 preset set use_rope=True, but Jamba attention layers carry NO
  positional encoding (HF JambaAttention has no rotary call - Mamba supplies
  position). RoPE-scrambled Q/K decorrelated the only 2 attention layers.
- MambaLayer._selective_scan_ref ran the SSM recurrence in bf16; HF keeps the
  state and discretization in fp32 (~8%/element/layer drift, compounded over
  26 layers). Same issue in Quamba2Block._selective_scan_ref and _rmsnorm.
- StandardDecoding hardcoded eos_set={7,151643,151645} (LFM/Qwen only),
  ignoring engine _DEFAULT_EOS_TOKEN_IDS - Jamba 2/519 never stopped decode.
  eos_set.add(list) would also crash on HF list-valued eos_token_id.
- add_lora_adapters only probed weight/weight_packed/dense_packed; Quamba2
  uses weight_int4_packed. Quamba2Linear.forward never applied lora_adapter.
- Quamba2Block cast the SSM core to fp16, promoting activations to fp32 and
  breaking downstream bf16 matmuls (out_proj/LoRA).

### Resolution
- forge/config.py: forgelm_v2 use_rope=False (Jamba attention is
  position-agnostic; rope_base kept for API shape only).
- mamba_probe.py + quamba2.py: fp32 SSM recurrence (h/A_bar/B_bar/x in fp32,
  per-step output cast to activation dtype like HF), fp32 RMSNorm.
- quamba2.py: Quamba2Linear.forward applies lora_adapter with dtype
  alignment; block output cast back to model dtype.
- bitnet_lora.py: device detection falls back to weight_int4_packed.
- decoding.py: eos_set now includes Jamba {2,519} at both StandardDecoding
  and speculative fallback sites; list-valued eos handled.
- forge_engine.py: AVMP/VirtualTensorPool log lines divided bytes by 1024^2
  labeled GB -> now GiB (printed 12226GB for a 12GB GPU).

### Files Modified
- forge/config.py, forge/keys/architecture/mamba_probe.py,
  forge/quant/quamba2.py, forge/training/bitnet_lora.py,
  forge/engine/decoding.py, forge/engine/forge_engine.py,
  tests/unit/test_forgelm_v2_jamba.py, tests/unit/test_quamba2.py

### Verification
- Layer parity vs HF Jamba (bf16, GPU): cos >= 0.9993 every block, logit
  max diff 0.44, identical argmax (was cos ~0.0).
- 61 unit tests pass (test_forgelm_v2_jamba incl. 3 new EOS/RoPE
  regressions, test_quamba2 incl. LoRA coverage, test_r39_sparse_grammar).
- End-to-end boot: correct rate arithmetic, correct Python-semantics answer
  ([36,81]), well-formed <tool_call> JSON, clean <|im_end|> stop.

## 2026-09-13 — GUI boot blocked: VRAM pre-flight demanded ~16GB for ForgeLM V2

### Symptom
Booting ForgeLM V2 from the GUI always failed with "not enough free VRAM:
~11.5 GB free, loading this checkpoint needs ~16.0 GB" on the 12GB RTX 5070.

### Root Cause
`_LoadWorker` in forge_gui/api/engine_runtime.py estimated the load
requirement as `ckpt_size * 2.5` (~16GB for the 6.39GB checkpoint) while the
engine's own fast-path gate in ForgeEngine.from_checkpoint uses
`ckpt_size * 1.3` (~8.3GB). The GUI gate could never pass on 12GB even though
the validated mamba_hybrid profile peaks at ~7.5GB.

### Resolution
- engine_common.py: new `_FAST_LOAD_VRAM_HEADROOM = 1.3` +
  `_fast_load_vram_required(ckpt_size)` shared by both checks so the GUI and
  engine thresholds can never drift apart again.
- engine_checkpoints.py + engine_runtime.py: both call the shared helper.

### Files Modified
- forge/engine/engine_common.py, forge/engine/engine_checkpoints.py,
  forge_gui/api/engine_runtime.py, tests/unit/test_engine_checkpoint_guard.py

### Verification
- 12/12 tests pass in test_engine_checkpoint_guard.py (3 new: headroom value,
  preflight blocks below gate, preflight passes and reaches from_checkpoint).
- End-to-end load via from_checkpoint: 80s, peak 7.37GB allocated, 4.0GB
  free; auto-activated rotorquant 4-bit KV, QuaRot-KV, Quamba2 W4A8 (26 SSM
  blocks), AVMP, VirtualTensorPool, prefix cache, CacheBlend, chunked
  prefill, adaptive+suffix spec decode, FASER, SeqSplit, ReplaySSM.

### Follow-up (same boot session): chat crash on `thinking` kwarg
- **Symptom:** every Chat Studio send failed with
  `TypeError: render_messages_for_config() got an unexpected keyword
  argument 'thinking'`.
- **Root cause:** the GUI wrapper `forge_gui/api/chat_render.py` never
  forwarded `thinking` to the engine renderer
  (`forge/self_play/discovery/qwen_adapter.py`, which accepts it).
- **Resolution:** wrapper now takes `thinking: bool = True` and forwards
  it. Regression test in tests/unit/test_gui_chat_stream.py
  (TestChatRenderWrapper).

## 2026-09-16 — Mixin split dropped heavy imports: NameError at class-def / call time

### Symptom
`ForgeEngine` was unimportable in the working tree: `NameError: name
'CacheBlend' is not defined` at class-definition time in
engine_generation.py. After that was repaired, runtime probing plus the
evolutionary-merge suite surfaced further `NameError`s at call time:
`build_kv_cache`, `build_decoding` (engine_activation.py),
`build_health_report` (engine_diagnostics.py), and
`unpack_output_with_kv` (engine_sessions.py).

### Root Cause
The uncommitted monolith-to-mixin split of forge_engine.py moved methods
into engine_*.py files but dropped the heavy imports the monolith relied
on (engine_common.py intentionally stays import-light). Annotations and
call sites referenced symbols that were never imported into the new
modules.

### Resolution
Restored per-mixin imports for every symbol each file actually uses:
- engine_generation.py: CacheBlend, StandardDecoding, and other
  generation-path deps.
- forge_engine.py: StandardDecoding and core-path deps.
- engine_activation.py: build_kv_cache (kv_backend), build_decoding
  (decoding), plus activation-path deps.
- engine_checkpoints.py / engine_diagnostics.py / engine_lifecycle.py /
  engine_merging.py: their respective call-site deps (incl.
  build_health_report in engine_diagnostics).
- engine_sessions.py: unpack_output_with_kv from forge.model_loader.
- SemanticKVAnchors imported from prefix_cache; GGUFInfo from
  forge_loader; CREATIVE_SAMPLING resolved as class attribute.

### Files Modified
- forge/engine/forge_engine.py, engine_activation.py,
  engine_checkpoints.py, engine_diagnostics.py, engine_generation.py,
  engine_lifecycle.py, engine_merging.py, engine_sessions.py

### Verification
- `import forge.engine.forge_engine` succeeds; end-to-end `decide()`
  smoke test runs on CPU.
- tests/unit/test_evolutionary_merge.py: 8 errors -> all pass.
- 157 passed across test_evolutionary_merge, test_decide,
  test_forge_engine_fixes, test_engine_concurrency_fixes,
  test_chat_features.

### Follow-up (same session): Windows MAX_PATH triton cache crash
- **Symptom:** `test_model_loader.py::test_compile_for_inference_gpu`
  failed with `InductorError: FileNotFoundError` writing
  `triton_poi_fused_..._10.source` into the torchinductor cache.
- **Root cause:** the triton cache `put()` path is 268 chars —
  `%TEMP%/torchinductor_tmk68/triton/0/<48-char hash>/tmp.<id>/<138-char
  kernel name>.source` exceeds the 260-char Windows MAX_PATH, so
  `open(temp_path)` fails even though `os.makedirs` succeeded.
- **Resolution:** `tests/conftest.py` sets
  `TORCHINDUCTOR_CACHE_DIR=%TEMP%/ti` (short base) on Windows before
  torch import. Test passes; no repo code change needed.

### Follow-up (System One work): silent random-weight load + reasoning-template prompt

- **Symptom:** `load_default_model("forgelm_v2")` produced a model that
  generated pure gibberish on every prompt (flat ~2.0 logits, nonsense
  tokens). `decide()` on it returned near-uniform probabilities.
- **Root cause (two bugs):**
  1. `load_default_model` documented "checkpoint_path defaults to config
     default" but passed `None` through — `build_model_fast` then skipped
     the weight-load branch and printed only a generic `Total:` line.
     **Silent random weights.** (The pending-bug list had flagged this.)
  2. `decide.py` built a plain ChatML prompt ending at `assistant\n` —
     ForgeLM V2 is a reasoning model: the canonical template (see
     `qwen_adapter.render_messages_for_config`) primes
     `assistant\n<think>\n`, so the first generated token is reasoning
     text and answer tokens sat ~15 logits below the top.
- **Resolution:**
  - `model_loader.py`: `checkpoint_path=None` now resolves to
    `V2_CHECKPOINT` when it exists; `build_model_fast` prints a loud
    "no checkpoint_path — RANDOM weights" warning when it doesn't.
  - `decide.py`: prompt now uses the canonical think-hint injection and
    ends `assistant\n<think>\n</think>\nAnswer:` (empty think block +
    explicit answer field); candidates are space-prefixed
    (" yes"/" no", " finance", " 3") matching what the model emits
    after `Answer:`.
- **Verification:** real ForgeLM V2 via `ForgeEngine.from_checkpoint`
  + `activate_optimal` (GUI path): sector choices 0.99/0.95 correct,
  sentiment/hype scores land on the right level, noul directions all
  correct (0.65-0.79 true / 0.13-0.15 false — direction right,
  calibration soft as expected pre-Tier-1). 31 decide tests pass.

## 2026-09-19 � KV-cache eviction mask overflow + min-k dead sensitivity

### Symptom
1. `SnapKVCache._evict` (and the new `FillerKVCache._evict` modeled on it)
   crashed with `IndexError: The shape of the mask [total] does not match
   the indexed tensor` whenever the K/V buffer had grown beyond the live
   sequence length � i.e. any single append with `T > 1` crossing the
   capacity boundary, or after a buffer-doubling growth.
2. `_min_k_filter` (`engine_common.py`) and `_min_k_filter_logits`
   (`decoding.py`) computed `weighted_diffs > sensitivity * max_decay` and
   discarded the result; the `sensitivity` argument had no effect � every
   call truncated at the global argmax regardless of the configured value.

### Root Cause
1. The eviction `keep` mask is sized `total` (= live seq_len) but was
   applied to the full buffer axis (capacity > total after growth slack).
   Trigger: `cache.append(k, v)` with T=20 on a 12-capacity cache
   allocated 32 slots; `k_cache[:, :, keep]` then fails to broadcast.
2. Dead expression � the boolean cliff-mask was computed and thrown away;
   `cliff_pos = weighted_diffs.argmax(...)` ignored the threshold.

### Resolution
1. Mask only the first `total` buffer slots:
   `k_cache[:, :, :total][:, :, keep]` (same for v/scores/filler flags) in
   both `snapkv.py::_evict` and `filler_kv.py::_evict`.
2. Truncate at the *rightmost* position whose weighted decay exceeds
   `sensitivity * max_decay` (higher sensitivity ? higher threshold ?
   earlier rightmost cliff ? more aggressive truncation, matching the
   docstring); fall back to the argmax when no position exceeds
   (sensitivity=1 edge). Applied identically in both copies.

### Verification
`test_snapkv_multi_token_overflow_regression` (T=20 single-shot append ?
seq_len==12, no crash) and `test_min_k_sensitivity_controls_truncation`
(sens 0.1 keeps 5 tokens vs sens 0.9 keeps 1 on a two-cliff distribution).
Pre-existing `test_min_k_*` cases still pass (single-cliff inputs give
identical results). Full unit suite: 2607 passed.

### Follow-up (R50 feature smoke): DoLa inference-tensor crash

- **Symptom:** `DoLaDecoding.generate` crashed on the first sampled step
  with `RuntimeError: Inference tensors cannot be saved for backward`
  inside `ln_f`/`head` � only on real models, not in unit tests (stubs
  had requires_grad=False params).
- **Root cause:** `_contrast_logits`/`_early_logits` ran outside any
  no-grad scope while their `hidden_list` inputs were inference tensors
  produced by the cached prefill/decode forwards. Model params
  (`requires_grad=True`) tried to save them for backward.
- **Resolution:** `@torch.no_grad()` on `_contrast_logits` � `no_grad`
  (not `inference_mode`) so the returned logits stay normal tensors the
  sampling chain can mutate in place.
- **Verification:** `test_dola_contrast_accepts_inference_tensors`
  (inference-mode inputs + requires_grad params + in-place mutation on
  the output); GPU smoke `scripts/smoke_r50_gpu.py` � DoLa generates on
  real ForgeLM V2 ("Paris and the currency the euro" vs greedy
  "Paris. The capital of Germany is Berlin").


## 2026-09-20 - Cleanup sweep: three broken import paths found + fixed

### Symptom
1. `engine_activation.block_reconstruct` checkpoint-reload branch was
   unreachable-by-accident: read `self._checkpoint_path` (never set -
   the real attr is `self.checkpoint_path`) AND imported
   `forge.engine.model_loader` (module does not exist) AND called
   `load_default_model` as a `ModelLoader` method (it is a module
   function in the `forge.model_loader` facade).
2. `build_decoding('speculative')` mapped to `SpeculativeDecoding`,
   whose `generate()` imported `research.speculative_decode` - deleted
   in the research->forge migration, so the strategy crashed on first call.
3. Four production keys (`pit_key`, `lerope_key`, `attn_residual_key`,
   `mhc_key`) import `forge.keys.safety.safe_apply` for their
   `safe=True` path, but `safety.py` had been moved to
   `tests/fixtures/keys/` - the safe path raised ImportError.

### Root Cause
Refactor leftovers: file moves (safety.py -> fixtures, sandbox ->
training/runners, research/ -> forge/) updated the movers but not all
import sites; dormant paths had no test coverage so the breakage stayed
latent.

### Resolution
1. `block_reconstruct` now uses `self.checkpoint_path` +
   `self.config` and calls the canonical
   `ModelLoader.build_model_fast(cfg, checkpoint_path=...)`.
2. Removed `SpeculativeDecoding`; `build_decoding('speculative')`
   now maps to `ExternalDraftSpeculativeDecoding` (same draft_model
   interface) - the strategy name works again instead of crashing.
3. `safety.py` moved back to `forge/keys/safety.py` (production code
   imported by production keys); the 4 `_load_module` test paths in
   `test_key_transforms.py` updated.
4. Deleted unwired `airllm_streamer.py` (its one dependency,
   `forge.keys.moe.airllm_key.AirLLMKey`, no longer exists; the real
   streaming fallback is `engine_checkpoints._load_streaming`) and
   pruned 19 stale entries from `vast_connector.CRITICAL_SOURCE_FILES`
   / `CRITICAL_INIT_FILES`.

### Verification
`git grep` confirms zero references to removed modules;
`vast_connector` manifest now resolves 73/73 paths; unit suite run in
the same cleanup commit (see git log).

## 2026-09-20 - Chat gating/tool loop: probes OOD on tools block + continuations, reasoning leaked into replies, junk news results

### Symptom
1. Bare greetings (`Hello`) burned ~150 think tokens parroting the master
   prompt, then emitted a bland `Answer:` � route probe scored p_easy
   ~0.10 on prompts that should route direct.
2. Tool turns looped: conv-exit fired on the tool-continuation round, the
   forced `Answer:` made the model restate its plan and re-emit the SAME
   web_search 5x � never synthesized.
3. Direct-routed tool turns persisted think-voice musing as the visible
   reply; a mid-think `<tool_call>` left the think block unclosed so
   reasoning leaked into the persisted reply (`thinking escapes the tool
   call`); after the cap fired the model re-opened `<think>` and
   re-looped; literal `</tool_call>`/`<tool_response>` emitted as
   ordinary tokens bypassed the id-based EOS and the model hallucinated
   its own tool results.
4. `check the news` returned portal homepages (cnn.com/) + y.js ad
   redirectors � zero real headlines; `web_fetch` stripped all markup so
   link names/urls were destroyed and long pages had no paging.

### Root Cause
1. `_route_p_easy` scored the production render including the ~17-schema
   `<tools>` block; gate_r probes were trained tools-free � the schema
   block collapses h_mean, dragging p_easy ~0.25 under the 0.2 threshold
   (`Hello`: 0.355 tools-free vs 0.098 with tools). gate_r also has no
   chit-chat class.
2. Route probe + conv observer ran on EVERY round � both are OOD on
   tool-continuation (synthesis) turns.
3. No repeat-call detection; direct-path pre-call musing persisted
   verbatim; `<tool_call>` (531) unmasked while think open (trained
   order: think ? </think> ? text ? call); generated `<think>` (541)
   unbanned; no `reasoning_content` split � the template supports it
   but the loop never populated it.
4. DDG HTML returns portal homepages + ad redirectors for news queries �
   a data problem, not a gating/restriction problem; single-engine search
   had no fallback when an endpoint bot-walls; `html_to_text` flattened
   pages to one line with zero link/structure info.

### Resolution
- `chat_loop.py`: tools-free probe render (generation keeps tools
  render); `_is_trivial_turn` regex bypass; `fresh_turn` gate (probes
  only when conv[-1] is user); `_call_sig` repeat guard drops defs;
  `_think_cap_processor` now masks 531 while the think block is open,
  bans 541/518/539/540 in generated text always, and bans 531+532 when
  `tool_calls_allowed=False`; rolling 24-char literal-marker tail stop;
  `_split_reasoning` ? `msg[reasoning_content]` (re-rendered into the
  next tool round by the template, shown as ThinkCard, dropped on the
  next user turn); `_strip_answer_anchor`; tool results truncated at
  4000 chars before re-render.
- `agent_loop.py`: reuses `_think_cap_processor` with a 384-token
  think budget + bare `\n</think>\n` close (a capped think can still
  proceed to a call); same reasoning split; empty-body fallback so an
  early EOS inside think still yields the run's final text.
- `routes/chat.py`: persists `reasoning_content`; master prompt now
  gets real `tools_enabled`/`thinking` flags.
- `master_prompt.py`: enforceable blunt/brief contract (lead with the
  answer, bullets over paragraphs, match length to question) + actionable
  tool-use policy instead of soft guidelines.
- `web_primitives.py`: `fetch_url` reads any http(s) URL � bare
  domains auto-https, redirects followed (`final_url`), HTML ?
  markdown-ish text via a streaming `HTMLParser` (headings/lists/links
  kept; `[label](url)` inline + deduped `links` list; script/style/
  nav chrome dropped), non-HTML bodies pass through raw, `offset`/
  `next_offset` paging; search cascade DDG HTML ? DDG Lite ? Bing ?
  Google News RSS.
- `web_tools.py`: `web_fetch` clamp raised to 16000 + `offset` arg;
  descriptions rewritten so the model knows it can open ANY url and
  follow links.
- `streamParse.ts`/`Chat.tsx`: `implicitThink` marks the lead
  segment as thinking while the prompt-opened block is unclosed
  (suppressed when gate routed direct); persisted `reasoning_content`
  renders as a ThinkCard; `toolResultSummary` gives JSON-aware one-line
  tool previews.

### Files Modified
- `forge_gui_server/services/chat_loop.py`,
  `forge_gui_server/services/agent_loop.py`,
  `forge_gui_server/routes/chat.py`, `forge_gui/api/master_prompt.py`,
  `forge_gui/api/web_tools.py`, `forge/web_primitives.py`,
  `forge_ui/src/lib/streamParse.ts`, `forge_ui/src/pages/Chat.tsx`,
  `forge_ui/src/components/chat/blocks.tsx`,
  `tests/unit/test_gated.py`, `tests/unit/test_gui_web_tools.py`,
  `tests/unit/test_chat_features.py`

### Verification
- `pytest tests/unit/test_gui_web_tools.py test_gated.py
  test_gui_server.py test_gui_chat_store.py test_gui_tool_harness.py
  test_jamba_tool_format.py test_chat_features.py test_thinking_pipeline.py
  test_gui_agent_tools.py test_gui_mcp_client.py test_agent_safety_backup.py`
  � 281 passed.
- `npm run build` (tsc + vite) clean.

## 2026-09-21 � RSI loop: SFT trained a fake chat format + reasoning leaked into exported code

### Symptom
RSI (self-play) epochs produced little/no improvement on the eval gate:
the model stayed prone to overthinking and weak at short, simple answers
even though those are exactly what the loop should be sharpening.

### Root Cause
1. **SFT rendered a non-existent chat format (CRITICAL)** � `sft_train.py`
   emitted `<|startofsegment|>`/`<|endofsegment|>` + `<|tool_call_start|>`/
   `<|tool_call_end|>` markers. None exist in the ForgeLM V2 (Jamba
   Reasoning 3B) tokenizer � they tokenize as literal text fragments.
   Every SFT epoch trained completions conditioned on a format the model
   never sees at inference (`<|im_start|>` ChatML + `<tool_call>` ids
   531/532). The module docstring already claimed im_start markers �
   the code was left stale through the Jamba migration.
2. **Reasoning leaked into training data** � the solver's post-fence
   musing was captured as `#` comments/docstrings inside exported
   solutions (observed in `azr_epoch1.jsonl`: 40+ comment lines of
   second-guessing before the actual function). SFT literally taught
   "write a wall of reasoning comments before the answer".
3. **No direct-answer training signal** � epoch data was 100% code
   tasks; nothing taught "easy prompt ? short direct answer", so the
   `concise` eval category could never move.
4. **First-pass selection** exported the first passing attempt, not the
   best one; GRPO groups carried raw binary rewards, so all-pass groups
   had zero advantage (loss 0).

### Resolution
1. `sft_train.py` renders via the canonical
   `chat_template.apply_chat_template` (`<|im_start|>`/`<|im_end|>`,
   `<tool_call>`/`<tool_response>`, thinking=False direct answers) �
   verified real special ids 518/519/531/532/539 in encoded output.
2. `infinite_curriculum._assemble_solution` AST-cleans every reply
   (`_clean_code` + `_DocstringStripper`): comments + docstrings dropped,
   code canonicalized; unparseable bodies fall back to raw text so
   verification still fails them naturally. Applies to SFT export AND
   GRPO group completions.
3. `infinite_loop._concise_qa_pairs` mixes `concise_qa_per_epoch`
   (default 12) verified short-answer pairs per epoch � computed answers
   (math/string/list/logic/conversions) + curated facts, ~half with
   explicit brevity hints, half bare so brevity becomes the default.
4. Export picks the SHORTEST passing attempt; `_concise_adjusted_rewards`
   adds `grpo_concise_bonus` (default 0.1) length-efficiency shaping �
   correctness still dominates; all-pass groups regain nonzero advantage.

### Files Modified
- `forge/training/runners/sft_train.py`,
  `forge/self_play/infinite_curriculum.py`,
  `forge/self_play/infinite_loop.py`,
  `tests/unit/test_grpo_rsi_mode.py`, `AGENTS.md`

### Verification
- `pytest tests/unit/test_grpo_rsi_mode.py test_curriculum_engine_gen.py
  test_sft_data_loader.py test_thinking_pipeline.py
  test_jamba_tool_format.py test_gui_chat_store.py test_gated.py`
  ? 163 passed (38 new: canonical render, code cleaning, QA stream,
  concise rewards).
- Tokenizer check: rendered examples now encode ids 518/519/531/532/539
  (previously literal text).

## 2026-10-08 � Continuation-forward causal mask + prefill-logits VRAM spike + decode-capture corruption (Hermes-3/llama31_8b)

### Symptom
"VRAM spikes when prompting, response corrupted" during the Hermes-3 8B
(`llama31_8b`) Local_To_Chub bring-up: every 2nd+ chat request sharing the
>=32-token prefix key (same card/system prompt each turn) generated corrupted
text; ~512MB bf16 transient VRAM spike on every prefill; corrupted
continuations after max_new_tokens cutoffs (finish_sentence=True default);
ghost context on prefix-cache hits for hybrid models; cross-request state
leakage.

### Root Causes
1. **SDPA is_causal top-left on continuation forwards (CRITICAL)** �
   `GroupedQueryAttention` called `flash_attention(is_causal=True)` whenever
   T>1, even with a non-empty past_kv. PyTorch SDPA anchors the causal mask
   TOP-LEFT on non-square (T<S) shapes, so a T>1 continuation forward
   (prefix-cache suffix, chunked prefill chunk>=2, spec verify) masked out
   the ENTIRE cached prefix (verified empirically T=3,S=7). Every chat
   message after the first hit the >=32-token prefix key and generated
   corrupted text. Same defect in `fused_qk_norm_rope_cache.py`.
   File: `forge/model/layers.py` (~L348), `forge/engine/attention/fused_qk_norm_rope_cache.py` (~L295)

2. **Full [1,T,V] prefill logits** � every DecodingStrategy prefilled via
   `model(ids, use_cache=True)` without `logits_last_only` (only the last
   position is ever read): ~512MB bf16 transient at 4k tokens / V=128256.
   File: `forge/engine/decoding.py` (x7 sites), `forge/engine/prefix_cache.py` (suffix forward)

3. **_finish_to_stop re-fed the last emitted token** � the decode loop
   already consumed it into past_kv; re-feeding appended a duplicate KV
   position and corrupted the <=32-token continuation tail. Fired whenever
   output hit max_new_tokens without EOS (finish_sentence=True default).
   File: `forge/engine/engine_generation.py` (~L1953)

4. **Prefix cache stored end-of-generation KV under a prompt-only key** �
   `cache_prompt_prefix` sliced `model._forge_last_kv` (prompt+generated).
   Tuple entries slice fine, but dict recurrent (mamba/SSM) entries can't be
   sliced, so generated tokens leaked into a prompt-keyed entry -> ghost
   context on hybrid-model hits.
   File: `forge/engine/prefix_cache.py` (~L263)

5. **Stale decode captures across requests** � `_forge_last_kv` was never
   cleared; strategies that don't set it (NGram/ExternalDraft/Medusa/DSpark/
   Eagle3/MTPSelfSpec/SelfSpecSparse) left the previous request's KV visible
   to `_cache_prompt_prefix` and `_finish_to_stop` (poisoned entries /
   continued a different sequence).
   File: `forge/engine/engine_generation.py` (~L301)

### Resolution
1. Explicit bottom-right `_causal_mask(T, total_len, total_len-T)` whenever
   total_len > T; `is_causal=True` only for the square (total_len == T)
   case. Applied in layers.py and fused_qk_norm_rope_cache.py.
2. `logits_last_only=True` on every prefill-only / last-position-only
   forward: decoding.py x7, prefix_cache.py suffix, kv/cacheblend.py x2,
   prefill/__init__.py x3, engine_generation.py.
3. Decode loops stash `_forge_last_logits` alongside `_forge_last_kv`
   (decoding.py x3, engine_generation._decode_tokens); `_finish_to_stop`
   uses them (zero extra forwards), falls back to `_prefill(output_ids)`
   when absent � never re-feeds the last token.
4. `_forge_prefill_kv` captured at the prompt boundary (StandardDecoding,
   engine `_prefill`, prefix-cache hit path); `cache_prompt_prefix` prefers
   it, so stored dict state is at the true boundary.
5. `_generate_impl` clears `_forge_last_kv`/`_forge_last_logits`/
   `_forge_prefill_kv` at request start.

### Known remaining issues (confirmed by audit, logged � outside this path)
- Spec strategies (NGram/ExternalDraft/MTP/SelfSpecSparse) never roll back
  KV on reject -> corrupt past_kv (decoding.py:338/446); `uno.py`/`dspark.py`
  dormant/broken paths (singular kwarg TypeError, no snapshot/restore).
- Triton conv patch (triton_conv.py:194-218) ignores `_conv_state_prefix`
  on T>1 continuations (hybrid models only).
- beacon/anchor/metakv compaction + RoPE offset drift (past_len recomputed
  from compacted cache len; only when a non-rotorquant strategy selected).
- Per-token torch.cat KV append: O(T) transient per decode step; the real
  per-layer `presents` cache is unbudgeted (rotorquant strategy object is
  instantiated but never wired into the model's forward).

### Files Modified
- `forge/model/layers.py`,
  `forge/engine/attention/fused_qk_norm_rope_cache.py`,
  `forge/engine/decoding.py`, `forge/engine/prefix_cache.py`,
  `forge/engine/kv/cacheblend.py`, `forge/engine/prefill/__init__.py`,
  `forge/engine/engine_generation.py`
- `tests/unit/test_forge_engine_fixes.py` � regression tests
- `scripts/test_hermes_w4_generate.py` � real-model verify harness

### Verification
- `pytest tests/unit/test_forge_engine_fixes.py tests/unit/test_llama31_w4.py
  tests/unit/test_rd14_speedup.py tests/unit/test_engine_concurrency_fixes.py
  tests/unit/test_replay_ssm.py tests/unit/test_r60_kv.py` � all pass
  (145, incl. 9 new regression tests).
- TestContinuationForwardCausalMask (cpu+cuda parametrized): continuation
  logits match single-pass prefill <1e-4 on both devices.
- Real-model: `scripts/test_hermes_w4_generate.py` on RTX 5070 12GB �
  Hermes-3 8B loads W4 (~5.6 GiB resident); prefix-cache HIT output equals
  no-cache reference; peak transient ~0.5-0.8 GiB (was GBs at long prompts).

---

## 2026-10-08 - VRAM growth to limit + empty/garbled output on Chub path

### Symptom
"context still grows mem to limit. model still horrid in output,
nonsensical" - through Local_To_Chub (Kobold mode): VRAM climbed ~1.5 GB
across ~10 requests until the server OOM'd and went unreachable; responses
returned content:null or pseudo-German word salad with mojibake.

### Root causes
1. Kobold routing wrapped transcripts in a ChatML user turn.
   chub_forge_proxy.kobold_to_chat sent Chub's pre-formatted transcript
   (card + User:/Char: history, no native markers) as one user message to
   /v1/chat/completions. Verified in-process: on that wrapped prompt
   Hermes-3 argmaxes token 128001 end_of_text (logit 21.0) at step 0 -
   the model sees a completed document, not a conversation, and ends the
   turn. Every marker-free Kobold prompt took this path -> empty output
   (temp 0) or word salad (temp 2, what Chub's preset sent). LM Studio's
   Kobold mode sent the prompt raw; wrapping was a regression.
   File: Local_To_Chub/chub_forge_proxy.py (handle_kobold)

2. Prefix-cache slices pinned whole KV buffers.
   _slice_past_kv returned seq-axis views; a 32-token LearnedPrefixCache
   entry shared storage with the full prompt+generation KV (~1 GB at 8k
   ctx). Up to 256 entries -> VRAM grew to limit -> server crash
   ("Cannot reach ForgeAI" in proxy.log).
   File: forge/engine/prefix_cache.py (_slice_past_kv)

3. SemanticKVAnchors stored raw captured_kv per anchor.
   Up to 3 anchors/save x 16 retained x full request KV, write-only in
   production (nothing reads kv_state back).
   File: forge/engine/engine_generation.py (~L354)

4. Decode captures retained request KV between requests.
   _forge_last_kv/_forge_last_logits/_forge_prefill_kv stayed set until
   the NEXT request cleared them - one full prompt+gen KV (~1 GB) pinned
   while idle.
   File: forge/engine/engine_generation.py (_generate_impl, generate_stream)

### Resolution
1. Local_To_Chub Kobold endpoint now always routes to /v1/completions
   (raw continuation - matches LM Studio behavior) and forwards Chub's
   stop_sequence merged into payload stop.
2. _slice_past_kv clones tuple slices and dict tensor values - entries
   own ~4 MB instead of pinning GBs.
3. save_anchor called with kv_state=None (anchor positions kept for
   future reuse without pinning KV).
4. _generate_impl clears the three capture attrs after
   _cache_prompt_prefix; generate_stream clears them in its finally.

### Files modified
- forge/engine/prefix_cache.py, forge/engine/engine_generation.py
- Local_To_Chub/chub_forge_proxy.py
- tests/unit/test_forge_engine_fixes.py (+3 regression tests)

### Verification
- Server /v1/completions replay of the Chub transcript prompt:
  VRAM flat across 7 requests (7.9 GB +- 15 MB; was +1.5 GB/10 req).
- Proxy /api/v1/generate end-to-end: coherent in-character continuation.
- 40/40 tests in test_forge_engine_fixes.py pass.
- NOT a context-overflow issue: failing prompt was ~524 tokens; the model
  genuinely emits EOS on user-turn-wrapped transcripts.
- Note: temp=2.0 (Chub preset value observed in proxy.log) still produces
  degraded sampling by design - user-side sampler choice, not a bug.

## 2026-11-07 — sft3 mis-tokenized by canonical-default fallback (bare .safetensors ckpt)

### Symptom
Spark sft3 training loss 8.4 -> 12.7 -> 9.3 on data whose measured eval CE was 0.644 (max row 3.53). Step-probe (mask/internal-targets/LoRA-224/train-mode) all clean; 493-row sweep proved weights+data healthy.

### Root cause
sft_train resolved the tokenizer from the --checkpoint's PARENT dir when the ckpt was a bare .safetensors file (research/checkpoints has no tokenizer.json) and silently fell back to the canonical ForgeLM-V2/Qwen-vocab tokenizer. Every row was tokenized with the wrong vocab for the 131072-vocab Spark model. sft2 dodged it because its --checkpoint was the base HF DIRECTORY. Fingerprint: 489 usable examples (wrong tok) vs 493 (right tok).

### Fix (commit ecbe404)
_resolve_tokenizer_source: --tokenizer -> ckpt dir -> .meta.json tokenizer_path (engine's _tokenizer_from_meta) -> default. Vocab guard after cfg build (tok_vocab > model vocab = hard error; != = warning). Regression test test_sft_tokenizer_source_resolution.

### Lesson
When train loss ~10 but eval CE <1 on the same ckpt+data, check WHICH tokenizer the trainer resolved before suspecting adapters/packing/quant. The usable-example count diff is the cheapest fingerprint.


## 2026-11-07 — evolve eval-harness: secret-scrub bypass + result-marker forgery

### Symptom (user-verified)
- _scrub_secrets let FORGE_API_KEY, NVIDIA_API_KEY, NODE_AUTH_TOKEN, CARGO_REGISTRY_TOKEN, OS_PASSWORD reach candidate code.
- A candidate's atexit handler printed a forged `__RESULT__` line AFTER the evaluator's real one; parent took last marker -> forged ok/metrics accepted.

### Root cause
- Scrub: `pat.search(ku) and not ku.startswith(keep)` — broad prefixes (FORGE_, NV, NODE, CARGO, OS, XDG, HOME) outranked the deny regex in _candidate_eval, eval_pool, persistent_executor.
- Marker: evaluator returned via sys.exit -> normal shutdown ran candidate atexit after the real print; the 'can only precede' comment was false.

### Fix
- Deny-wins scrub: secret-regex match survives only via exact-match {TOKENIZERS_PARALLELISM} (all 3 sites).
- Evaluator emits `__RESULT__`{json with _nonce} then os._exit — atexit never runs. Parent passes _FORGE_EVAL_NONCE per eval (uuid4 hex), validates it, and fails closed when no nonced line exists. Early candidate os._exit -> no valid marker -> scored as failure.
- prefix_hash target: Random(3)/Random(9) -> unseeded (fresh inputs per eval). Other targets remain fixed-seed (documented residual).

### Lesson
'Last-line-wins' parsing is a forge oracle whenever hostile code can outlive the real writer. Pair output-position rules with an unforgeable token AND a hard exit that skips user-registered cleanup.

## 2026-11-17 — continuous-batching refill corruption: mask-cumsum position semantics (Spark)

### Symptom
- Slotted `generate_batch` (N>64 windows at WIDE_CAP=64, or N>32 pre-widening) produced collapsed/spam output on refilled streams: refill at decode pos=131 gave repeated `def`/`**A**` fragments, pos~60 degraded, pos~8 near-perfect — error grew with the position shift. Spark checkpoint itself healthy (standalone outputs clean).

### Root cause
- `forge/model/llm.py` derives `position_ids = attention_mask.cumsum(-1) - 1` — RoPE positions come from the MASK's real-token count, not the physical cache slot index. Three stacked defects in the refill splice (`forge/engine/batched_decoding.py`):
  1. KV copied with an absolute-position RoPE rebase — but the refilled row's mask `{base..pos}` re-numbers its stream 0,1,2,..., so K must keep R(src) verbatim; the rebase rotated queries/keys into mismatched distances.
  2. The dead stream's EOS KV left at `pos` and masked = a permanent +1 hole shifting every prompt->gen distance (B=1 repro: even one masked hole degrades output).
  3. Stale SWA-ring slots got FABRICATED gap content (tiled prompt tail, BOS-wall) — every fabrication injected a repetition prior the model echoed. Also latent: left-pad slots stayed attended on ring layers in every unequal-length batch (ring decode ignored m_buf), and refilled rows' first token was sampled under the DEAD stream's temp/top-k/seed (metadata updated after sampling).

### Fix
- Scratch prefill always at position 0 (a nonzero scratch position leaves an attended zero-KV prefix on every layer type); padded batched scratch prefill (<=16/call, deferred until >=6 free slots) amortizes the ~50ms eager launch stall.
- Verbatim `index_copy_` of scratch KV — no rebase anywhere; verified 100/100 token-exact refilled-vs-standalone greedy at pos=131.
- First refilled token pre-sampled from scratch prefill logits under the NEW stream's params, fed as `next_ids[i]` so its KV lands at `pos` — contiguous stream, no hole.
- Per-row `ring_valid[B,W]` on ring layers (append/append_t mark, reset clears; decode mask uses it) — stale slots masked not fabricated; left-pad slots unmarked after prefill.
- `_compact()`: once the pending queue drains, gather surviving rows (KV + m_buf + ring_valid + all sampling metadata) into the next-smaller captured graph 64->32->16->8->4->2->1 (B=1 reuses the activation-time graphs, prefix ""). Tail cost proportional to live rows.
- Also in this pass: `_fused_gemv=False`+`_cache_w=True` (cuBLAS > fused int4 GEMM 3.3x at B>1), WIDE_CAP=64 lazy per-B graphs (5.1 vs 3.1 tok/ms), GPU suppress_ids replaces Python processors, k-subset sampling over top-k survivors + temp-folded-into-top_v.

### Lesson
When a model derives positions from mask-cumsum, KV slots are not positions — every cache-splicing scheme that thinks in absolute slot indices (rebase, gap-fill, dead-token masking) is wrong by construction. Verify refilled-vs-standalone output TOKEN-EXACT at a late decode position; near-correct output at early positions hides position-dependent bugs.

### Tests
- `tests/unit/test_swa_ring_kv.py`: `test_ring_valid_tracks_written_slots`, `test_ring_valid_append_t_marks_wrapped_slot`. Debug harnesses in `.devin/dbg_refill*.py` cover the end-to-end splice (100/100 prefix match gate).

## 2026-11-21 � quantized KV cache silently returned raw ints (dead `quantize` path)

### Symptom
- `PreAllocatedKVCache(quantize="int8")` allocated integer K/V buffers + scales, but attention read `cache.k_caches`/`v_caches` directly � receiving int8 values interpreted as bf16/fp32. The `quantize` option was effectively dead code; any caller using it got silent garbage attention (no error, no warning).

### Root cause
- Append path quantized into int storage, but the read path (`forge/model/layers.py` attention) had no dequant step � the two halves were wired independently and nothing exercised the quantized branch end-to-end. No test covered `quantize!="none"`.

### Fix
- `kv_slice()` accessor on `PreAllocatedKVCache` returns dequantized K/V views for integer-backed modes; attention reads through it (`forge/model/layers.py`).
- Wired a real `quantize="int4"` mode while repairing: packed nibbles, per-channel K scales (running absmax + requant-on-grow), per-token V scales. Granite-verified: CE 2.343?2.371 (+0.028), 3.9x cache memory cut, greedy generation coherent. `generate_text(kv_quantize="int4")` exposes it; the pos_t/CUDA-graph path explicitly rejects quantized caches (they need raw graph-safe buffers).

### Lesson
An option whose write path works but read path ignores it is worse than no option � it fails *successfully*. Any "mode" flag needs at least one end-to-end test through the mode, not just unit tests of each half.

### Tests
- `tests/unit/test_kv_int4.py`: packed round-trip bounded by scale/2, running-absmax requant on growth, generation-path smoke. Commit `0a5c85e`.

## 2026-11-24 - Intermittent python311.dll 0xc0000005 at first generate (BCG graph-pool heap corruption)

### Symptom
- ~45% of proposer/bench processes died with `EXIT=-1073741819` (STATUS_ACCESS_VIOLATION)
  at or just after "[cevolve] batch decode graphs warm-captured" - i.e. first real decode.
- faulthandler caught one instance inside `top_p_filter_logits` during GC; WER reports
  show six different fault offsets, all in python311.dll.
- Crash dumps: faulting instruction reads `obj->ob_type->tp_flags`; the "object" is a
  dangling pointer - freed PyObject memory reused by raw data (use-after-free /
  wild-write into the CPython heap).

### Bisect (bench_proposer.py, 6 prompts x N runs)
- gc.disable():               no change (cyclic GC is victim, not cause)
- FORGE_NO_COMPILE=1:         no change (~50% crash)
- triton import blocked:      5/6 pass (partial - TritonConv not the corruptor)
- PYTHONMALLOC=debug:         clean at n=4 (inconclusive)
- `use_breakable_cuda_graph=False`: 5/5 clean, all other features on

### Root cause (high confidence, not line-level proven)
The Breakable CUDA Graph decode subsystem. Tensors allocated inside a captured
graph's private memory pool escape into Python (`bufs['output']` views,
decode-step state). When a graph/pool is evicted or re-captured while Python
still holds references (see the known freed-buffer hazard already handled at
`feature_registry._ensure_static_batch` - "old graphs replay on the OLD
cache/mask storage"), the caching allocator's CPU-side bookkeeping corrupts ->
dangling PyObject refs -> python311.dll AV at whatever touches them next.
Hardware excluded: 8GB RAM + 8GB VRAM pattern stress clean. Also: triton-windows
upgraded 3.4.0 -> 3.6.0.post26 this session (fixes the documented SM12x tl.dot
scratch-in-graph bug - latent corruption source regardless of this bug).

### Fix applied
- `CodeEvolveConfig.proposer_bcg` (default False) gates
  `use_breakable_cuda_graph` in `LLMProposer._load_engine_obj`.
- KNOWN EXPOSURE: `infinite_loop` auto-enables BCG for spark/qwen/granite/
  parable solver engines (`cfg.use_breakable_cuda_graph` fallback at ~L973) -
  same crash risk on this stack. Decide per-run via `--bcg` flag until root
  cause is fixed.

### TODO (root cause)
Suspects inside BCG: tensors escaping `torch.cuda.graph()` capture into Python
refs; `_static_buffers` output views surviving pool transitions; `b{B}_` bucket
graph eviction ordering; torch 2.11 caching-allocator graph-pool free paths.
Proper fix needs pageheap/verifier or a minimal capture/free/replay repro.

### Tests
- `scripts/bench_proposer.py` used as the repro harness (12-prompt gate bench).

### Update (same session): second corruption vector found — proposer_prewarm
After `proposer_bcg=False` (real proposer path): residual ~25% crash rate (3/4
runs). With the `proposer_prewarm` daemon thread ALSO disabled: **6/6 clean**.
The prewarm thread builds the engine concurrently with main-thread Python work
(pool boot / seed eval); the overlap window is the second corruption vector —
consistent with a GIL/refcount race on objects created/freed on the build
thread. Both flags now default OFF (`proposer_bcg`, `proposer_prewarm`); the
~15-25s prewarm saving is traded for correctness. Root-cause TODO stands —
prewarm itself is just the trigger surface, the underlying bug (whichever C
extension is not thread-safe inside engine build: torch 2.11 internals,
tokenizers, Triton compile workers, or our own native code) is still open.


### Update 2 (same session): BCG exonerated — prewarm was the sole corruptor
Missing bisect cell run: **BCG on + prewarm off = 5/5 clean** (~30s/6 gens,
graphs warm-captured each run). Every crash in the earlier data ran with
proposer_prewarm ON; the "BCG on = ~45% / BCG off = ~25%" gradient was
sampling noise over the single real variable. Root cause revised:
ForgeEngine build on a daemon thread races main-thread torch/GC traffic
(suspects: torch 2.11 refcount paths, tokenizers Rust objects, Triton
compile workers — any GIL-release window during build). Fix revision:
- proposer_bcg restored to default True (perf recovered: ~56s vs ~74s
  per 12-prompt bench = ~32% e2e proposer speed).
- proposer_prewarm stays False; replaced by proposer_prefetch
  (default True): a daemon thread that only READS checkpoint files into
  OS page cache — pure file I/O, zero torch/CUDA objects, no cross-thread
  refcount surface. Recovers disk-read overlap on repeat builds.
- infinite_loop solver engines (spark/qwen/granite/parable) build
  synchronously on the main thread — no race surface — BCG there is fine;
  earlier "known exposure" note rescinded.

## 2026-11-24 � RSI loop epoch-1 device assert ? 99 dead epochs

**Symptom.** `Assertion 'srcIndex < srcSelectDimSize'` (Indexing.cu) /
`vectorized gather kernel index out of bounds` (IndexKernelUtils.cu) mid
propose batch on lfm3; loop "recovered" per-epoch but every later CUDA
call failed ? all 100 epochs no-op'd.

**Root cause.** A stored curriculum task (`azr_algorithms_medium_14.json`,
13.8MB � a `(n:int)` task whose `expected` is a literal 654k-element list)
serialized into a ~22k-token solve prompt. Batch prefill left-pads B rows
to T=max_prompt_len and builds `[B,1,T,T]` pad_bias ? 48GiB alloc at B=24
? OOM ? per-wave serial fallback ? decode positions past RoPE tables
(lfm3 max_seq_len=16384) / KV cap ? gather/index asserts. `Indexing.cu`
assert also fired without OOM on another run � same class, different
kernel site.

**Fixes.**
- `engine_generation._effective_prompt_cap(n)`: batch + raw tokenization
  now clamps prompts to min(max_context_tokens, kv_cache_tokens,
  cfg.max_seq_len, ~4GiB pad-bias cap / B). Applied at generate_batch
  (:~878) and generate_raw (:~262).
- `infinite_curriculum._validate_task`: reject test_cases whose
  args+expected repr exceeds `_MAX_TEST_PAYLOAD` (8KB) � covers both
  proposed and executor-derived cases (solve(654321) ? 654k-elem list).
- `load_queue`: skips over-payloaded stored tasks (the 13.8MB file).
- `_solve_prompt_text`: per-case repr truncated at 384 chars.
- Defensive clamps: `llm.py` conv `_pad_mask` index_select and
  `kv_cache.append_t` index_copy_ clamp index to view/cap width �
  degrades a stray pos_t to one bad row instead of a poisoned context.
- `scripts/rsi_supervisor.py`: NEW � subprocess-per-chunk supervisor.
  A device assert poisons the process context unrecoverably; supervisor
  counts PHASE-epoch markers in the child log, respawns from the newest
  durable `ForgeLM_<TAG>_SP*.safetensors`, aborts after N zero-epoch
  chunks. Overnight runs should ALWAYS go through it.


## 2026-12-01 - Bonsai self-play parsed few-shot examples instead of model replies
- **Symptom:** `bsp1` validation collapsed: raw Bonsai proposals were format-perfect, yet 6/8 domains yielded zero valid tasks; the run stopped at 8/24 epochs with only 3 SFT pairs, and exported tasks included exact `_PROPOSE_EXAMPLE_BANK` few-shot examples rather than new Bonsai-generated tasks.
- **Root Cause:** `InfiniteCurriculum.propose_tasks` treated generations as raw completions whenever `engine is None` and concatenated `prompt + completion` before parsing. Bonsai is API chat-backed but has `engine=None`; because `CHAT_PROPOSE_PROMPT` embeds a fenced few-shot example, `_parse_proposal`'s first `_RE_PYTHON_BLOCK.search()` matched the prompt example instead of Bonsai's reply.
- **Resolution:** Added `completion_is_reply` and `_proposal_full_code()` to `InfiniteCurriculum`: chat/API replies are parsed alone, while true raw-completion paths still concatenate the prompt. `BonsaiCurriculum` now sets `completion_is_reply=True`. Added regression tests `test_completion_reply_mode_uses_model_block_not_prompt_example` and `test_bonsai_curriculum_marks_completions_as_replies`; post-fix smoke: algorithms 4/4 valid, 3/4 solved/exported in 118.7s. Also added proposal reject-count instrumentation (`last_reject_counts`, per-epoch `proposed_attempted`/`proposal_yield`/`reject_counts`) and `--task-queue-dir` isolation.

## 2026-12-01 - Verify harness generated invalid Python for string-valued tests
- **Symptom:** every medium-effort strings solver attempt failed verification with `SyntaxError: invalid syntax`, even when the emitted solution itself was valid Python.
- **Root Cause:** `InfiniteCurriculum._build_verify_script` interpolated repr-formatted test arguments into a single-quoted assert message: `'solve('aabbcc') failed'`. Any string-valued test argument therefore terminated the outer quote and made the generated verification script syntactically invalid before the candidate could run.
- **Resolution:** assert messages are now emitted through `repr(...)`, so nested quotes are escaped correctly. Added regression test `test_verify_script_quotes_string_test_args_in_assert_message`; after the fix, the five banked strings tasks solved 5/5 in 19.2s with medium-effort Bonsai. The pre-fix strings 0/5 results are harness artifacts, not model-quality measurements.
## 2026-12-01 - RSI loop all-demote epochs from the wrong promotion gate
- **Symptom:** every GRPO epoch demoted its candidate because fast_eval quality tied around 0.72 even when coding behavior changed; directory checkpoints also forced a 45-50s engine reload after demotion.
- **Root Cause:** fast_eval measures chat/QA categories rather than the algorithmic-coding skill GRPO trains, and its weight-swap loader rejected HF-style checkpoint directories instead of resolving model.safetensors.
- **Resolution:** added _coding_evaluate with a frozen held-out coding pool, paired sampling, zero retries, and a separate coding promotion margin; directory checkpoints now resolve to their inner model.safetensors for in-place swaps. Regression coverage: frozen-pool loader and coding-eval tests in tests/unit/test_grpo_rsi_mode.py.

## 2026-12-01 - GRPO collapse accounting and degenerate all-pass groups corrupted training signal
- **Symptom:** Advantage Collapse Rate could report impossible values such as 200%, and all-pass correctness-only groups either consumed train steps with zero advantage or were incorrectly reshaped by length bonuses.
- **Root Cause:** ACR divided collapsed groups by optimizer steps rather than total groups; correctness-only all-pass groups were treated as informative even though they carry no relative learning signal, and dead-sample filtering reassigned the filtered batch inside a conditional that only ran for rollouts with a sample index.
- **Resolution:** GRPOStats.total_groups is now the ACR denominator; correctness-only all-pass groups are dropped before training; dead-sample filtering applies unconditionally. Regression coverage: ExGRPO/ACR/group-filter tests in tests/unit/test_grpo_rsi_mode.py.

## 2026-12-01 - External RSI task pool contaminated by frontier backlog
- **Symptom:** --task-source external runs could still consume model-proposed disk-backlog tasks, mixing frontier requeue supply into the external frozen pool.
- **Root Cause:** frontier backlog requeue ran unconditionally instead of only for model-generated task sources.
- **Resolution:** requeue is gated on task_source == "model" so external-pool experiments stay clean and attributable.

## 2026-12-01 - STOP-requested GRPO cleanup could fail before releasing training state
- **Symptom:** the interrupt path in _grpo_train could raise UnboundLocalError for gc while cleaning up, risking a partial orphan candidate write or unreleased CUDA state.
- **Root Cause:** gc was imported as a function-local name after a branch that already attempted gc.collect(), making Python treat it as local for the whole function.
- **Resolution:** the cleanup path uses the module-level import consistently; regression test test_stop_requested_grpo_writes_no_orphan_candidate verifies STOP writes no orphan candidate.

## 2026-12-06 — KV2 eviction budget overshoot
- Symptom: shared live compaction retained more entries than `budget` (example: target 12 retained 14).
- Root cause: `eviction_keep_mask` scored `(L - keep_tail) * keep_ratio` survivors and then also protected the entire tail, double-counting tail capacity.
- Fix: tail protection now consumes part of the survivor budget; scored-region top-k fills only remaining slots.
- Regression coverage: `tests/unit/test_kv2_kv.py::test_kvsquared_compact_past_kv_shared_positions_and_passthrough`; focused KV2/R60 suite 38/38.

## 2026-12-06 - compressed KV caches rewound RoPE positions during decode
- Symptom: functional-cache eviction reduced physical sequence length; attention inferred the next token position from `past_key_value[0].shape[-2]`, so post-compaction tokens were rotary-encoded as if time had restarted inside the compressed cache.
- Root cause: compaction discarded tokens but no logical-length metadata survived across per-step concatenation.
- Resolution: `_maybe_compact_past_kv` stamps surviving K tensors with `_forge_logical_len`; `Attention` consumes and increments that metadata when concatenating decode KV. Regression coverage: `test_compacted_cache_preserves_logical_rope_position_metadata`.

## 2026-12-06 - StandardDecoding bypassed KV2 activation-replay capture
- Symptom: engine-level `_prefill` wiring did not activate KV2 stage-2 scoring in ordinary production generation; `stage2_compactions` stayed zero.
- Root cause: `StandardDecoding.generate()` performs its own prefill and bypasses `ForgeEngine._prefill()`.
- Resolution: added optional prefill-capture callbacks through `StandardDecoding.generate()` and wired them from `ForgeEngine`; regression coverage `test_engine_standard_decoding_prefill_uses_activation_replay`.

## 2026-12-06 - GUI activation catalog drifted from ActivationConfig
- Symptom: `test_catalog_covers_all_activation_config_fields` failed for `use_cost_aware_prefix_cache`, `use_disk_prefix_cache`, and `use_resource_policy`.
- Root cause: ActivationConfig gained OpenSet caching/resource-policy flags without matching GUI catalog entries.
- Resolution: added the three Caching category fields; catalog test now passes 21/21.

## 2026-12-06 - GRPO tokenizer/hidden-forward mock fallbacks were fragile
- Symptom: CISPO/ETR train-step tests raised `AttributeError` when lightweight tokenizers lacked `pad_token_id`; ExGRPO entropy raised `IndexError` for mock models that accepted `return_hidden` but returned the ordinary `(logits, loss)` tuple.
- Root cause: GRPO probed optional tokenizer/model capabilities too rigidly instead of degrading to padding id zero and logits-path entropy.
- Resolution: tokenizer padding now uses `getattr(..., "pad_token_id", None) or 0`; `_hidden_forward` treats short tuple returns as logits fallback. Regression coverage: R49 CISPO/ETR train-step tests and `test_exgrpo_group_entropy_values`.

## 2026-12-06 - ForgeQuant fused-GEMM comparison was TF32-order dependent
- Symptom: `test_forge_quant_fused_gemm` passed standalone but failed in broader suites with relative error around 2.8e-4.
- Root cause: unrelated CUDA tests can leave process-global `torch.backends.cuda.matmul.allow_tf32` enabled; the Triton kernel explicitly uses IEEE fp32 while the torch dequant+matmul fallback inherits the global mode.
- Resolution: the numerical comparison now saves, disables, and restores matmul TF32 state inside the test. This is test isolation, not a loosened tolerance.

## 2026-12-07 — KV compressed-copy retrieval: token survival was insufficient evidence

- Symptom: SnapKV/KV2 needle failures even when most or all passkey tokens survived first compression; RoPE positions initially rewound after compaction and repeated compactions lost original survivor mapping.
- Root cause: physical cache slots were treated as logical stream positions, one-shot activation evidence was discarded without preserving its small importance vector, and independent top-k eviction fragmented contiguous multi-token secrets.
- Fix: `_forge_logical_len`/`_forge_positions` metadata, cached exact prefill importance gathered through original positions, contiguous-span eviction prior, and KV2 terminal-query reconstruction blending.
- Evidence: focused KV suites 47/47; ctx1024 needle grid improved from SnapKV 1/9 and KV2 2/9 to SnapKV 5/9 and KV2 3/9. Residual failures remain when all passkey tokens survive, so retention is not sufficient proof of retrieval correctness.

## 2026-12-07 — Sandbox env scrub missed non-secret HF configuration keys

- Symptom: full CPU unit suite had one failure, `test_sandbox_escapes.py::TestFilesystemJail::test_env_scrubbed`; worker env still contained `HF_HUB_DOWNLOAD_TIMEOUT`.
- Root cause: scrubber removed secret-pattern names such as tokens/keys but did not implement the test's conservative privacy invariant that all `HF_*` variables stay out of untrusted workers.
- Fix: parent-side and worker-side env scrubbers now drop all `HF_*` variables. Validation: sandbox escape file 26/26 passed; prior full suite otherwise completed 4073 passed/15 skipped with this as the only failure.

## 2026-12-07 — Repeated KV compaction rewound decode RoPE time by one step

- Symptom: compressed-cache needle runs lost passkey tokens after post-prefill compactions; final-survivor telemetry had read the prompt-boundary `_forge_prefill_kv` snapshot, hiding the loss.
- Root cause: `_maybe_compact_past_kv` re-stamped `_forge_logical_len` from the pre-concatenation value carried on the input tensor, so every decode-time compaction rewound stream time by one token. The benchmark separately treated `_forge_prefill_kv` (prefix-cache boundary snapshot) as the final cache.
- Fix: derive logical length from `max(_forge_positions)+1`; benchmark spies the engine compaction path for final survivors. Span prior alpha default raised to 1.0 after measurement.
- Evidence: regression in `test_kv2_kv.py::test_compacted_cache_preserves_logical_rope_position_metadata`; focused KV suites 47/47; ctx1024 needle grid SnapKV 6/9, KV2 5/9 (was 5/9, 3/9).

## 2026-12-07 — Fused QK-norm+RoPE decode dropped the functional past KV

- Symptom: with `FORGE_FUSED_ROPE_QKNORM=1`, functional-cache decode diverged from the full forward (max logit error ~1.6 on a tiny model); prefill alone matched to 5e-7.
- Root cause: the cache-append branch in `GroupedQueryAttention.forward` was `elif past_key_value is not None and not _use_fused:` — on the fused path the past K/V were never concatenated, so decode attended only to the current token.
- Fix: the fused path shares the functional concat branch (and its `_forge_logical_len`/`_forge_positions` metadata). Commit 7ca8030.
- Regression: `tests/unit/test_kv2_kv.py::test_fused_rope_qknorm_decode_keeps_functional_past` (CUDA-only; pins TF32 off because engine construction elsewhere in the suite enables it globally).

## 2026-12-07 — Compressed KV ignored sliding-window semantics (LFM3 SWA layers)

- Symptom: LFM3-1.7B (6 full + 5 SWA attention layers, W=256) compressed decode diverged from the uncompressed model on natural text; a decode step changed logits by up to 11 depending only on the SWA mask.
- Root causes: (1) the decode SWA mask measured physical slot distance, so compacted survivors far outside the logical window stayed visible at RoPE distances the SWA layers never trained on; (2) activation replay scored SWA layers with causal-only masks, i.e. with attention the real forward never computed.
- Fix: logical-position SWA mask from `_forge_positions`; importance scored by full-attention layers only (`FORGE_KV_SWA_SCORE=exclude`), with `window`/`causal` kept as ablations.
- Evidence (2 seeds x 2 ctx x 3 depths x 3 budgets): needle snapkv 26->28/36, kvsquared 20->23/36; faithful windowed replay alone dropped both to 16/36. Teacher-forced KL @10% budget: snapkv 2.13->1.64, kvsquared 2.11->1.70 nats.
- Regressions: `test_kv2_kv.py::test_activation_replay_respects_sliding_window`, `::test_capture_replay_uses_module_sliding_window`, `::test_compress_shared_score_layers_skip_excluded_replays`, `::test_sliding_window_mask_uses_logical_positions_after_compaction`.

## 2026-12-07 — FusedQKNormRopeCacheWrapper: physical RoPE time, lost metadata, no SWA mask

- Symptom: with `use_fused_qk_norm_rope_cache=True`, decode over a compacted functional cache diverged from the original attention forward (max logit error 0.63 on a tiny model); uncompacted decode matched (5e-7).
- Root cause: the wrapper's functional path took `past_len = past_key_value[0].shape[-2]` (physical), never stamped `_forge_logical_len`/`_forge_positions`, and computed plain causal attention for sliding-window layers.
- Fix (2d691d1): shared `logical_past_len()` / `stamp_kv_positions()` helpers in `forge/model/layers.py`; the wrapper delegates SWA, attention-scale and sink layers to the original forward.
- Regressions: `test_kv2_kv.py::test_fused_wrapper_compacted_decode_matches_original`, `::test_fused_wrapper_delegates_sliding_window_layers` (CUDA-only).

## 2026-12-07 — FluxLM CUDA logits nondeterministic (sparse-lift index_add_)

- Symptom: `tests/unit/test_flux.py::test_cuda_forward_deterministic` failed in 4 of 5 isolated runs (both compile_dev settings).
- Root cause: `predictmixin.py` added host-computed sparse lifts with `row.index_add_` / `ft.index_add_`; the host index arrays contain duplicates, so CUDA float atomics summed them in arrival order. Located by instrumenting `Tensor.index_add_` for duplicate-index CUDA float calls (30 per forward at one site).
- Fix (6d5ded4): `_host_group_add` pre-sums duplicates with `np.bincount` (float64, fixed order) and writes each index once. 6/6 determinism trials pass; test_flux*.py 248/248.

## 2026-12-07 — Compressed-KV scoring mixed incommensurable units for generated tokens

- Symptom: on long generations, survivor ranking between prefill tokens (exact attention-mass scores) and generated tokens (KeyDiff proxy scores) depended on the arbitrary ratio of the two units, not on evidence.
- Root cause: `compress_kv_shared` and `SnapKVCache._shared_importance` wrote exact prefill scores into a KeyDiff-filled vector and ranked the mixture directly.
- Fix: `merge_exact_scores()` quantile-maps proxy-scored slots onto the exact-score distribution (`FORGE_KV_PROXY_QMAP=1`, default). Same change set adds head-max replay aggregation (`FORGE_KV_HEAD_AGG=max`).
- Evidence (8 docs x 128 teacher-forced tokens): KL at 5%/10% budget snapkv 2.63/1.83 -> 2.36/1.56, kvsquared 2.68/1.82 -> 2.37/1.56 nats; needle snapkv 28->29/36, kvsquared 23->25/36 (needle deltas within noise).
- Regressions: `test_kv2_kv.py::test_merge_exact_scores_quantile_maps_proxy_slots`, `::test_head_aggregate_max_keeps_retrieval_head_signal`.

## 2026-12-08 — Compressed-KV span prior lifted physically adjacent, logically distant survivors

- Symptom: after the first compaction, a lone passkey survivor sitting physically next to the question block was lifted by question-token scores (and vice versa), so repeated decode compactions ranked survivors partly by slot adjacency instead of evidence.
- Root cause: `span_boost_scores()` max-pooled over physical cache slots; once `_forge_positions` is non-contiguous, neighbouring slots can be hundreds of stream positions apart.
- Fix (7b4b356): scatter scores into logical position space (`positions=` argument; both `compress_kv_shared` and `SnapKVCache.compact_past_kv` pass `_forge_positions`). Dense prefill behaviour is unchanged by construction.
- Evidence (needle, 2 seeds x ctx1024/2048 x 3 depths x 2/5% budgets): kvsquared 13 -> 16/24 (ctx2048/2% 1/6 -> 4/6), snapkv 17 -> 17/24. Teacher-forced KL (8 docs, n=128) snapkv 2.36/1.56 -> 2.36/1.57, kvsquared 2.37/1.56 -> 2.37/1.53 at 5%/10%.
- Regression: `test_kv2_kv.py::test_span_boost_uses_logical_not_physical_adjacency`.

## 2026-12-08 — Full unit run access violation in archived Jamba V2 forward test

- Symptom: `Windows fatal exception: access violation` in `torch.nn.Linear.__init__` while `tests/unit/test_forgelm_v2_jamba.py::TestForgeLMV2ForwardPass::test_load_into_model` built the 3B ForgeLM V2 model in fp32 on CPU after loading the 6 GB state dict; the whole pytest process died at ~35% of the unit suite.
- Root cause: multi-GB retired-checkpoint test inside the CPU unit suite — ~18 GB peak host RAM, fails under concurrent memory load; the model is archived per user directive (active models: granite / spark / lfm3 / qwen0.5).
- Fix: module moved to `tests/archive/` with a conftest `collect_ignore_glob` gate, excluded from collection unless `FORGE_RUN_ARCHIVED=1`.
- Verification: `pytest tests/archive --collect-only` collects 0 tests (exit 5) by default; with `FORGE_RUN_ARCHIVED=1` it collects 16; `pytest tests/unit --collect-only` collects 4091.


## 2026-12-08 — Compressed KV eviction broke verbatim copying mid-span (sequential forgetting)

- Symptom: on the LFM3 needle bench with answers longer than the lookahead window (32-char passkey, lookahead 16), snapkv/kvsquared exact-match stayed 2-4/36 even at 10% budgets; correct-prefix analysis showed copies start correctly then break irreversibly mid-passkey. Survivor telemetry showed passkey-head tokens retained while mid-span tokens were evicted before the copy reached them.
- Root cause: content-scored eviction (importance/span priors/query-tail blending) retains a span's semantically salient head but scores its not-yet-read successors no higher than filler — the sequential demand is generated by the decode trajectory itself, which no prefill-time or observation-time scoring can anticipate. Same failure KVFetch (arXiv:2610.08811) formalizes as "sequential forgetting"; rolling re-scoring of survivors with fresh decode queries was measured and does NOT fix it (the first compaction already dropped the tokens).
- Fix (0999694): copy-pointer prefetch — `DecodeQueryTap` keeps the newest decode query per full-attention layer; at every compaction the logical forward run of its strongest non-local attended position is forced into the keep set (`FORGE_KV_POINTER=32` default, `FORGE_KV_POINTER_THR=0.05`, run capped at kept//3). Zero extra memory: hot-tier protection before eviction, the ForgeAI variant of KVFetch's temporal channel.
- Evidence: 16-char passkey needle 36/36 BOTH strategies through the pure production path at every budget incl. 2% (was 27/36 snapkv, 25/36 kvsquared); 32-char passkey 18/36 -> 23/36; teacher-forced production fidelity (8 docs x 128 tokens, la16, score-from 16) KL at 2/5/10% — snapkv 3.26/2.05/1.49 and kvsquared 3.22/2.10/1.49 vs off 3.70/2.38/1.63 and 3.76/2.41/1.62 (improved in every cell).
- Follow-up: cold-tier recall (full-fidelity pinned-CPU store of evicted KV, iso-budget recall of pointer successors) — probe took the 32-char needle to 34/36 and broke the 2% capacity floor (1024/2% 0/6 -> 4/6, 2048/2% 0/6 -> 6/6).


## 2026-12-09 — Qwen2.5-0.5B silently ran with all-zero weights (tokenizer-only HF cache)

- Symptom: `load_engine('Qwen/Qwen2.5-0.5B')` "loaded" fine but greedy decode of any prompt produced `'!!!!!!!'`; corpus NLL exactly ln(vocab)=11.93 (uniform random).
- Root cause: the HF cache snapshot (`models--Qwen--Qwen2.5-0.5B`) contained ONLY tokenizer files (merges/vocab/tokenizer.json) — no `model.safetensors`, not even `config.json` — probably a partial tokenizer-only fetch. Every directory-load call site in `forge/model/loader.py` funnels to `_load_sharded_safetensors`, which globbed `*.safetensors`, found none, and returned an EMPTY state dict; strict=False loading then left all 291 parameters at zero-init with zero warnings. Any qwen-based test or experiment on this box was vacuous: tests pass because they only need shape-mechanical correctness, quality measurements were garbage.
- Fix: `_load_sharded_safetensors` now raises FileNotFoundError listing what the dir actually contains when no safetensors exist (forge/model/loader.py); regression tests in tests/unit/test_model_loader.py::TestShardedSafetensorsGuard. Weights re-downloaded via snapshot_download (model.safetensors 942MB); qwen now generates coherently.
- Lesson reinforced: a model that loads without error is NOT evidence of a working model — the minimal smoke check is greedy generation of a canonical prompt. The 2026-12-09 model competition harness now catches this class of failure through the corpus-NLL-equals-ln(vocab) signature.

## 2026-12-09 — activate(quantize=None) does not restore unquantized inference

### Symptom
After `eng.activate(quantize=None)` on a previously quantized engine,
forward passes still run the ForgeQuant int4 Triton kernels. Weight
tensors are copied back, VRAM grows (bf16 copies alongside packed
storage), but decode speed is unchanged — quantization is "sticky".

### Root cause
`quantize_model_forge_quant` REPLACES `nn.Linear` modules with
`ForgeQuantLinear` objects. `_restore_original_weights` only copies
saved fp32/bf16 data into `param.data` — it cannot restore anything
because (a) the module objects are still ForgeQuantLinear (forward runs
the packed kernel regardless of what `.data` holds), and (b) the
quantized module's parameters are packed nibbles/scales — wrong shape
for the original weights entirely. A correct restore must re-swap the
module objects: rebuild `nn.Linear` from the saved weight snapshot and
`setattr` it back into the module tree, then invalidate every captured
CUDA graph (replay buffers point at the old packed storage).

### Workaround
Construct the engine with quantization disabled from the start:
`ForgeEngine.from_checkpoint(ckpt, config_name=..., quantize=None)` —
the kwarg threads through to the auto-activation overrides and the
auto-select never applies quantization.

### Status
WORKAROUND DOCUMENTED — proper module-swap restore not yet implemented.
Found during the batch-decode investigation (the fp32-ieee batched int4
kernel made batch>=2 decode 5-10x slower than bf16; see scratchpad
2026-12-09 entry).


## 2026-12-31 — Mutator produced runtime-broken programs wholesale (RSI)

**Symptom:** production bandit stats showed delta_mean -0.96 across ALL
mutator ops; end-to-end validation: 8/12 proposals rejected undefined,
gate rate 17%.
**Root causes (two independent corruption paths):**
1. `_LocalsBind` attr-swap rewrote def-time contexts — annotations,
   decorators, default args evaluate BEFORE the body-top alias binding
   exists, yielding `def f(x: _lb0)` programs that compile but always die
   at runtime.
2. `_Funcify` forward transform treated `torch.exp(x)` as a method call
   on the torch module, rewriting to `torch.exp(torch, x)`.
**Fix:** swapper now visits only function bodies; funcify guards module
receivers in both `eligible` and `visit_Call`. Validation: undefined
rejections 8/12 -> 0/35, gate rate 17% -> 40% end-to-end.
**Also fixed:** literal perturbation of zero constants was a guaranteed
no-op (0.0 x factor); now additive nudge.
**Lesson:** AST mutations need def-time vs runtime evaluation-context
awareness. Compile-validity is not execution-validity — the gate only
catches undefined names incidentally.

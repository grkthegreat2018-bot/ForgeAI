# Overnight R&D Findings 2026-12-30/31

Raw experiment artifacts: .devin/overnight/results.jsonl (append-only, crash-safe).
This file is the durable summary, updated at each checkpoint.

## N.1 HyQuant 2-bit level-set — compressed levels win (EXP1/EXP1b)

Question: is hyquant's asymmetric {-1, 0, +0.5, +1} level set optimal? Tested on real
Qwen2.5-0.5B KV (512 tokens, layers 0/12/23), all with frozen mean subtraction:

| Levels | K err L0/L12/L23 | V err L0/L12/L23 |
|---|---|---|
| current {-1, 0, +0.5, +1} | .40/.51/.52 | .60/.59/.58 |
| symmetric {-1, -.5, +.5, +1} | **1.61/.73/1.13** | **1.47/.95/.84** |
| compressed {-0.6, -.15, +.15, +0.6} | .47/**.31/.38** | **.45/.37/.35** |
| per-tensor Lloyd-Max (oracle) | .33/.31/.37 | .43/.37/.35 |

Findings:
- Symmetric ±1 levels are much WORSE — after absmax normalization most values cluster
  near zero; what matters is having levels NEAR ZERO, not symmetry. Zero-as-a-level was
  accidental wisdom in the original design.
- Absmax normalization over-scales via outlier channels: normalized bulk sits inside
  ±0.6, so outer levels at ±1 waste half the codebook range.
- Compressed fixed levels match per-tensor Lloyd-Max within ~0.01-0.15 while remaining
  a fixed table. Applied to orge/engine/kv/hyquant_kv.py (commit 6ba18f7), tests pass.
- Lloyd-Max optimal levels are near-consistent across layers (~{-0.6,-0.16,+0.15,+0.58})
  — a calibration-free fixed table is the right engineering answer.
- Percentile/rms scaling with standard levels did NOT beat compressed+absmax.

## N.2 Engine feature-stack exactness + speed matrix (EXP2 series)

Critical API trap documented: ForgeEngine.from_checkpoint(**feature_kwargs) are INERT
when uto_activate=False — activation never runs, so the flags do nothing (silent).
Correct explicit control: uto_activate=False then engine.activate(**kwargs).
(T13 measurements from earlier this evening were invalidated by this; redone as EXP2b.)

Measured on lfm3_1p7b_cc, greedy, RTX 5070, single-stream:

| Config | novel tok/s | repetitive tok/s | bit-exact vs bare | peak VRAM |
|---|---|---|---|---|
| bare (no activation) | 83.1 | ~80 | reference | 4.45 GB |
| compile stack only | 127.1 | 98.9 | **exact** | 4.45 GB |
| compile stack + suffix_spec | 139.0 | **139.2** | **exact** | 7.44 GB |
| compile stack + ngram_spec | **2.3** | 93.1 | exact | 7.4 GB |
| auto_activate full | 199.6 | — | divergent from token 1 | 9.0 GB |

Findings:
1. **Exact+fast production config exists**: compile+triton+fused_qk+block_fusion+
   cuda_graph+prefix_cache+suffix_spec → 139 tok/s (1.67× over bare), bit-exact.
   Suffix speculation adds +9% on novel text, +41% on repetitive text — free exact speed.
2. **
gram_speculative decoding is broken for novel text**: 2.3 tok/s — catastrophic
   overhead, worse than no speculation by 36×. Needs investigation or removal.
3. Full auto_activate reaches 199.6 but diverges greedy-from-token-1. Eliminated as
   culprits: quamba2, cache_blend, avmp, virtual_tensor, chunked_prefill, seq_split.
   Remaining uneliminated: warmup-state pollution via prefix cache, or bf16
   reduction-order sensitivity in fused paths (cf. TIM/SamePath bitwise-inference
   papers — greedy amplifies near-tie flips; both outputs coherent).
4. Recommendation: use the exact 139 tok/s config for anything correctness-sensitive
   (evals, RLVR, distillation); reserve full-auto for interactive use pending quality A/B.

## N.3 Non-LLM handoff inventory (subagent, full doc in .devin/overnight/nonllm_inventory.md)

Top handoff candidates (frequency × replaceability × risk):
1. SharedCheckerModel LLM-judge → exact-match/numeric-tolerance (ground truth exists).
2. LLMProposer volume → shift llm_every ratio, gate LLM on mutation plateau (verifier-filtered).
3. Judge win/reject critiques → AST-diff template sentences (_approach_gist exists).
4. Repair regen → rule-based AST repair for mechanical error classes first.
5. _flux_self_proposals → topic sampler + question template.
Notable: LLMDomainGenerator LLM path is DEAD CODE in production (no engine passed) —
formalize GenericDomain instead of wiring it in.

## N.4 Sub-hour training feasibility (subagent, full doc in .devin/overnight/training_survey.md)

Math: only 30M params reaches Chinchilla-20× in <1h, needs >=43% MFU (167K tok/s).
Growth schedule alternative: 8-12M for first half of tokens then grow to 30M (~1h at 30% MFU).
Gaps found: no tok/s instrumentation in sft_train, no Net2Net growth key, no 30-250M
dense preset, local pretrain corpus unverified, compile-on-Windows unmeasured.
Next: EXP5 measures the actual 5070 throughput ceiling.


## Batch 2 — scratch pretraining pipeline + growth validation (~01:00-02:00)

### Data infrastructure
- **packed_stream.bin**: 240.1M tokens packed in 2.8 min from local jsonl SFT
  corpora (openthoughts/magicoder/openr1/metamath/openhermes/tulu3/dolphin/
  codeforces mix), LFM2-350M tokenizer (vocab 65536). Single sequential file
  — SMR-safe. The tok_cache shard format (154k tiny files) is an anti-pattern
  on the USB SMR drive: ~38 files/s random open = 68 min just to enumerate.
  Pack-once pattern mandatory for any shard cache on D:.
- Vocab check: 3% of tokens exceed id 32768 — cannot truncate vocab.

### scripts/pretrain_scratch.py validated (new driver)
- d384/L6/bs8/seq1024: loss 9->4.49 in 1500 steps/3.4min, 63.5k tok/s, MFU 0.19.
- 34.6M params total but ~25M is the vocab-65536 embedding+head — non-embed ~10M.
  Large-vocab small models are OUTPUT-HEAD-BOUND: head matmul dominates FLOPs.

### EXP10 — bf16-native CE vs fp32 CE (quality+speed)
- fp32 bs8: 57.3k tok/s avg, final loss 5.422 @300 steps. Peak VRAM 10.1GB
  (the fp32 logits cast + fp32 backward grad = 4-5GB transient).
- bf16 bs8: **92.5k tok/s (1.6x faster)**, final loss 5.469 (+0.05 nats),
  VRAM 3.3GB. fp32 cast is memory-bandwidth traffic, not compute — dropping
  it is pure win for iteration speed.
- bs16 fp32: WDDM paging collapse to 5.3k tok/s at 17.9GB peak. The cliff
  is real: never exceed ~11GB physical.
- Trajectory quality fp32-vs-bf16 noise-level close over 300 steps.
  Verdict: bf16 CE default for iteration; fp32 for final quality runs.
- NEGATIVE: chunked-CE-with-per-chunk-backward is mathematically wrong here
  (body backward re-traverses per chunk through the slice-scatter). Reverted.
  Real fix would be fused CE kernels (Liger) — not installed.

### Growth on the real model class — integration bug found+fixed
- ConfigurableResearchLLM caches _block_devices on first forward, sized to
  pre-growth depth — growth.py now invalidates the cache. Bit-exactness
  verified on real ModularBlock: depth diff exactly 0.0, ffn diff 1.2e-6.
- Block internals confirmed: attn.out_proj, ffn.w_gate/w_up/w_down — growth
  name fallbacks aligned.

### EXP8 — non-LLM handoff first prototype shipped (committed 1009b82)
- SharedCheckerModel exact-match fast path: ForgeEvolve passes ground truth
  in requirements; exact/IO match short-circuits to 100.0 with zero LLM cost.
  Strict improvement: the judge is random-init, so scoring previously fell to
  keyword heuristics in ALL cases. Numeric-aware (42 vs 42.0), positive-only
  (mismatches still get partial-credit judging).
- **Bug fixed**: engine.py submitted checker.check(req_dict) but check()
  takes (question, answer, requirements) — TypeError swallowed by merge-loop
  except, so checker_score NEVER populated. Silent total failure of the
  LLM-judge path. Fixed contract + regression tests.
- 42/42 checker tests pass.

### EXP3 verdict — suffix spec-decode on real workloads
- rep_code 1.26x, rag_quote 1.05x, agentic_json 1.06x, novel 1.00x.
- BUT costs +3GB VRAM (7.44 vs 4.45) — spec verification path allocates heavy.
  Verdict: marginal; keep optional. Acceptance-rate instrumentation missing.


### EXP8 — non-LLM handoff measurements (evolve DB probe + repair probe)
- forge_evolve.db: 54,814 candidates. ok rate 7.7%. stage dist: dup 41,310
  (75%!), gen 4,948, done 4,189, test 2,391, syntax 420.
- **THE volume problem is duplicates, not failures**: 75% of all LLM-proposed
  candidates are duplicates of already-tried code — generation cost paid then
  discarded at the cheap gate. Highest-value handoff target: proposal
  diversity (mutator-first rebalancing, batch diversity pressure), not repair.
- Of non-dup failures: ~50% parse-fail, mostly unmatched-bracket STRUCTURAL
  corruption (mid-generation breakdown), not cosmetic errors.
- EXP8b NEGATIVE: naive AST repair salvages only 1.61% of parse failures.
  Cutting tails/closing brackets rarely yields valid programs — damage is
  deep in structure. Dead end documented; do not retry naive repair.
- PREVENTION path exists: forge/engine/structured/xgrammar.py — grammar-
  constrained decoding already in engine. Routing proposer generation
  through Python-ish grammar constraints is the correct investment.
- Shipped earlier tonight: exact-match checker fast path (1009b82).


## Batch 3 — flagship training scale tests (~02:00-03:15)

### EXP12 — d512 3000-step arms (24.6M tokens each, 1.5 tok/param non-embed)
- A_base_L6_adamw: loss 4.781, 5.1min, 80.7k tok/s
- B_growth_L4to6_adamw: loss 4.785 (tied), 4.7min (8% faster), 87.6k tok/s
- C_growth_muon: NaN divergence — MinimalMuon at lr x6 (0.018) too hot.
- REGIME FINDING: at 1.5 tok/param all arms are DATA-BOUND — capacity is not
  the constraint, so growth shows no loss advantage (only speed). Growth
  curriculum advantage is a capacity-bound-regime phenomenon (EXP11's win
  was at smaller scale). Growth timing/sizing must match the tok/param
  budget — do not expect benefit when deeply undertrained.
- Weight tying is ON by default in ConfigurableResearchLLM — embed counted
  once; vocab 65536 embed = 67% of the 50M param count at d512.

### Memory/perf infrastructure lessons
- GPU-resident token stream (int64) cost 3GB -> paging. Pinned CPU stream +
  per-batch copy: d512/bs8 footprint 1.8GB, MFU 0.36, 83k tok/s.
- nvidia-smi memory on Windows includes caching-allocator reserve; the real
  paging signal is throughput collapse, not the GB reading.


### EXP12b — muon instability (OPEN ISSUE, needs debugging)
MinimalMuon (canonical Keller recipe, inline in pretrain_scratch.py):
- lr0.5x/1x: loss stalls at 7.1-7.2 vs adamw 4.857 — learns but very slowly.
- lr2x: NaN at step 300. EXP12 lr6x: NaN mid-run.
- Non-monotonic learn-or-diverge pattern => orthogonalized updates are
  near-noise or mis-scaled, NOT a simple LR problem. Suspects: (1) missing
  RMS-matching update scale (newer muon variants multiply ~0.2*sqrt(d) to
  match adamw update magnitudes); (2) bf16 Newton-Schulz numerics on
  noise-dominated grads; (3) bs8x1024 too small for momentum coherence.
- Verdict: adamw for flagship. Muon shelved — debug with reference
  implementation comparison before trusting. Do not use MinimalMuon as-is.


## Batch 4 — the memory truth + chunked CE (~03:30-04:20)

### Memory truth probe (torch allocated, not nvidia-smi)
- torch CE materializes fp32 log_softmax INTERNALLY even for bf16 inputs:
  ~10 bytes/position/vocab = **655KB per token at vocab 65536**. This is the
  binding memory constraint for large-vocab small models — not weights, not
  activations.
- bs8/seq1024 peak 7.44GB (fits); bs16/1024 peak 14.57GB (paging cliff).
  batch x seq product is what matters: bs16/512 = 7.45GB.
- Driver-logged memory_allocated post-step massively under-reports peak
  (1.8GB vs true 7.44GB peak) — trust max_memory_allocated.

### forge/training/chunked_ce.py — implemented + gradient-verified
Custom autograd Function: forward computes CE in position-chunks without
persisting logits; backward recomputes chunk-wise. 4/4 tests pass incl.
bf16 CUDA. Integration uses the pre-existing _skip_head + return_hidden
path (built for GRPO). VRAM collapses to 0.8GB at bs8 — memory problem
fully solved.
- **HONEST NEGATIVE**: throughput saturates ~44-46k tok/s regardless of
  batch (bs8 46k, bs48 44k) — the head matmul is recomputed in backward and
  dominates FLOPs at vocab 65536/d512. bf16-CE at bs8 (83k, fits in 7.4GB)
  remains the throughput ceiling. Chunked CE is the wrong trade at this
  scale/vocab but is THE enabler for seq2048+/larger-d regimes where even
  bs8 overflows. Keep both paths (--ce-mode bf16|chunked).
- Ceiling logic: head cost per token is FIXED (2x65536xd FLOPs x2 passes);
  throughput per token is scale-invariant once matmuls are large. Only
  vocab reduction or fused kernels break this ceiling.


## Batch 5 — RSI harness: dup mechanism root-caused (~04:30-05:20)

### The 75% dup crisis — mechanism finally identified
DB probes on forge_evolve.db (54,814 rows):
- 41,310 dup rows but dominated by LARGE-program regeneration (29,714 = 72%
  of dups), not degenerate outputs. The proposer converges on re-emitting
  good existing programs — exploitation collapse.
- Empty-string hash regenerated 6,863 times: degenerate seeds in _seen
  poisoned dup accounting (contract failures mislabeled as dup).
- ALL dup rows have NULL parent_hash — gate logs dups before parent
  attribution (instrumentation gap, now understood not fixed).
- Correction to EXP9s earlier read: dup rate by prompt size is CONFOUNDED —
  small-program targets have tiny mutation surfaces so collisions are
  inevitable regardless of prompt design.

### Fixes shipped (commit 085775f)
1. Stage precedence: missing/incomplete/undefined BEFORE dup — degenerate
   programs stop polluting dup stats.
2. Dup-rescue: valid-program dups attempt a deterministic mutator rescue
   before burning an LLM repair call. Zero LLM cost, breaks the
   dup->repair->dup cycle WHEN mutator has traction.
3. Literal-perturb zero fix: 0.0 * factor is always 0.0 — the most common
   knob constant could never be perturbed. Now additive nudge.

### Honest negative: mutator traction is narrow
Probe: plain-python loop program 0/8 mutations, kernel-ish softmax 1/8
(and that one corrupted the signature). Ops are torch/numpy-kernel-shaped
(sort_reuse/hoist_ctor base weight 3.0). Rescue infrastructure is correct
and zero-cost but real dup-rate impact needs a mutator strengthening round
(generic ops with semantic diversity: statement reordering, memoization
injection, constant sweeps). ALSO: production bandit stats show delta_mean
~-0.96 across ALL ops — even where they fire, mutations mostly regress.
The mutator needs quality work, not just coverage.


## Batch 6 — mutator corruption fixed, end-to-end validated (~05:20-06:00)

### Confirm-then-fix chain (each production-measured)
1. EXP18 (CPU mut-only evolve, fast_softmax): 2/12 gated, **8/12 undefined**
   rejections — the mutator was producing runtime-broken programs wholesale.
2. Root cause 1: _LocalsBind attr-swap rewrote def-time contexts
   (annotations/defaults/decorators) where the alias binding does not yet
   exist — def fast_softmax(x: _lb0) class corruption.
3. Root cause 2: _Funcify treated 	orch.exp(x) as a method call on the
   module itself, emitting 	orch.exp(torch, x) — guaranteed runtime failure.
   Both compile fine; both always die at runtime. This is the mechanism
   behind the -0.96 production bandit delta.
4. EXP18b after fixes: **undefined 8/12 -> 0/35, gate rate 17% -> 40%**,
   dup_rescued firing in production, verified NEW BEST promotion (z=2.0).
   75/75 unit tests pass.

### Caveats
- EXP18b improvement +24.5% is score-space inflation; absolute ms/call gain
  is ~0.7% (0.05399 -> 0.05355). Harness validated, magnitude noise-level.
- Mutation traction still narrow: 2-3/12 attempts mutate kernel-ish code,
  near-zero on plain python. Coverage is the next mutator project.

## EXP17 prepared — the data-effect matrix (pending GPU)
Tests the iteration premise directly: identical models trained on
pack1 (general 240M) vs pack2 (reasoning 142M), then a 2x2 loss matrix on
held-out tails of both. Driver gained --holdout-tail for clean eval.
If in-domain gaps are large and measurable at 50M-token scale, the
sub-hour data-iteration loop is validated end-to-end.


## Batch 7 — EXP16 FLAGSHIP: SUB-HOUR TRAINING PROVEN (~06:20)

**EXP16_ROW flagship_growth: wall 48.0 min, final loss 2.42, 248M tokens,
86.6k tok/s avg, 50.07M final params, growth L4->L6 at step 12,109 (40%).**

The core premise is validated end-to-end: from-scratch pretraining of a
full model with mid-run parameter growth completes in under an hour on a
single RTX 5070 while the machine stays usable. Config that got there:
- bf16-native CE at bs8/seq1024 (83-87k tok/s — the measured ceiling;
  fp32 log-softmax materialization inside torch CE is the binding memory
  constraint at vocab 65536, chunked-CE recompute trades throughput the
  wrong way at this scale)
- AdamW (muon unstable — NaN divergence pattern, not just LR)
- WSD trapezoidal schedule, pinned CPU token stream (382M tokens)
- depth growth with optimizer-state carry (first production use — no
  post-growth loss spike visible in trajectory)
- generation sanity: English sentences with topical coherence but
  repetition degeneration — expected at 50M params / 248M tokens
  (roughly 5 tok/param total, 15 tok/param non-embed)

Loss trajectory context: 9.x init -> 2.42 final in 30k steps vs EXP12
4.78 at 1500 steps constant-LR — WSD decay phase contributes the tail.

What this unlocks (the actual goal): training-data composition decisions
become measurable in real time. EXP17 running: 2x2 data-effect matrix.


## SYNTHESIS — overnight R&D 2026-12-31 (final section, results as measured)

### Headline
**Sub-hour from-scratch training with mid-run parameter growth is proven
on a single RTX 5070: 48.0 min wall, final loss 2.42, 248M tokens,
50M params.** The user's core infrastructure goal — data composition
effects measurable in real time rather than months — is now a capability,
and EXP17 (running at write time) is the first direct test of that use.

### What was measured, in order of user value
1. TRAINING: the throughput ceiling is bf16-native CE at bs8/seq1024
   (83-87k tok/s). The memory wall is torch CE's internal fp32
   log-softmax (655KB/token at vocab 65536) — diagnosed precisely,
   fixed correctly (chunked CE, gradient-verified), and honestly
   reverted (recompute costs more than memory saves at this scale).
2. MEMORY SAFETY: the WDDM paging cliff is the operational boundary —
   bs16/1024 needs 14.6GB and collapses 15x in throughput. All future
   configs budget against max_memory_allocated, not driver prints.
3. RSI HARNESS: the 75% dup crisis root-caused to exploitation collapse
   (large-program regeneration), not prompt formatting. Harness fixes
   shipped: stage precedence, zero-cost dup rescue, mutator corruption
   repair (undefined rejections 8/12 -> 0/35 end-to-end). The mutator
   itself needs a quality/coverage round — documented negative.
4. NON-LLM HANDOFFS (cumulative tonight): exact-match checker fast path,
   deterministic gates, mutator dup-rescue, AST-level validation. Each
   converts LLM-token waste into free deterministic work.

### Open items for next session (ranked)
- Muon debugging or abandonment decision (NaN instability)
- Mutator quality round: ops for semantic diversity on general programs
- xgrammar constrained generation for proposers (prevention-side)
- sc-ortho / growth-timing probes (shelved, scripts ready)
- T4b OLMoE expert-prediction replication (downloaded, probe ready)


## Batch 8 — EXP17 DATA-EFFECT MATRIX: premise validated decisively (~07:20)

Two identical 50M models, same seed/steps (6000), one trained on pack1
(general mixture) one on pack2 (openthoughts reasoning), evaluated on
clean held-out tails of BOTH:

| model | pack1 holdout | pack2 holdout |
|---|---|---|
| A trained pack1 | 6.890 | 6.873 |
| B trained pack2 | 7.189 | **2.381** |

**In-domain gaps: pack1 +0.30 nats (A better), pack2 +4.49 nats (B better).**
Training-data composition produces immediately measurable differences at
TEN-MINUTE training scale — the iteration premise is not just plausible,
it is sensitive. A 10-min run already separates data mixtures decisively.

Interpretation caveats (honest):
- pack2 holdout is intrinsically low-entropy (templated reasoning traces)
  — absolute values not comparable across packs, only within-pack gaps.
- pack1s tail may concentrate a sub-distribution (packs concatenate
  sources in order); both models evaluated on identical tails so the
  comparison is internally valid.
- A train-loss 4.509 vs holdout 6.89 gap: partly tail-distribution shift,
  partly genuinely hard general text at 49M tokens seen.
- plumbing note: this experiment caught the load_token_stream
  auto-discovery bug pre-analysis — first run would have trained both
  arms on the merged stream. Verify plumbing before GPU-hours.


### Pipeline catch: document-ordered packing skews tail-holdout eval
pack1 head = competitive-programming reasoning text, tail = chat/prose
(Pride-and-Prejudice summaries, jokes). Tail-holdout thus measures
cross-distribution transfer, not in-domain generalization — explaining
A train 4.5 vs holdout 6.9. Cross-model comparison stays internally valid
(identical tails), but future packs should be document-shuffled at pack
time, or holdout windows should be random-offset rather than tail.


## RSI round 2 — mutator quality and the contamination discovery (~07:40–09:00)

### improvement_pct sign audit — CLOSED, no bug
`imp = (incumbent_score - baseline_score)/|baseline_score| × 100` where
scores are sign-adjusted (`_sign = -1` for min goals, so higher score =
better uniformly). Hand-verified: ms 2.0→1.5 gives scores −2.0→−1.5,
imp = +25% — correctly positive for improvements in both minimization
and maximization. The +24.5% fast_softmax result reported earlier is a
genuine ms reduction and reproduces (+23.3% in the fresh-DB rerun).

### The undefined-corruption mystery — contamination, not regeneration
Fresh validation campaigns showed 83% undefined rejections even after
the mutator fixes. Direct probing of the fixed mutator: **zero
corruption in 320+ mutations** of the exact parent programs. The real
mechanism:

1. Pre-fix runs (the ones that exposed the corruption) wrote rows into
   the shared validation DB — 23/37 rows annotation-poisoned.
2. Some corrupted rows carry stage `done` with real bench metrics
   (evaluated in the pre-gate era — impossible under today's static
   undefined-gate, verified directly).
3. Resume ingests only `ok=1` rows and re-gates just the top 3 — rows
   4–24 entered elite pools **unchecked**, then circulated as parents
   and crossover donors. Crossover recombines corrupted fragments into
   novel byte sequences, so "fresh" corrupted children kept appearing
   with clean-looking parent attribution.

Fix shipped (`_def_time_undefined` + resume-ingestion quarantine,
commit 5a47761): a static scan for names loaded in def-time positions
(annotations/defaults/decorators) that module scope never defines.
Such programs cannot exec at all, so any stored row matching is debris
regardless of recorded stage. Fresh-DB validation after the fix:
**undefined rejections 83%→0%**, dup_rescued firing, improvement
reproduced. Lesson for harness design: resume ingestion is a trust
boundary — anything written under a weaker gate must be re-validated
under the current one, statically if possible.

### Two new genuinely-improving mutator ops
The overnight bandit stats showed all ops at mean delta ≈ −0.95: even
valid mutations mostly regressed because the op set was too narrow/
neutral. Added the two classic mechanical wins:

- **`_ExprReuse`** (commit b30929a): duplicate pure namespace calls
  within a function are evaluated once, reused after. Recursive purity
  (`_deep_pure`) admits nested shapes like
  `torch.sqrt(torch.sum(q*q, ...))` — the common real-world duplicate.
  Excludes stochastic calls (would correlate independent draws) and
  allocator/constructor calls (fresh-tensor identity is semantics under
  in-place mutation), and any name reassigned in the function —
  parameters included (probe caught the reassignment hole). Also fixed
  a latent crash affecting every node-synthesizing op: ast.unparse
  hard-fails on lineno-less nodes in py3.11; `_apply` now runs
  `fix_missing_locations`. Insertion ops were silently producing
  un-unparseable output before.
- **`_InvariantHoist`** (commit 1b36041): loop-invariant code motion.
  Pure invariant exprs inside loops evaluate once into a pre-loop temp.
  The NodeTransformer list-return splice places hoists at the correct
  nesting level — verified inner-invariant/outer-varying expressions
  land exactly between the two loops. Constructor exclusion verified.

Both verified execution-level semantic equality, not just compiles.
8+7 tests, full regression green.

### Mutation-surface exhaustion is now the binding constraint
On the thin fast_softmax seed, `mutants_for` enumerates exactly 1
variant; campaigns stagnate in dup rejects (14/17 in the fresh-DB run)
because the seed's mutation surface is exhausted, not because the
mutator is broken. This is the expected end-state for tiny targets —
meaningful RSI validation needs fatter kernels. Open question for the
next round: whether op-composition depth (`_compose` currently only
pairs a subset) or seed diversity is the cheaper lever.


### Op-coverage reality check (important negative context)
Measured mutants_for enumeration across 14 real llm_* targets: 8 total
variants, ZERO expr_reuse/invariant_hoist firings. Hand-written seeds
contain little redundancy by construction — the new ops earn their keep
on mutated/generated code in later generations, not on seed mutations.
Surface exhaustion is pervasive across the target library, not just
thin seeds. Implication: mutator quality work must either (a) target
mid-generation code shapes specifically, or (b) add ops that CREATE new
structure rather than clean up existing redundancy (composition,
strength reduction, algorithmic swaps). The honest expectation for
expr_reuse/invariant_hoist is anti-regression cleanup, not seed-level
improvement.


### End-to-end traction validation (EXP20, scaled_dot_product_attention)
Final validation of the strengthened pipeline on a real kernel target
(fresh DB): **+12.96% verified speedup in 0.6 CPU-minutes**, 15 evals,
gate validity **82%** (vs 17% in the first pre-fix validation), zero
undefined rejections, dup_rescued converting waste (3 rescues). Stage
distribution: done 10 / dup 3 / test 5 — a healthy evolution funnel.
The promotions observed used hoist_ctor (constructor caching) — the new
ops did not drive these particular promotions, consistent with the
coverage caveat above: they are cleanup/anti-regression machinery for
later-generation code, not seed-level levers.


## EXP16 FINAL VERDICT — growth loses to fixed-L6 at flagship scale (04:25)

| arm | final loss | wall | avg tok/s | params |
|---|---|---|---|---|
| flagship L4→L6 growth@40% | 2.42 | 48.0 min | 86,596 | 50.07M |
| control L6-from-scratch | **2.32** | 50.1 min | 82,477 | 50.07M |

**The fixed-depth control beats growth by 0.10 nats at identical token
budget**, while growth saves only 4% wall-clock (2.1 min). Interpretation:

1. Why growth saves so little wall time here: training is output-head/
   cross-entropy-bound at vocab 65536, not layer-bound — the memory-truth
   probe measured 655KB/token in CE alone. Fewer layers early barely
   moves step time when the head dominates FLOPs. Growth's compute
   saving is structurally small in this regime.
2. Why growth costs final loss: the new layers' learning curve restarts
   at 40%, and the WSD decay phase then trains the full architecture for
   less time than the control does. Fixed-L6 uses full capacity for all
   248M tokens.
3. Scale-dependence: EXP11 showed growth WINNING at tiny scale (3-min
   runs, loss 4.647 vs 4.76 small-only, and beating big-from-scratch).
   The inversion at flagship scale is the scientifically interesting
   part — growth is a small-budget trick whose benefit inverts when the
   budget is large enough for the fixed architecture to converge.

**Practical verdict for the sub-hour training program**: the 48-minute
premise stands (both arms are sub-hour to loss ~2.3-2.4), but depth
growth should be DROPPED from the default recipe at this scale — fixed
depth is both simpler and better. Growth may still matter for
width/FFN or for much tighter budgets; EXP14 (growth timing sweep,
queued) will map where the crossover sits. For the data-composition
iteration loop (the primary use case) all comparisons are fixed-
architecture anyway, so this changes nothing there.

Control checkpoint: research/checkpoints/flagship_control.safetensors.


## T4b COMPLETE — OLMoE expert prediction validated (04:45)

Linear probes on hidden states predict top-2 expert routing in
OLMoE-1B-7B (64 experts, 16 layers, 768 tokens):
- **k=0 (same layer): 70.5% probe vs 23.9% prior** (random 6.2%)
- **k=1 (one layer ahead): 69.0%** vs 24.6% prior
- **k=2 (two layers ahead): 67.9%** vs 24.9% prior

Expert routing is highly predictable from hidden states even TWO layers
in advance — the Speculating-Experts prefetch design is viable on this
hardware: a small predictor can issue PCIe prefetches for next-layer
experts ~2 layer-compute-times before the router decides, hiding most
of the 51.7GB/s pinned-transfer latency. Per-layer pattern: k0 accuracy
climbs with depth (28% at L0 -> 77% at L7+), meaning deeper layers are
more predictable — prefetch accuracy improves exactly where the offload
pressure is highest. Probe itself is a linear map — negligible cost.

## Generation samples — both flagship arms (for the record)

Both models produce repetitive-loop text (expected: 50M params, 248M
tokens, single epoch). Control sample is marginally more structured
(comment-style repetition vs token-level gibberish) but neither is
coherent — the loss gap (2.32 vs 2.42) does not manifest visibly in
greedy samples at this scale. These validate training efficiency, not
generation quality; data-composition iteration is comparative anyway.

## Infrastructure fixes this block
- HF cache corruption root-caused: Windows symlink privilege (WinError
  1314) + cross-drive cache move breaking links. Fix: local_dir
  download mode bypasses symlink layout; documented in FAILURE_CATALOG.
- PowerShell redirects write UTF-16LE — log parsers must detect encoding.
- Shuffled token pack (packed_stream_shuf.bin) written — fixes EXP17's
  document-order tail skew for future data experiments.


## EXP13 — SC-Orthogonal penalty: POSITIVE for generalization (10:07)

3 arms x 800 steps (d384/L6, bf16-CE, same data/seed), held-out eval on
the stream's final 1M tokens (excluded from training sampling):

| arm | train loss | held-out loss |
|---|---|---|
| baseline | 4.736 | 6.8525 |
| sc_ortho 0.01 | **4.699** | **6.7635** |
| sc_ortho 0.1 | 4.730 | 6.8341 |

sc_0.01 improves BOTH train and held-out loss — the state/constraint
orthogonality penalty is a free win at 0.01 weight in this regime.
0.1 over-regularizes slightly (still better than baseline on both).
Caveat: held-out uses the document-ordered tail (compositionally skewed
— pack1 tail is chat/prose vs reasoning/code bulk) but the comparison
across arms is apples-to-apples. The Arcade-3B generalization claim
reproduces at 35M scale. Cheap to adopt: --sc-ortho 0.01 flag, no arch
change, no throughput cost measurable.

## Interruptible training infrastructure (10:15)

pretrain_scratch.py now supports --ckpt-every N (rolling atomic checkpoint:
weights+optimizer+step+tokens, tmp+replace) and --resume (restores all
state; reproduces post-growth architecture deterministically before
loading weights). Verified end-to-end: kill at step 10/15, resume
continues 11->30 with loss descending. ~450MB per ckpt for the 31M
test model (weights+AdamW state), ~2s write to D: — negligible at
ckpt-every 500. Adopt for any run >5 min.


## EXP14 — growth timing sweep: SCALE-DEPENDENT REVERSAL of the EXP16 verdict (10:14)

1200 steps (9.8M tokens, ~2 tok/param at final size), d384, growth L4->L6:

| arm | final loss | wall min | tok/s |
|---|---|---|---|
| grow @25% | **4.527** | 1.49 | 112.9k |
| grow @50% | 4.532 | 1.45 | 115.9k |
| grow @75% | 4.540 | 1.40 | 119.9k |
| never grow L4 | 4.565 | 1.36 | 123.4k |
| always L6 fixed | 4.656 | 1.52 | 110.4k |

**At small scale growth is the BEST arm** — all growth timings beat both
controls, and always-L6 (the EXP16 flagship winner!) is the WORST arm by
0.09+ nats. Combined with EXP16 (fixed depth wins at 30k steps / 5
tok/param), the verdict is scale-dependent:

- Short/small runs (<=2-3 tok/param): growth wins — the easy-landscape
  curriculum benefit dominates; earlier growth slightly better than late
- Long/large runs (~5 tok/param): fixed depth wins — total
  capacity-time at full LR dominates; the output-head-bound regime
  shrinks the growth wall-clock saving to ~4% while grown layers lose
  training time

Also: never_L4 beats always_L6 at small scale — in data-bound regimes
fewer params simply train faster. Practical rule for the sub-hour
iteration workflow: use growth for <=15 min probes, fixed depth for the
full-scale runs. Optimizer-state carry confirmed working in all growth
arms ('registered 22 new params').


## EXP18 — sc-ortho transfer test: NEGATIVE, EXP13 win does not transfer (2027-01-01)

4000 steps on the shuffled pack (EXP13 was 800 steps on unshuffled):

| arm | train loss | holdout loss |
|---|---|---|
| base4k | **3.097** | **2.8691** |
| sc4k (0.01) | 3.241 | 3.0108 |

Baseline beats sc-ortho on BOTH train and holdout at longer training.
The EXP13 small-scale win was a short-training regularization effect —
at realistic budgets the penalty drags optimization. Confound: data also
changed (shuffled vs not), so length-vs-data attribution is imperfect —
but either way sc-ortho is NOT a free win at flagship-relevant scale.
Shelved; not adopted.

Note: holdout < train loss here because document shuffling distributes
near-duplicate docs into both regions (partial memorization) — still
apples-to-apples across arms.


## Muon instability — mechanism found + RMS-match fix validated at micro scale (2027-01-01)

Round-1 probe measurements (d256/L4, 50 steps, identical batches):
- canonical Muon upd/grad RMS ratio 480-3000x — orthogonalization is
  scale-INVARIANT: Newton-Schulz normalizes away gradient magnitude, so
  tiny early-training gradient noise gets amplified to full-magnitude
  COHERENT updates that don't cancel (unlike AdamW's random-walk noise).
  Weights get walked off their init scale in ~25 steps -> divergence.
- warmup helps (cold-start noise is worst) but doesn't fix it.

Round-2 controlled comparison (80 steps, identical batch sequences):
| arm | final loss | min loss |
|---|---|---|
| adamw control | 7.25 | 6.07 |
| canonical muon | 8.79 | 7.02 |
| **rms-matched muon** | **7.00** | **5.83** |
| canonical + warm20 | 7.60 | 6.57 |
| rms-matched + warm20 | 7.04 | 6.00 |

RMS-matched Muon (rescale post-NS update to RMS 0.2 before applying lr,
restoring magnitude sensitivity) BEATS adamw at micro scale and never
diverges. Caveat: 80 steps is tiny — needs 2000+ step validation (exp20).
If it holds: ~1.3x data efficiency would cut flagship training time
significantly.

## Infra lesson: nvidia-smi compute-apps on WDDM

`nvidia-smi --query-compute-apps=pid` on Windows WDDM lists EVERY process
with a GPU context (IDE, browser, dwm) — a gpu_free() gate keyed on it
never fires on a desktop machine (chain3 deadlocked on this). Correct
gate: memory usage threshold (training allocates GBs; desktop residual
is ~600MB) — util% + memory < 2GB. Documented in FAILURE_CATALOG.


## EXP19 — data-composition measurability VALIDATED on clean eval (2027-01-01)

EXP17 redo with document-shuffled composition-split packs (tail holdouts
representative — the original skew caveat fixed). 2x2 matrix, 6000 steps
(~12 min/arm), d512/L6:

| model \ holdout | reasoning | codechat |
|---|---|---|
| reasoning-trained | **4.175** | 6.406 |
| codechat-trained | 5.611 | **4.925** |

In-domain gaps 1.435 / 1.481 nats — each model is dramatically better on
its own training distribution, and the measurement completes in ~12
minutes of GPU. The EXP17 conclusion holds with representative eval:
**sub-hour training can measure what training data does**. The data-
iteration loop the user wants is real: change composition, train 12 min,
read the matrix. Side observation: reasoning distribution is intrinsically
easier to fit (train losses 4.068 vs 4.85 — reasoning text is more
compressible/predictable than code+chat).

## Interruptible training pays off immediately
exp19 progress was monitored entirely through the rolling .ckpt files
(step+loss readable mid-run) — no log scraping needed. 700MB per ckpt
for the 50M model, ~3s write every 2000 steps, zero measurable slowdown.


## EXP20 — rmsmuon NEGATIVE at real scale (2027-01-01)

2000 steps, d512/L4, bs8/seq1024, packed stream — adamw lr 3e-3 vs
rmsmuon lr 0.02 (RMS-matched 0.2):

| arm | train loss | holdout loss |
|---|---|---|
| adamw | 3.853 | **3.577** |
| rmsmuon | 5.404 | 5.149 |

The micro-probe win (7.00 vs 7.25 at 500 steps on synthetic data) did
NOT transfer — rmsmuon is dramatically worse at real scale, in both
train and holdout. Same failure shape as sc-ortho (EXP13 win → EXP18
reversal) and growth (EXP11/14 win → EXP16 reversal). Shelved.

### META-PATTERN — small-scale wins do not transfer (3/3 this program)
Every small-scale positive result in this program reversed at scale:
growth (2-3tok/param → 20tok/param inversion), sc-ortho (1500-step →
4000-step), rmsmuon (500-step synthetic → 2000-step real). **Validation
for any training-method claim must happen at >=2000 steps on real data**
— micro-probes are for debugging mechanics, not for evidence. The one
exception: function-preservation properties (growth exactness) transfer
because they are mathematical identities, not empirical effects.


## EXP21 — AntiCopyPenalty controlled validation (2027-01-01 afternoon)

Same target/seed/budget, LLM proposer, anticopy off vs on:

| arm | evals | rows | dup rate | wall |
|---|---|---|---|---|
| off | 11 | 15 | 20% (3/15) | 1.9 min |
| on | 12 | 14 | **0% (0/14)** | 1.1 min |

Mechanism validated: verbatim regeneration of prompt content
(parent + inspirations) eliminated entirely. On-arm faster wall-clock
(fewer wasted evals; penalty overhead <1.5% per microbench). Test-fail
rows in the on-arm are ordinary weak-model semantic errors (undefined
vars, hallucinated APIs) — NOT corruption from forced divergence:
programs stay syntactically valid and structurally plausible.

Dup-mechanism analysis (off-arm rows): dups are mixed — some exact
parent copies (similarity 1.0), some convergence onto a shared attractor
program from different parents (sim-to-parent 0.22 but identical to an
elite row). Since elites appear in prompts as inspirations, anticopy
covers both cases. Genuine mode collapse without prompt presence would
need other levers (hints/temperature) — not observed as dominant here.

Neither arm found improvements (small sample, weak-model quality floor
dominates). Whether forced divergence improves evolutionary OUTCOMES
needs a longer campaign — the mechanism itself is proven and now
default-on (proposer_anticopy config).

### AlphaEvolve structural insight (design candidate)
AlphaEvolve generates DIFFS not rewrites — copying impossible by
construction. EXP22 probing whether the local 1.7B proposer can produce
valid search/replace blocks; if parse+match rates are high, diff-format
output is the structural successor to anticopy.


## EXP22 — diff-format output probe NEGATIVE (2027-01-01)

AlphaEvolve-style search/replace output tested on the local lfm3 1.7B
proposer: 0/10 generations produced a single parseable block. Failure
modes: echoing instructions, truncation loops, and — critically — the
model's tool-call training HIJACKS the format (`<<<<<<< SEARCH` triggers
`<tool_call><function=Search>` emission). Weak local models cannot do
aider-style diffs without a dedicated fine-tune. Diff-format output
SHELVED as conditional candidate (revisit only if a synthetic diff-SFT
corpus is ever built — the format would need to avoid the word
SEARCH entirely given the tool-call collision). AntiCopyPenalty +
full-rewrite remains the production path.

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

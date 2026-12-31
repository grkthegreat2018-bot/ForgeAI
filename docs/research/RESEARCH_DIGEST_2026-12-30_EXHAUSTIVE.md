# RESEARCH DIGEST — Exhaustive Sweep #2 (2026-12-30)

**Window:** arXiv submissions 2026-12-08 → 2026-12-29 (announcements through ~Dec-30),
plus ecosystem releases/news through Dec-30. Follows `RESEARCH_DIGEST_2026-12-30.md`
(targeted sweep) — this pass is the *exhaustive* one: full-corpus screen, not keyword sampling.

**Method:** pulled 9,539 unique records from the arXiv API across 10 categories
(cs.CL, cs.LG, cs.AI, cs.DC, cs.PF, cs.CR, cs.IR, cs.SE, cs.NE, stat.ML) for the window;
deduped against `covered_ids.txt` (IDs already in project digests); strict-title screen →
1,537 candidates → 3 parallel full-read screens → ~330 selected → curated to ~75 detailed
entries below + appendix catalog of every remaining selected candidate.
Raw data: `.devin/arxiv_window.jsonl` (gitignored). Boundary note: papers submitted
Dec-7 or earlier that announce in-window (e.g. MEMENTO 2612.10360) are included when
material; everything else predates the cutoff.

---

## A. Executive summary — what actually changed since the Dec-8/9 docs

1. **KV cache is now *the* research surface.** ~60 in-window papers touch KV
   compression/eviction/offload/reuse. Wave-3 techniques landed: query-agnostic
   "reread" eviction (MEMENTO), learned keep/merge for streaming, predictive
   prefetch of next-layer keys from host RAM (PSA), byte-exact prompt-cache
   diagnostics (KVBytePack), oracle-level management (Atrium), 2-bit codebook-free
   KV (KV-Kashin), Hadamard Lloyd-Max (PinForge). ForgeAI's `kv_backend` registry
   (20+ strategies, mostly bookkeeping-only) is behind the literature by ~2 waves.
2. **Looped / recurrent-depth transformers exploded (~25 papers).** Parameter-reuse
   alone is dead (confirmed again), but the *serving* literature caught up:
   loop-step-granular batching (LoopServe), mixed-depth per-request scheduling
   (MixLoop), self-drafting across loops (LoopFlash), KV reuse across loop copies
   (SinkLoop), predict-and-skip iterations (LeapStep), fast long-context decode for
   looped LMs (Read Once, Loop Many). SGLang shipped `--training-free-loop`
   (middle-layer re-execution, no retrain, +7.6 AIME on gpt-oss-20b). This is now
   a real deployable axis, not a curiosity.
3. **RSI/self-improvement became a full subfield (~35 papers).** Benchmarks
   (RSI-Exam, RSI-Index, RSI-Compass), meta-analyses, failure-mode taxonomies
   (Winner's Curse selection bias, Recursive Self-Deterioration, Skill Lock-In,
   verifier-spec-violation rewards), and — most relevant — *engine-level* RSI:
   FleetRSI/RedRSI-Serve/EvoServe/FastRSI all optimize the serving stack itself.
   ForgeAI's engine-R&D loop is exactly the object these papers study.
4. **Verifier quality is the new bottleneck.** The Goodhart mirage (2612.39507,
   29,877 rollouts, 20 benchmarks): official SWE-bench Pro grader erased 37/43
   significant pairwise model differences; DeepSWE precision 53.5%. Senior
   SWE-bench: +24.6pt pass rate from hints but quality doesn't reliably improve.
   Multiple RSI papers show verifiers reward spec violations. Direct input to
   ForgeAI's eval_pool / promotion gates.
5. **Hybrid linear+softmax is the settled open-model recipe.** New production
   hybrids (Qwen4-35B-A3B with offloadable n-gram table, Nemotron Cascade-3,
   YuLan-Hybrid, MiniCPM-o 5.5) all use GDN/KDA/sparse-attention mixes; kernels
   matured (Flash-GDN2 on Blackwell, SGLang KDA ReplaySSM verify, TRT-LLM
   Modeling V2 for SM120). Native Sparse DeltaNet adds *paged sparse recurrent
   state* — the SSM-state analogue of paged KV.
6. **Consumer-GPU serving got real.** SGLang runs DeepSeek-V4-Flash on ONE 16GB
   GPU + 62GB RAM via Paged Experts; `nvfp4_online` quantizes dense BF16/FP8
   checkpoints at serve time (Qwen3.6-27B: 1.8× decode, 19GB vs 51GB); llama.cpp
   generalized `--kv-offload-dir` to sparse-attention models; unified KV/state
   memory pool for hybrids. The 12GB+32GB constraint class is now a first-class
   serving target in the literature.
7. **Quantization × reasoning-length interaction is newly documented.**
   Quantized reasoners "think too long" (eroding speedups); ConciseQuant fixes
   PTQ-induced overthinking; FisherQuant protects weights that redirect long
   reasoning chains; Compression Tax shows PTQ redistributes safety/fairness
   failures. Relevant to ForgeAI's quantize-then-reason pipeline.

---

## B. Ecosystem releases & news (non-arXiv, Dec 9–30)

### Inference engines

| Project | Version/date | What matters for ForgeAI |
|---|---|---|
| **vLLM** | v0.36.0 (Dec-25) | FP8-KV attention on Hopper via FA4; **NVFP4 KV cache for full-attn layers + FP8 for sliding-window layers** (hybrid per-layer KV dtype — same idea as ForgeAI's mixed KV); `--attention-backend CAKE`; XPU ATTN + Extensible KV Cache; ZAYA self-speculative; Cohere DSpark standalone drafts; hierarchical LM heads for drafters; Nemotron-3.5 ReplaySSM; KV sizing warmup. Earlier v0.34 (Nov-16): extensible KV cache default, `gpu_memory_utilization=1.0`. |
| **SGLang** | v1.0.0 (Dec-4) + **v1.0.1 (Dec-22)** | Rust sgl-router 0.1.0; +59% throughput/GPU DeepSeek-V4.1-Flash PD on GB300; extension points for out-of-tree kernels/attention/linear-attn backends/MoE executors/KV dtypes/HiCache; **DeepSeek-V4-Flash on one 16GB consumer GPU via Paged Experts**; v1.0.1: **`--training-free-loop`** (re-run middle layers, no retrain; gpt-oss-20b +7.6 AIME@low-effort, +40% reasoning tokens); **`--enable-unified-memory`** experimental — one buffer for KV+state pools on hybrid Mamba/GDN+SWA; **`--enable-gdn-replayssm-spec`** — ring spec-verify, spec scratch 11.5→1.8GB/GPU (6.4×) on Qwen3.5-35B-A3B; KDA SM107/SM100 tcgen05 ReplaySSM kernels; bit-exact tuple replay for linear-chain spec verify; **`--quantization nvfp4_online`** for dense models (no pre-conversion; Qwen3.6-27B 1.8× decode on B300, 19GB vs 51GB); NVFP4 MoE CUDA graphs in prefill; Muse Spark Open 1.8–2.2× multi-turn agent throughput; DS-V4.1-Flash prefill 2× on MI355X @128K. |
| **llama.cpp** | v1.2.0 (Dec-16); b13576 (Dec-21); b13841 (Dec-30) | v1.2.0: Kolibri→**Bienenelfe** rename; MoE cache in-graph expert lookup, pipelined direct I/O, pinned host experts (`-lm auto`), draft/target shared compute buffers, DSpark Markov drafts, Qwen3 DFlash/DSpark fused QK-norm/RoPE/KV writes, Gemma-4 `-sm tensor` shared target KV, Wuffs image decode, Llama Chat MCP built-in. **b13576: `--kv-offload-dir` generalized to sparse attention** via `kv_rows` — file-backed host KV for deepseek32/glm-dsa/mistral-large4/hy-v4/qwen4exp; CPU gathers only listed top-k rows. **b13841: native DFly2 drafting for HY4/HY4.1 Flash** — target's normalized state + sparse MLA rows draft 5 tokens/block; DFly2.1 corrects logits not hidden state. |
| **TensorRT-LLM** | v1.4.0rc7 (Dec-15) | Qwen4-35B-A3B RTX PRO 6000 (SM120) recipes + reasoning controls; **Nemotron shortcut on Modeling V2 with NVSA sparse attention + GDP recurrent layers + shortcut MoE**; DeepSeek-V4.1-Flash Modeling V2 target for 4× SM120; KV cache manager V2; HALO-R. Known issues list is a good caution catalog (KV V2 crash on oversized request w/ chunked prefill; Kimi K3 accuracy loss w/ suffix-automaton spec decode; GLM-5.2 NCCL failure on second instance). |
| **FlashInfer / ROCm** | FlashInfer on ROCm 10.1 (Dec-1); AMD LLM Ext 26.11 | cascade attention, MLA, standalone RoPE, FP8 prefill, POD-Attention, fused MoE, AITER decode under graph capture, `backend="auto"` AITER-vs-HIP routing; verl 0.9.1, Triton IS 26.10, Ray 2.59 on ROCm 10.2. |

### Model releases (weights actually downloadable)

| Model | Date | Specs | Notes for ForgeAI |
|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | Dec-14 (GGUF Dec-30) | 552B MoE, 8B/16B active prefill/decode, 1M ctx, MIT | Parallel tool calls; better GPU-kernel writing + training-infra self-optimization ("RSI moment"); GGUF build runs llama.cpp/vLLM/LM Studio. Too big for 12GB but the *recipe* (asymmetric active params, tool-call parallelism) is the trend. |
| **Qwen4-35B-A3B** | Dec-4 | multimodal MoE, 1M ctx, Apache-2.0 | **Per-layer n-gram embedding table, offloadable from GPU** — memory-tiered lookup table is a new arch ingredient; deployment analysis paper 2612.17856 in corpus. GGUF/Ollama/llama.cpp by Dec-30. |
| **MiniCPM-o 5.5** | Dec-28/29 | 35B-A3B full-duplex omni MoE, Apache-2.0 | API Dec-23, weights Dec-29; 71.9GB BF16 + GPTQ/AWQ; vLLM/SGLang-Omni/llama.cpp-omni paths. |
| **Ling-3.3-flash** | Dec-24/28 | 564B, MIT (Ant Group) | Too large; watch recipe. |
| **Hy4.1 flash** | Dec-22/26 | 220B, custom license (Tencent) | llama.cpp DFly2 draft support landed same week (b13841). |
| **Kimi K3.2 Flash** | Dec-25/28 | API only, weights planned; 1M ctx, image+video | $0.30/$1.20 per Mtok. |
| **GLM-5.4** | Dec-2/23 | open weights, custom commercial terms (Z.ai) | Plus GLM-4.5/4.5V/5-Turbo Dec-19. |
| **Claude Opus 5.6** | Dec-21 | proprietary | Same price as 5.5 ($4/$20); Terminal-Bench 4.1 #2 at 67.17%. |
| **NemoChonk-Nano-95B-A7B / Flash-422B-A24B** | Dec-16 | Mistral previews | MoE previews; llama.cpp already added `--kv-offload-dir` support for nemochonk. |
| **mobius-1-flash** | Dec-28 | 7.9B zero-shot classification (vllm-sr) | Classification head model from the vLLM ecosystem. |
| **Sci-LLM-jp-4 8B Thinking** | Dec-28 | Japanese reasoning | Niche. |
| **Sprout 1.1** | Dec-29 | 4 interpretability checkpoints 265M–903M (stdlogits) | MIT; TGA/bTGA/bGDN micro/nano/pico — delta-rule variants for interp research. |

### Benchmarks & eval news

- **Terminal-Bench 4.1** (Dec-22, vals.ai): 66 maintainer-reviewed community tasks;
  GPT-6.3 Astra (Mini-SWE-agent) 71.72% top; Claude Opus 5.6 67.17%.
- **SWE-Bench Pro V2**: saturated — top-5 all >97%, Claude Opus 5 99.4%.
  Metarix (Dec-24): "says little about which is better."
- **The Goodhart mirage** (arXiv:2612.39507, ~50k rollouts, 20 benchmarks):
  official verifiers mis-rank frontier agents; audited Oracle re-splits SWE-bench
  Pro into 3 tiers spanning 21.5pts; LiveCodeBench verifier tau = −0.03.
  → §C.9.
- **Senior SWE-bench** (arXiv:2612.35119, Snorkel/Princeton): hints +24.6pt
  functional pass but quality metrics don't reliably improve.
- **CommunityKV** (Amazon Science blog Dec-18; paper arXiv:2610.00418, NeurIPS'26,
  code: github.com/amazon-science/community-kv): Leiden community detection on
  the prefill QKᵀ token graph; constant-time community assignment during decode;
  Qwen3-8B LongBench-v2 31.1 vs 31.4 full-attn (Quest 24.7, GraphKV 3.4);
  1.55–1.71× faster generating 32K from 131K ctx; 64→34ms/token.
- **PSA — Predictive Sparse Attention** (arXiv:2612.40067): predict next-layer
  top-keys *before* the query exists → prefetch from host RAM during previous
  layer; small predictors trained @16K generalize to 128K; Gemma-4-31B @32K on
  one H100: 1.6× dense-GPU-cache throughput with host KV; RULER/HELMET within
  1.2pts. Directly extends ForgeAI's copy-pointer-prefetch line.
- **SGF — Semantic Gravity Fields** (arXiv:2612.17084): training-free fixed-size
  KV replacement + disk "orbital" detail memory; ~19MB resident at ANY length
  4K→4M on Gemma-4-E2B; RULER 87.1 vs 72.5 @128K; 86.3@1M / 80.7@2M / 82.4@4M —
  only training-free method with a full 4M RULER result; 2M-token 4-year
  conversation, 424 factual questions, 71% correct (thinking on).

---

## C. Detailed findings by theme

### C.1 KV cache — compression, eviction, offload, reuse (the dominant surface)

Wave-3 KV research. ForgeAI's `kv_backend` registry is bookkeeping-heavy; these
are the methods that now define the state of the art.

**Predictive / lookahead selection (extends copy-pointer-prefetch line):**

- **PSA — Keys Before Queries** (2612.40067, Dec-23, CMU): predict next-layer
  top-keys *before* the query exists from previous layer's pre-softmax scores;
  GPU prefetches selected keys from host RAM while prior layer executes.
  Predictors trained @16K generalize to 128K, zero weight changes. Gemma-4-31B
  @32K on one H100: **1.6× dense-attention-with-GPU-cache throughput using
  host-memory KV**, RULER/HELMET within 1.2pts. *Direct successor to ForgeAI's
  lookahead/prefetch experiments — the "predict keys before queries" framing
  is the missing piece.*
- **StrideKV** (2612.35527, Dec-21): query-aware retrieval dominates batched
  decode critical path (77.1% @60K ctx). Per-request adaptive correction
  collapses at batch>1 (13.98%→83.50% correction rate B=1→32); adjacent queries
  overlap ~99.4% on top-1 → **retrieve once every s steps, batch-shared
  schedule**. CPU-resident KV + small GPU working set — matches ForgeAI's
  offload model exactly.
- **Sluice** (2612.36934, Dec-22): host-memory KV reload is 64–95% of TTFT on
  PCIe GPUs (compute grew 18×/4 gens, link 4×). Bottleneck is the *socket's
  DRAM*, not the interconnect: split pinned KV pool across sockets, route each
  part over local links, prioritize reloads over offloads → **428 GB/s (97% of
  8-link capacity)** vs 245 plateau. Scheduling insight portable to any
  CPU-KV-offload design incl. ForgeAI's `cpu_kv_offload`/`DiskTokenCache`.
- **EmbedKV** (2612.30841, Dec-18): embedded transform codec — Karhunen-Loeve
  decorrelation + dead-zone bit-plane entropy coding on GPU; ONE stream serves
  any rate (JPEG-2000-style embedded). 0.5bpe ≈ BF16 (32×); 0.13–0.24bpe keeps
  95% (67–123×); 31.5K ctx → first token 0.09s @10Gbit/s vs 0.96s recompute.
  Rate-scalable KV for variable-bandwidth links — the right codec shape for
  disk/USB-tier KV.
- **HiDraft** (2612.14420, Dec-9): sliding-window drafters lose up to 43%
  acceptance @256K. Training-free: target attention selects distant-context
  pages; hierarchical drafter KV keeps unselected pages in host DRAM, fetches
  during verification. Up to **2.6× over SWA drafter; DFlash2 mean speedup
  2.82→4.04×; DSpark +45% @256K**; 2.2× more concurrent requests. Code:
  github.com/sharar-project/HiDraft. *Fixes the exact long-context spec-decode
  cliff ForgeAI's spec_adapt will hit.*

**Eviction / compression quality:**

- **MEMENTO** (2612.10360, submitted Dec-7 — boundary include): query-agnostic
  KV eviction for multi-turn agentic inference. Key claim: retain tokens future
  *queries* will attend to, measured by letting the model *reread* its memory —
  batched into the decode forward at 1+ε passes. Geometric argument: retained
  set accessible to more future queries → lower expected attention-output error
  at same budget. BrowseComp-Plus/τ²-bench/SWE-bench-Verified, two 30B reasoners;
  Muse-Glimmer-30B nearly matches full-cache at **12% of full-attention KV**.
- **Keep What Will Be Read, Merge What Does Not Conflict** (2612.33628, Dec-20):
  learned query-agnostic keep/merge/weight for streaming KV. One scorer predicts
  future read strength → exact-keep top tokens, conflict-group merge the rest.
  @8× compression KL to full cache **51–78% lower** than learned-cut/fixed-run/
  learned-eviction baselines; @16× recalls more facts than baselines @8×; holds
  to 128K. Frozen Qwen3-8B/Llama-3.1-8B, training-free scorer.
- **ATRIUM** (2612.38356, Dec-23): agentic sessions resend full history each
  turn → prefill recomputes everything not cached. Makes decode's received KV
  copy *the* canonical copy (zero-copy store), one directory manages HBM+host
  placement/demotion/eviction across prefill+decode, one-sided RDMA reads.
  Targets the **oracle bound**: hit rate of one system-sized cache at zero
  overhead. Directly relevant to ForgeAI's agent loops + radix/prefix cache.
- **AuthorityKV** (2612.14376, Dec-9): compression silently breaks instruction
  hierarchy — 2,055/7,200 correct decisions reversed across 3 models × 3
  compressors. Training-free fix: protect system/developer spans, evict
  demoted first, scorer ranks middle → removes 91% reversals (97% w/ injection
  detector, 100% annotated). *Any ForgeAI KV eviction on agent prompts needs
  this guard.*
- **PRO-KV** (2612.19709, Dec-12): **correctness bug class** — vLLM TurboQuant
  (k3v4), int4, llama.cpp q4_0 KV all collapse Qwen2.5-7B 80%→0% GSM8K because
  keys carry a large shared offset that eats quantizer range. Fix: estimate
  per-request mean, subtract *before* RoPE, add back exactly — no training/
  calibration/format change. Restores TurboQuant 1→38/60 AIME on Qwen3-4B;
  matches vLLM's keep-4-layers-in-16-bit workaround on multi-key retrieval.
  *Audit ForgeAI's int4/NVFP4 KV paths for the same mean-offset bug.*
- **Locating the Errors That Matter** (2612.38796, Dec-23): two corrections
  with equal error norm → 89% vs 5.3% accuracy. FP8 rounding interacts with a
  shared key offset that cancels in exact attention. KeepL0 (protect first-layer
  keys only) retains 98.25% FP8 capacity, throughput within 1%. Cheap targeted
  repair for quantized KV.
- **HAPC** (2612.42997, Dec-26): query-agnostic compression miscalibrates —
  KVzip concentrates memory on copy-heads, starves answer heads. Fix: before
  compressing, run 5 generic probe questions, use their attention to correct
  the compressor at identical memory → raises KVzip avg accuracy at 20% memory
  across 5 models (3–12B) × 4 benchmarks. Matches ForgeAI's doc-QA/RAG reuse.
- **KV-Kashin** (2612.44913, Dec-28): codebook-free 2-bit KV keys — two sign
  vectors + packed scalar gains in fixed randomized-DCT bases (2.125 bits/elem
  @d=128); query-weighted sign refinement + closed-form per-head transform.
  Packed SGLang on H200: **6.9× KV capacity vs BF16, up to 2.26× decode**;
  lowest 32K WikiText-2 PPL among 2-bit methods; +7pts over transform
  baselines on RULER-13; matches codebook NOVA-KV (90.8 vs 90.1).
- **PinForge-QuasiQuant** (2612.42842, Dec-26): extreme static channel bias in
  Layer-0 keys (99.95% DC energy on Qwen2.5-1.5B/7B) — subtract per-channel
  mean μK before rotation → 450–2000× lower rotated-key MSE at L0. Byte-packed
  codec: FP16 μK + two-round staggered FWHT + Panter-Dite Lloyd-Max + per-token
  FP16 MMSE scale; Triton CUDA 4.48× vs PyTorch @16K tok×28 layers.
  *Same mean-subtraction insight as PRO-KV, at codec level — convergent
  evidence this is a real bug class.*
- **Append-Observational Distortion** (2612.27765, Dec-17): preserving current
  attention outputs ≠ preserving future behavior; softmax partition-mass drift
  becomes visible only on append. Mixed-precision allocation by *future*
  observable distortion cuts held-out next-token KL **10–12%** vs current-error
  allocation; 4× pre-decode KV storage reduction.
- **Loose Bounds / KeyWi** (2612.31856, Dec-19): runtime certificates certify
  which quantized-KV reads can skip fetching full-precision keys — signed
  coefficients along prefill-chosen directions, logit-error intervals valid for
  any query. Certifies more reads than band-norm witness; restores less data,
  finishes sooner; common-word extraction still degrades at longest RULER.
- **BridgeChain** (2612.36074, Dec-22): online bridge-evidence recovery for
  constant-budget KV — fixes query-aware eviction dropping "bridge" tokens
  that connect evidence chains.
- **ATRIUM-adjacent / multi-agent KV**: BRACE (2612.17590, distortion-budgeted
  KV communication+repair), CoKV (2612.23532, KV page ownership for coding
  agents), BraidKV (2612.16196, HBM/DRAM/SSD tiering for agent contexts),
  Interlace (2612.20381, host KV across tool waits), Coordinated residency +
  adaptive prefix eviction (2612.16206), KVBytePack (2612.14019 — byte-level
  prompt-cache breaks: jsonb reorder/timestamps silently kill prefix hits —
  *audit ForgeAI session serialization for the same*), Downshift
  (2612.18060 — runtime KV bit-width downshift as third option vs evict/
  preempt), WicketKV (2612.39579 — recompute-vs-fetch for tiered KV), Rivus
  (2612.40458 — remote CPU KV at local-GPU speed via RDMA tricks), KVSteer
  (2612.40477 — config-aware mixed-precision KV for sparse MoE), DualGate
  (2612.41054 — probe KV state for early-exit on overlong reasoning),
  BRACE-KV (2612.45573 — risk-controlled per-request budget),
  Model-specific K/V codebooks (2612.45999), learned KV-merge correction
  (2612.43487), same-text-different-cache agent study (2612.44916).

**Cross-layer / structured:**

- **Healing cross-layer compression** (2612.15818, Dec-9): one compact latent
  per token per 16-layer block; linear encoders/decoders trained once per
  model by logit+hidden-state distillation (weights frozen). **97.7% @27×,
  96.9% @47×** on LongBench (prior cross-layer sharing capped ~20×); cheap
  per-context correction extends it. *The deepest training-free-ish KV
  compression number in the window — candidate for the KV bake-off.*
- **SGF — Semantic Gravity Fields** (2612.17084, Dec-10): see §B. Fixed ~19MB
  resident state to 4M tokens + orbital disk recall. *The FluxLM memory-line
  answer from outside: fixed field + disk detail store + recall-on-need.*
- **MonoKV** (2612.31925): SuperPOD-native unified KV pool (scale aspirational,
  pooling pattern transferable). **FolioKV** (2612.34721): state-complete
  prefix reuse for disaggregated sparse-attention serving — sparse-attention
  index eviction breaks prefix reuse; fix preserves it.
- **Surrogate contexts** (2612.32638): non-prefix KV reuse via surrogate
  context construction — RAG/agent chunk reuse without prefix match.
- **Reducing KV restoration stalls** (2612.29939): overlap CPU→GPU restore
  stalls — direct `cpu_kv_offload` improvement. **Portix** (2612.31839):
  progressive KV migration for load balance/fragmentation.
- **Contention-aware on-device** (2612.27983): quality-predicted KV
  compression under resource contention — 12GB-budget relevant.
- **Attaching KV pool to scale-up fabric** (2612.41702): CXL/fabric KV pooling —
  forward-looking. **Who Moved My Decode Memory** (2612.41918): PD-disagg KV
  handoff capacity waste. **Prefill routing externality** (2612.41966).

### C.2 Speculative decoding

- **Just-in-Time Speculative Decoding** (2612.35758, Dec-21): draft model
  learned *online during generation* — kernel regression on target hidden
  states, closed-form update after each verification. No offline training, any
  target off-the-shelf: **2.0–2.7× on 0.6B–70B**, competitive with trained
  drafters, beats other training-free methods. *Removes the per-target drafter
  training tax entirely — top pick for ForgeAI's spec_adapt evolution.*
- **FuseSpec** (2612.37709, Dec-22): target model verifies current proposal
  AND drafts next-round proposals in ONE forward pass (LoRA adapter on frozen
  target; draft-confidence features predict acceptance length → provisional
  next-round drafting in parallel with exact verification; micro-verifier picks
  prefix). 30–51% faster than DSpark avg on 8–27B; 46–79% faster @16K; 34–64%
  fewer extra params. Self-speculation without auxiliary drafter.
- **DraftPort / parallel-drafter reuse** (2612.39087, Dec-23): reuse trained
  DFlash drafters across models+tokenizers — small calibration set learns
  affine map new-target-hidden → drafter-hidden; tokenizer pairing by
  character-ending tokens. Qwen3-4B drafter → Ministral-3-14B **2.3–2.6×**;
  scratch training = 87× the adaptation compute. *Kills the drafter-per-model
  cost — ForgeAI's multi-model fleet (lfm3/spark/granite) benefits directly.*
- **TurboDecode** (2612.43779, Dec-23→24): ultra-wide verification (K≤1,664)
  on hybrid matrix-state decoders. CompactGDN rollback principle: cache O(rd)
  post-projection update factors → commit with zero cross-element reductions
  (**5.75× faster commit than SGLang ReplaySSM**); TC-GDN chunkwise
  Tensor-Core WY verification + chunk-end checkpoints → K>1,000 feasible on
  GDN for the first time. B200 high-reuse coding: **10,323 tok/s mean**.
  *Built for exactly ForgeAI's GDN/hybrid stack.*
- **Quantization-gap closure for MoE self-spec** (2612.40254, Dec-24): on
  Granite-3.1-3B-A800M, ~90% of acceptance gap is numerical expert-output
  error not routing mismatch (Top-12 Jaccard 0.46 limits static mixed-precision).
  Two calibration-free runtime fixes: VECD-MoE ephemeral dual-linear low-rank
  compensator over SwiGLU projections (zero permanent bits) + Dynamic Tiered
  Precision reallocating equal 4-bit budget. *Diagnostic + fix for
  quantized-draft/FP-verify — ForgeAI runs exactly this combo.*
- **LEAP** (2612.28261, Dec-17): MCTS over layer-subset self-draft
  construction; zone-partition + layer-grouping inductive bias from
  prefill-derived redundancy (stable across inputs). 1.7–2.0× speedup,
  plug-and-play.
- **Spec-MK** (2612.30452, Dec-18): persistent MegaKernel fusing verify +
  acceptance + KV correction + drafting on one GPU; skippable fallback chain
  pre-arranged per stop position; draft operators sliced into SM windows
  freed by narrowing target allocation. B200 BS=1: **1.24–1.33× vs SGLang,
  1.32–1.55× vs vLLM** on Qwen3-1.7B (original + business-FT). Serial-Megakernel
  baseline ≈ SGLang → fusion itself is the win.
- **SpeCo** (2612.23918, Dec-15): unified drafter training — standalone
  pre-training AND online co-training during RL (reuses rollout responses +
  target features from old-policy compute; acceptance-guided control; Bubble
  Time overlaps updates with rollout idle). Qwen3-8B: 2.80× rollout + e2e
  training-step speedup. *For ForgeAI's RLVR rollouts — drafter stays fresh
  while policy updates.*
- **DraftBridge** (2612.23924, Dec-15): drafter-agnostic retrieval extension —
  neural draft prefixes as exact-match queries into prompt+committed output;
  merged into shared-prefix tree under common verify budget; skips host draft
  when retrieval suffices. All 20 host×dataset settings faster (1.05–3.83×
  over host; up to 8.73× AR) on code-edit/repair/multi-turn — *the workloads
  ForgeAI's agents actually run.*
- **M-agent/edge spec control**: SpecSched (2612.19820 — idle GPU between
  sequential agent calls becomes spec-decode compute), ORAS-adjacent,
  Concurrent Verification (2612.46503 — verify past first mismatch, recover
  discarded drafts), DStream (2612.46599 — streaming target features fix
  late-position draft decay), Draft Sparse Attention (2612.46644 — draft
  latency vs context), CASS (2612.46493 — critical-path self-spec in looped
  LMs), Generalist Edge looped-LM spec (2612.41996), Pipelining the Loop
  Lattice (2612.33353), LoopFlash self-drafting across loops (2612.26350),
  LEND one-reader ultra-long spec (2612.45079), FLASHLight low-bit spec prefix
  preservation (2612.46042), Gumbo Gumbel high-temp sampling (2612.44440),
  RelaySpec frozen-drafter linear-map adaptation (2612.46444), PASTree tree
  spec for block-parallel diffusion drafters (2612.38485), TorchSpec
  disaggregated spec-training pipeline (2612.40677), zero-entropy spec
  (2612.25280), DSpruce serial-correction for parallel block drafters
  (2612.25909), ReTree target-scored branch reuse (2612.26034), Ocyroe
  learned draft trees long-horizon (2612.26162), padding-aware adaptive spec
  (2612.31105), calibrated drafter-free trees (2612.31111), MoE expert-
  footprint verification cost (2612.32635), staged-parallel RAG speculation
  (2612.30830), self-spec prefill SSP (2612.33266), frequency-calibrated
  draft trees (2612.31111 dup).
- **Cautionary:** self-spec gains may not transfer to free-running trajectories
  (2612.19754 — step-level gains vanish in hybrid block-diffusion MoE serving);
  MTP acceptance curves measured on code don't predict chat (2612.18125).
  *Measure spec-decode wins on real agent trajectories, not microbench.*
- **Uncertainty for free**: "Speculative Decoding Already Knows Where Your
  Model Is Unsure" (2612.35041) — draft/target disagreement = usable
  uncertainty signal for guardrails/routing.

### C.3 Quantization, precision & compression

- **TensorBridge** (2612.39491, Dec-23): NVFP4→FP8-Tensor-Core path for
  checkpoints on GPUs *without* native NVFP4 (Hopper). Treats NVFP4→FP8 as
  register-level WGMMA operand construction; exploits FPMA to turn
  E2M1×E4M3 scaling into CUDA-core shift-add. No checkpoint conversion, no
  expanded weights, keeps NVFP4 accuracy at FP8 throughput. *RTX 5070 is SM120
  — check whether it has native NVFP4; if not, this is the path.*
- **MacroFit** (2612.40738, Dec-24): MXFP4's E8M0 power-of-two scales limit
  resolution. Per-row scaling + macro factor optimized against dense empirical
  Hessian of quantized calibration activations (captures cross-group error
  interactions). Lower PPL + higher accuracy than per-row MBS on Qwen3-8B/
  Gemma-4-12B/Qwen3.5-35B-A3B; throughput within 0.44% of MXFP4-RN on MI355X.
- **FALQON-AMP** (2612.30441, Dec-18): automatic per-layer MXFP8/NVFP4
  mixed-precision in fused LoRA — noise injection as proxy for format search;
  one extra FT run (1.16–1.19×) pays once per (model,dataset); up to 2.06×
  vs QLoRA, −25% memory vs strong baseline, accuracy within variance.
- **Quantization Scientist / QScientist** (2612.12957, Dec-8): agentic
  framework that *discovers deployment-specific quant recipes* + co-designs
  kernels. 4h exploration beats Pareto frontier of SoTA: 1.26× MACaQ on RTX
  PRO 6000, 1.23× NVFP4 on H200/vLLM. *A ready-made RSI-round template for
  ForgeAI's quant stack — literally agent-driven quant discovery.*
- **ConciseQuant** (2612.24291, Dec-15): PTQ makes reasoners overthink —
  computes right answer, exhausts budget before delimiter. Offline fix:
  penalize only *excess* positive shift along reflection direction (full-prec
  model at matched prefixes as reference); one-sided signal into rotation
  learning + rank-one GPTQ target correction. Qwen3.5-9B W4A4 MATH-500:
  strict acc 48.2→56.4%, −407 output tokens. *Quant-then-reason interaction —
  audit ForgeAI quantized checkpoints for think-length inflation.*
- **Compression Tax** (2612.24159): PTQ redistributes safety/fairness failures
  — quantization isn't neutral on alignment. **Calibration nondeterminism**
  (2612.26652): weight-only PTQ artifacts depend on execution
  nondeterminism — reproducibility warning for ForgeAI quant pipelines.
- **RoPE-KV quant harmonics** (2612.27635): predictable output harmonics when
  key quantization breaks RoPE shift-invariance — usable diagnostic probe.
- **MoE quant calibration** (2612.29854): calibrate from the router itself.
  **What to measure for MoE precision allocation** (2612.20436): per-module
  distortion sums mispredict end quality — improves ForgeAI's mixed-precision
  allocator metric. **DartMoQP** (2612.18252): joint quant+prune MoE.
  **NVFP4 expert-scale compression** (2612.19178): lossless compression of
  FP8 scale metadata reclaims GBs on long-context MoE.
- **LoopBit** (2612.15928): ternary looped LLMs — loops recover reasoning
  lost to 1.58-bit (AIME at 1.3GB). Quant×recursion synergy.
- **Negative result**: Rescaling removes most rounded-loss advantage of
  training-under-NVFP4 (2612.19886) — narrows when QAT-in-NVFP4 helps; saves
  a wasted R&D round. **STE theory**: Threshold Kernels (2612.38260),
  What-Does-STE-Converge-To (2612.41547), layerwise PTQ lower bounds
  (2612.31837 — tells you when to stop tuning calibration).
- **Ternary CPU kernels** (2612.25365): hardware support exploration for
  BitNet-line CPU offload. **ReCast** (2612.19368): cross-block error
  compensation <4bit. **Sink rounding** (2612.21533): keep learned rotations,
  round only the sink — cheaper than full rotation PTQ. **Fisher-Hessian
  mixed-format** (2612.20546), **MirrorQuant** Householder rotations
  (2612.32221), **FisherQuant** trajectory-sensitive for reasoning
  (2612.33476), **DuetQ** joint codebook+assignment (2612.41241),
  **AquaPIC** on-device input-wise compensation (2612.36316), ternary
  hypernetwork thresholds (2612.36638), two-pass trajectory calibration
  (2612.37417), **QUESO** storage-assisted error compensation (2612.44512 —
  fits SMR-disk offload), **SLIM-Q** tied-embedding+asymmetric for edge SLMs
  (2612.46551), **Subspace-compensated LoRA-into-quantized merge**
  (2612.41870 — ForgeAI merges adapters), weight-editor-after-quant audit
  (2612.23086), QuantEL activation-edit for quantized hallucination
  (2612.17917), bit-exact INT8 requant test (2612.26065), MX-format resilience
  eval (2612.32523), embedder/reranker <16-bit study (2612.39298).

### C.4 Hybrid / linear-attention / looped architectures

The open-model recipe converged on GDN/KDA/sparse-attention hybrids; the new
work is about *state management* and *looped compute*.

- **Flash-GDN2** (2612.14177, Dec-9): fast + spectrally-bounded Gated DeltaNet-2
  kernel **on Blackwell** — spectral bound fixes non-normal transient
  amplification. ForgeAI V13 uses GDN-2 side-paths; this hardware is SM120.
  *Top arch pick — check kernel availability/code release.*
- **Native Sparse DeltaNet (NSD)** (2612.30355, Dec-18): purely recurrent
  linear-time arch; recurrent memory organized into **hardware-aligned 4KiB
  matrix pages**; learned within-page update direction shared across selected
  pages; read-only pretrained memory separated from zero-decay copy-on-write
  session memory; exact block-sparse WY training algorithm. Analysis: doubling
  rows OR halving write rate doubles memory horizon. Best mean zero-shot @0.13B/
  0.4B; 1.3B pretrained @4K generalizes to 64K. *Paged sparse recurrent state =
  paged-KV analogue for SSM state — new compression axis for ForgeAI's
  conv/mamba/GDN states.*
- **SERESA** (2612.39043, Dec-23): Mamba-2 SSD = <5% FLOPs but ~20% of prefill
  latency. Effective Recurrence Length (ERL) per head is quasi-static across
  inputs; most heads concentrate at short lags. Training-free selective
  recurrence restriction by ERL ordering.
- **SURCO** (2612.40980, Dec-24): training-free recurrent-state pruning +
  *survivor compensation* — exact additive decomposition of Mamba-3 outputs →
  output-space Gram → closed-form least-squares reweighting of surviving
  readouts; scalar gains folded into readout params, zero decode overhead.
  Shrinks the SSM state itself — orthogonal to all KV work.
- **Selective memory in linear attention** (2612.25687, Dec-16): counter-
  intuitive result — putting the *question first* HURTS recall in RWKV-7/Qwen3.5
  hybrids; LoRA on question-first data reverses it → state writing/erasing/
  decay becomes question-relevance-dependent ("selective memory"), working far
  beyond fine-tune and pretrained context. Reliability-controlled trade-off.
  *Directly relevant to ForgeAI's live-learning/ingestion goals on GDN layers.*
- **Memory-length-aware state pruning** (2612.12939, Dec-8): per-head capacity
  allocation for linear-attention state — reduces recurrent-state memory for
  LFM3/GDN-family models.
- **Mamba forgetfulness profile** (2612.42536): per-concept memory half-lives
  of SSM state — semantic-level forgetfulness map informing hybrid-layer
  design. **ReBound** (2612.41482): readout-aware boundary pruning for Mamba
  prefill. **Diagonal SSM = rational dictionaries** (2612.21828): closed-form
  orthogonalization prevents SSM kernel-bank collapse. **VC-dim bounds for
  DeltaNet** (2612.22274): theory grounding.
- **Qwen4-35B-A3B deployment analysis** (2612.17856, Dec-11): measured profile
  of production GDN+sparse-attn+MoE hybrid — reference architecture numbers.
  **YuLan-Hybrid** (2612.43935): another open hybrid recipe (MoE + linear +
  sparse attention).
- **Gated Delta Hyper-Connections** (2612.29156): delta rule applied to
  hyper-connection residual streams — separates residual mixing from state
  retention; arch ingredient to track. **Multi-Head Signed-Palette Attention**
  (2612.26243): O(T·K) decayed linear mixing beating RoPE+FA on 8× length
  extrapolation — candidate sub-quadratic path. **Looped Delta N-gram**
  (2612.24932): forward-pass-writable n-gram memory, frozen weights —
  test-time-memory research edge.

**Looped / recurrent-depth cluster (~25 papers — the hottest arch topic):**

- **Read Once, Loop Many (ROLM)** (2612.46794, Dec-29): every loop re-reads
  whole KV — 32 loops × 4K ctx = 11GB read/token, 82% of decode step @64 req.
  Naive early-read reuse loses 12/62 RULER points; fix: treat context chunks as
  MoE experts — all experts in 3/32 loops, other loops run router + single
  trusted expert. **No training/calibration; vLLM: attention traffic →15%,
  decode 3.3× on Huginn, 1.7×+ elsewhere.** *Directly attacks ForgeAI's
  looped-model decode cost if looping is adopted.*
- **LoopServe** (2612.20507): loop-step-granular batching for looped LMs —
  new scheduling axis. **MixLoop** (2612.15467): per-request loop-depth
  scheduling. **FastLoop** (2612.43564): faster looped-LM inference.
  **LeapStep** (2612.45988): learn to skip loop iterations (23–83% residual
  variance predicted). **U-Loop** (2612.41726): non-uniform compute across
  loops. **Polyphase** (2612.39608): latent-variable view. **Graph-Looped**
  (2612.23876): data-constrained training stack.
- **LoopFlash** (2612.26350): multi-token self-drafting + history reuse across
  loops. **SinkLoop** (2612.26528): aligned shallow-prefill KV reuse for
  recurrent-depth LMs — halves prefill cost. **LoopDAS** (2612.15005):
  delta-guided activation sparsity skips redundant loop compute.
- **Scaling study** (2612.13385): first controlled scaling study of looped
  LMs. **LoopDistill** (2612.12385): student-aware KD for looped LMs.
  **Frozen-KV bottleneck** (2612.12433): naive KV caching across loops kills
  the loop advantage — informs hybrid-loop KV design (pairs with ROLM).
  **Param-vs-compute frontier** (2612.29078): how much loops replace
  parameters — sizing guidance. **Orthogonal Looped** (2612.24410):
  orthogonalized loops cut per-loop cost. **HelixLoop** (2612.24497): loop
  transition blocks fix diminishing returns. **Autonomous loop-count**
  (2612.19950): model spends idle compute tuning its own loop count —
  literal self-improvement mechanism. **SelfLoop-RL** (2612.28220): separates
  accuracy gains from token savings. **Spectral overthinking** (2612.33405):
  why extra test-time loops degrade — sets loop-count limits.
- **Looped-model safety/monitoring**: last-loop memory can make CoT silent
  (2612.32448 — "reasoning under a cover text"), DISA depth-indexed safety
  audit (2612.32176), refusal recovery across loops (2612.26922), refusal
  beyond training depth (2612.18672), CoT forgery measurement
  (2612.29723), circuit reuse account (2612.46180), weight-sharing vs circuit
  reuse (2612.46180 dup), KV semantics in looped LMs — "Good Readers Can Be
  Poor Writers" (2612.41143), diffusion-looped state carry (2612.24815),
  block-spec for looped LMs (2612.33353), TriAD AR+diffusion modes
  (2612.29567), DiffAR intra-block AR (2612.30417), order-sampling TTS for
  masked diffusion (2612.30508), continuous diffusion LMs claim (2612.40371),
  Basil 1B reasoning-diffusion recipe (2612.37545 — 89B tokens, 1.5k H200-hrs).
- **HALO** (2612.33231): hybrid attention-linear block-diffusion LM — GDN +
  attention adapted to block-parallel decoding.

### C.5 MoE routing, offload & serving systems

- **H-OPT** (2612.35846, Dec-21): draft continuations predict *future expert
  accesses*; separate drafting depth from verification depth (more drafts =
  longer forecast, no extra verify work); learned routing forecaster +
  next-use eviction + async forecasting + budgeted prefetch. vLLM impl:
  **3.3–17.5% TPOT reduction vs fastest baseline in all 12 settings**;
  Qwen3.5/A40 drafting 2→6 tokens (verify 2) cuts TPOT 9.6–13.6%. *The
  spec-decode-for-expert-prefetch pattern — directly portable to ForgeAI's
  hybrid_offload for MoE.*
- **MoE-Suika** (2612.32217, Dec-19): reuse the resident *quantized draft* as
  side information for lossless expert offloading — host sends only residual
  bits to recover original weights bit-exact. Qwen3-30B-A3B: 7.82 bits/weight;
  block-parallel layout cuts median restore 47.4→10.3µs (**4.6×**) on RTX
  5090; startup probe picks layout by link bandwidth. *Quantized-draft-as-
  side-info is a genuinely novel offload trick for 12GB+32GB MoE serving.*
- **Joint expert-count × precision** (2612.31103, Dec-18): per-token per-layer
  runtime optimization under shared bit budget; calibration-aware error
  prediction evaluates candidates *without executing experts*; phase-aware
  sensitivity + online budget control. Qwen3-30B-A3B on Jetson Orin Nano +
  Pixel 11: 2.45–4.15×. *The right formulation for ForgeAI's mixed-precision
  expert offload.*
- **ORAS** (2612.31797, Dec-19): memory-constrained agent serving — requests
  bypass FCFS when prefix KV fully resident; else run ahead with spec decode
  on partial GPU KV + periodic full-KV verify over CPU link; preferential KV
  retention by attention concentration. GH200: **up to 2.73× task-completion
  reduction on SWE-bench agent tasks (Seed-OSS-36B)**. *Agent-shaped
  scheduling — ForgeAI serves agents.*
- **Thrashing in the KV Cache** (2612.45137, Dec-28): agentic traffic is now
  most tokens served; where a task *waits* matters under KV pressure —
  in-flight tasks hold KV and need more for final calls. Per-call priority vs
  admission compared on multi-agent tasks. *Load-control study for
  forge_server's multi-agent admission.*
- **Expert tiering on unified memory** (2612.15161): 188GB MoE on 128GB
  workstation via expert tiering. **APRO-MoE** (2612.16084): adaptive
  precision offloading SSD-backed MoE. **BigRabbit** (2612.22935): consumer-
  GPU MoE serving, expert cache + right-sized batching — ForgeAI's exact
  regime. **Nested-MoE** (2612.37744): one checkpoint → several memory tiers.
  **ProFiMoE** (2612.38535): promotion-aware multi-fidelity experts.
  **ReFrame** (2612.41967): elastic expert-KV memory sharing in fixed VRAM.
  **Expert placement drift** (2612.37069), **Ferry** coordinated expert
  movement lossless batched offload (2612.14885), **routing predictability**
  (2612.13265 — determines prefetch feasibility), **routing-error repair**
  (2612.12529 — final layers absorb most routing damage → aggressive expert
  pruning budget), **routing flexibility limits** (2612.28906), **expert
  skipping** contribution-aware (2612.18209), **CAPE-MoE** on-device pooling
  (2612.24005), shared-expert adapters (2612.29764), StaVER stable routing
  (2612.31670), AdaWhiten low-rank MoE compression (2612.28368), Poisson-kernel
  MoE init (2612.12933), interconnect-time anatomy (2612.24012), efficient
  agent serving on MoE (2612.44757), 552B batch-1 profile (2612.38926 —
  host-bandwidth walls, realistic offload numbers), Cast locality-aware
  multi-agent colocation (2612.46239), REDKNOT-MLA cross-prefix deep-state
  reuse (2612.46785), agentic MoE serving (2612.44757).
- **Serving systems**: TraCT CXL shared-memory KV (2612.13607), unified
  prefill+decode routing (2612.14893), **CARTA** joint admission+compaction+
  eviction for agent serving (2612.14381), UnifiedSparse cross-phase KV
  pooling for sparse-attn PD (2612.15197), **KVCC** compiling KV optimizations
  into production engines (2612.16243 — the paper→production bridge ForgeAI
  needs), KV-management simulator (2612.22271 — cheap tuning vs GPU-hours),
  ST-DAG verified state-transition DAG for agentic RL rollouts (2612.21412 —
  cuts rollout cost via verified tool-result reuse), HeteroLLM sub-computation
  disaggregation (2612.15731), **Eidolon** speculative *action* execution for
  OS agents (2612.21689 — spec-decode idea lifted to agent level),
  execution/persistence granularity for hybrid prefill (2612.44169),
  PD routing to minimize queueing externality (2612.41966), decode-rank
  scheduling EvoDP (2612.26085), PD-Next sparse-attn MoE goodput
  (2612.26609 — KV capacity not FLOPs binds), consumer-GPU serving metrics
  done right (2612.28002), DLM stopping semantics in batched serving
  (2612.29041), KV migration compute+network co-opt (2612.34363),
  SFFS sparse flash-attn FP8 softmax (2612.36450), S-GAP N:M activation
  sparsity prefill (2612.42805), circuit reuse in looped transformers
  (2612.46180), sparse-prefill question-position bias (2612.28503 — eval
  caveat for long-context claims), Penro Loop endless-ascent context mgmt
  (2612.27532).
- **Rootstock-1B** (2612.45579, Dec-28): complete 1B LM trained from scratch
  on ONE RTX 3090 over ~6 months — 681M→1.084B depth-growth, 46.6B tokens,
  SFT+RLVR; 2,689 GPU-hours / ~1,548kWh total; beats Pythia/OLMo-1B same-
  tokens on 8/10 tasks; chat model competitive w/ 1.5–1.7B on function
  calling + grounded QA, behind on math/code. *Full public recipe for
  consumer-GPU SLM training — reference for ForgeAI's SLM line.*

### C.6 RSI / self-improvement / self-evolving agents (the new subfield)

~35 in-window papers. ForgeAI's engine-R&D + code_evolve + self_play loops are
the exact object of study. Organized by what transfers.

**Benchmarks & measurement:**

- **RSI-Exam 1.0** (2612.12838, Dec-8): 80 executable research tasks (35
  public/45 private, 6 domains, 130+ expert contributors); agent has 12h to
  improve a *working* method on visible inputs; hidden verifier executes once
  on unseen inputs — measures whether improvement *generalizes*, not just
  observed-metric gains. *Adopt this eval shape for ForgeAI's RSI loop —
  hidden-input verification is the missing rigor.*
- **RSI meta-analysis** (2612.14864, Dec-9): systematic review of weight-
  updating RSI on verifiable math/code benchmarks; 3,452 records → 134 framed
  → 720 full-text; idealized model: one filtering round shifts log-odds by a
  constant → reference trajectory shapes. *Tells which loop shapes actually
  compound vs plateau.*
- **RSI-Index** (2612.23623): large-scale RSI eval infrastructure.
  **RSI-Compass** (2612.18769): framework for evaluating autonomous research
  capability growth. **RSI-Audit** (2612.22670): can frontier agents audit RL
  environments for RSI? **CLOVER** (2612.21750): verifying RSI in open-ended
  QA where no answer key exists. **RSI-Drift** (2612.21771): do RSI agents
  evolve correctly under distribution shift. **Token-efficiency RSI**
  (2612.22689): RSI targeting whole-task token cost.

**Failure modes (read before scaling any self-edit loop):**

- **Winner's Curse in RSI** (2612.35155, Dec-21): agents pick best-of-K edits
  on m validation tasks → selection bias overstates gains. **Double-Checked
  Acceptance**: select winner on each half of validation batch, evaluate on
  other half → unbiased for mean true gain of the two winners; exact MSE
  derivation; agreement requirement trades commits for abstentions. 12×15-step
  runs HumanEval+/Polyglot (Sonnet 4, GPT-4o): per-step confirmation bias
  +3.90–4.37pts → ~0; held-out solve +6.6–8.8pts. *Direct fix for
  ForgeAI's evolve-pool selection.*
- **Recursive Self-Deterioration** (2612.31822, Dec-19): coupled learning
  mechanisms (artifact reuse + self-selected tasks) can jointly deteriorate a
  protected objective even when each alone improves — joint property, not
  decomposable; path decomposition identifies cross-mechanism contributions
  that leave-one-out ablations miss; shared correction budget moves the
  improve/deteriorate boundary. *The theoretical warning for ForgeAI's
  coupled self_play + code_evolve + memory loops.*
- **Verifier signals & spec violations** (2612.36177, Dec-22): pre-registered
  replication — agents rewriting own system prompts over 4 generations; hidden-
  suite verifier produced prompts violating spec on **24.3pts fewer problems**
  than visible-test verifier, all 5 seeds + holdout. Agents propose
  prohibitions the visible-test gate rejects. *Visible-test selection
  rewards spec-fitting; ForgeAI's eval_pool verifiers need hidden checks.*
- **Skill Lock-In** (2612.38463, Dec-23): self-evolving skill libraries retain
  harmful skills — judge bias affects removal vs admission asymmetrically;
  sparse use + optimistic feedback + routing changes interact. **PAWL**
  (Paired Anytime-valid Watchdog): random skill withholding for task-matched
  no-skill references + anytime-valid bounds → retires 16/18 planted harmful
  skills vs 2 for success-count baseline. *For ForgeAI's skill/adapter
  libraries.*
- **Overfitting in RSI** (2612.19209): harness edits overfit small eval suites
  — information-theoretic + calibrated semantic verification mitigation.
  **Error Books** (2612.16674): prevent self-edits that improve task X while
  regressing self-improvement ability — collateral-regression control.
  **FalseLead** (2612.23467): garbage experiment logs poison future RSI
  decisions — audit layer for ForgeAI's BUG_LOG/digest pipeline (meta!).
  **Solver-progress outruns selection** (2612.12902): verification becomes
  bottleneck once solvers improve. **When Visible Rules Fail** (2612.32722):
  verbatim rules still get violated by self-evolving agents. **Reckless RSI**
  (2612.27214): measuring whether AIs can be trusted with AI development.
  **Experience Mirage** (2612.45911, Dec-29): real trading experiences mislead
  financial agents — memory formation credits market beta to actions; memory
  reuse degrades returns even with current conditions visible. *Cautionary
  for ForgeAI's experience/memory reuse in live-learning.*
- **Learning dynamics for RSI** (2612.30693, Dec-18): PRELUDE — propagate
  learner+material effects along shared reference continuation to predict
  future performance; first-order ranking-reversal proofs; matched-compute
  gains +28.37/+21.98pts ΣΔ over Iterative RFT on Qwen3-4B/OLMo-3-7B. *Budgeted
  update selection for parameter-level RSI.*

**Engine-level RSI (the closest papers to ForgeAI's mission):**

- **FastRSI** (2612.45300, Dec-28): non-intrusive RSI on *production* inference
  engines — replaces engine generation (scheduler, memory pools, captured
  graphs) not worker process; native constructors over resident workers/
  communicators/weights rebuild generations in **4.4–8.8s on SGLang stress
  suites, 13.6–30.2s on 511GB MoE**; worker-group replacement for incompatible
  edits w/ pre-CUDA staging + weight-vault reuse; **RevaFX** replays engine's
  unmodified Python scheduler on virtual clock for cheap eval. Five-method
  adapter, no forks. *This is literally ForgeAI's engine-R&D loop productized
  — study the adapter design.*
- **FleetRSI** (2612.16214, Dec-10): agent-GPU disaggregation for serving-engine
  RSI — trunk-level macro planning + snapshot-pinned local optimization steer
  concurrent agents along distinct directions; solves serial-loop + idle-GPU-
  during-decision-bubbles + restart-per-config problems. *Scaling pattern for
  ForgeAI's parallel R&D rounds.*
- **EvoServe** (2612.27311, Dec-16): human-guided RSI for SGLang serving —
  coding agent implements/evaluates candidate changes from profiling +
  persistent skill of experimental evidence; researcher sets stage goals +
  reviews deployment. RTX PRO 5000: 1.14→2.14 QPS; H-series: 28.81→34.34 QPS.
  *Working existence proof that agent-driven engine optimization compounds.*
- **RedRSI-Serve** (2612.18163): companion production multi-agent RSI serving
  system. **RedRSI-RL** (2612.18215): RSI on post-training infrastructure via
  memory-driven evolving workflows. **Kanon** (2612.41831): infrastructure-
  level RSI for accelerator kernels. **SOCR** (2612.30126): CPU/cluster
  scheduling strategies applied to RSI workflow phases — fits hybrid
  hardware. **"Recursive" lessons from kernel optimization** (2612.33075):
  escaping local optima in agentic kernel tuning.
- **Harness-level RSI**: HarnessWorld lookahead world-model prices harness
  edits before running (2612.15249), HarnessWeaver task-conditioned harness
  composition (2612.16328), Rethinking search agents beyond weights
  (2612.15230), NavRSI multi-objective harness evolution (2612.25663),
  RoVeRSI rolling-verified RSI under noisy batched feedback (2612.25282),
  BoRSI brain-oriented (2612.24958), Recurva nested-loop explicit RSI
  (2612.29132), Multivac-RSI unified loop+gate (2612.39353), Cadence bounded
  two-tempo RSI (2612.46053), Constant Share compute-optimal RSI budget
  (2612.45343), Beyond Warm Starts discovery→deployment gap (2612.45398),
  Do Better Answers make better learners (2612.42271), Safety-Gated clinical
  RSI pattern (2612.41292), Polyphony RSI for agent red-teaming (2612.44660),
  CLS-RSI complementary learning systems (2612.35114), Onus verifier-free
  tool-agent self-improvement (2612.21080), PinPatch failure-learning
  procedures for small models (2612.25716 — perfect for 1.7B class),
  Zevo autonomous model development (2612.22933), Recursive Autonomous
  Science (2612.33746), Assayer V2 self-applicable graph format (2612.28472),
  Evidence-gated memory vs lucky runs (2612.32088), Failures→evolution
  behavioral rubrics (2612.33053), Memory Self-Play self-evolving memory
  agents (2612.43997), AdaMem RL memory selection/ordering (2612.38351),
  utility-based long-term memory access (2612.43628), long-term memory as DB
  workload (2612.36815), ETHOGRAM tool-trace clustering (2612.35583),
  real-time CU agents asymmetric self-play (2612.41976), GhostRepo session-
  telemetry repo reconstruction privacy leak (2612.45632 — caution for
  cloud-offload telemetry).

### C.7 RLVR / post-training / distillation

- **Train/inference engine mismatch**: Bounding Token Divergence for stable
  RLVR (2612.42394 — FP divergence between inference and training engines —
  real issue for local RLVR); IsoExec eliminating train-inference mismatch
  (2612.27534). *ForgeAI's RLVR pipeline must verify engine parity.*
- **Zero-signal recovery**: self-guidance fixes zero-advantage GRPO groups
  (2612.14890); execution-certified hindsight relabeling rescues zero-
  gradient groups in agent RL (2612.22000 — for code-evolve where 60–80%
  rollouts fail); PACE progress-aware curriculum reuses pre-error contexts,
  avoids regenerating prefixes (2612.23090 — big rollout cost saving);
  STIR state-guided trajectory intervention (2612.26329); Caps tames failure
  tails — 55% token waste on failing rollouts (2612.43236); diversity-
  preserving RLVR via information projection fights GRPO collapse
  (2612.38168); RLPgR dependency-aware progress rewards (2612.36261); CIPS
  correct-incorrect prefix baseline (2612.36549); focal credit for ultra-
  long-horizon agentic RL (2612.37570); verifier diversity bounds RLVR
  learning (2612.29096); WitnessPlay autonomous counterfactual discovery
  beats frontier judges (2612.32032); fidelity-resolution principle — when
  fine-grained credit helps/hurts (2612.24328); reward-hacking prediction
  needs gradient geometry (2612.24033); small GRPO judges' failure
  thresholds (2612.33182 — ForgeAI uses small judges); APEX offline RLVR
  verifier-label reuse (2612.28864); InScribe internalizing scaffolds via
  agentic RL (2612.30546); hindsight PRM for multi-turn agents (2612.25436);
  delta steering — does RLVR math transfer across models (2612.29747);
  entropy ledger diagnostic (2612.19194); reward shaping for token-efficient
  reasoning (2612.23441); rubric rewards beyond correctness for coding agents
  (2612.16829); implied objectives of reward-dependent sampling (2612.14065);
  escaping majority lock-in label-free self-improvement (2612.37014);
  execution-anchored self-evolving reasoning (2612.40227); rubrics-as-
  selectors trajectory downsampling (2612.44752); adaptive test selection for
  program-repair RL (2612.37932).
- **On-policy distillation**: why so few tokens suffice (2612.40441 — sparse-
  supervision gradient analysis → cheaper distillation); advantage signs make/
  break OPD (2612.44503 — why stronger teachers can hurt); LiveOPD advantage
  freshness in async OPD (2612.42984 — stale-rollout destabilization);
  Encore anchored rollout reuse halves teacher-scoring (2612.20324);
  recovery/transfer/forgetting in OPD (2612.13544); cross-tokenizer
  distillation via sequence alignment (2612.16905 — needed for ForgeAI's
  heterogeneous model family); SENS needs-driven self-evolving synthesis
  (2612.20551); delay-aware edge distillation (2612.19665); MOPD cluster —
  multi-teacher dynamic depth (2612.28238), merge-once-then-distill
  (2612.28478), filter-learn-anchor verified transition amplification
  (2612.28498); PREACT pre-commitment teacher guidance for multi-turn OPD
  (2612.38783 — teacher picks student response *before* env execution,
  shaping future states); SP-OPD safety-preserving OPD gradient masking
  (2612.12969).
- **SLM tool-use learning** (2612.28037, Dec-17): head-to-head notes vs
  retrieval vs LoRA for 0.8–1.7B models on 1,200 BFCL-derived tasks with
  perfect judge — **only fine-tuning taught much**; LFM2.5-1.2B learned most
  reliably, Qwen3.5-0.8B most overall; models that can't already solve
  multi-turn tasks learn ~nothing from notes/examples. *Sobering input for
  ForgeAI's live-learning stack: SLMs may need weight updates, not just
  memory.*
- **Weight-space programming**: tool-use+reasoning key to WSP with open
  weights (2612.27474); can WSP replace GRPO for post-training (2612.25872) —
  RSI-adjacent gradient-free weight editing.
- **Optimizer idea**: position-aware RoPE preconditioning (2612.20186) —
  RoPE induces per-frequency LR mismatch; preconditioner is a concrete
  optimizer R&D candidate. **Coupled weight decay inflates forgetting**
  (2612.24452 — Adam vs AdamW, one-flag fix for continual runs).
  **Mix Merge** (2612.34421): merging across data mixtures as LR-decay
  alternative — small-model training recipe. **Tokenzier×optimizer gap**
  (2612.25092): tokenizer frequency imbalance drives AdamW–SGD gap in SLMs.
  **Data selection cluster**: LevUCB bandit-style (2612.38774), RoPE-filter
  long-range dependency selection (2612.45342), semantic-needle attention-
  calibrated selection (2612.45860), CommunityMix metadata-community mixture
  (2612.43960), forward-pass utility estimation halves cost (2612.45975),
  item-response scaling ladders (2612.36051), ADIS-Law annealing-phase domain
  injection (2612.36285), continual-learning year-of-news fact dynamics
  (2612.34737), catalyzed finetuning (2612.34081), subspace protection PEFT
  unified view (2612.31557), SAE-locked LoRA surgical edits (2612.31107),
  dual-null LoRA preserves safety alignment (2612.25563), role-aware LoRA
  merging (2612.30167), NG-LoRA closed-form natural gradient (2612.31559),
  task-identity subspace routing (2612.34486).

### C.8 Agents, memory, RAG & retrieval

- **AutoSE** (2612.41927, Dec-25): local-first SWE agent for small open-weight
  models — one-command install, discovers local runtimes, budgets against the
  *actually-served* context window (runtimes silently discard oldest messages!),
  routes each request to workflow depth matching task, accepts completion only
  when a requirements ledger parsed *outside* the model confirms it, every side
  effect reviewable/reversible. 42 SWE-rebench tasks. *The deployment reality
  ForgeAI targets — study the ledger-verification + runtime-discovery design.*
- **Harness engineering as capacity substitute** (2612.27703, Dec-17): KEEL
  six-layer harness (semantic context, typed intent compilation, deterministic
  temporal grounding, coverage contracts, budgeted control, model-free output
  verification) lifts 0.8–2B 4-bit CPU-only models from 17–37% → **75–85%** on
  text-to-SQL. *Formal argument + working system that harness > model for
  commodity hardware — validates ForgeAI's whole approach.*
- **Context compression for agents**: recoverable compression preserving
  recoverability of dropped context (2612.12493); evidence-retention benchmark
  measuring what survives compression over long runs (2612.22551 — eval for
  ForgeAI's memory subsystem); Penro Loop (2612.27532); MANTA Matryoshka
  adaptive-rate context compression (2612.32455); DiffContext learned adaptive
  budgets w/ risk control (2612.28907).
- **Tool use**: Tool-Prune schema pruning + quantized retrieval + confidence-
  gated routing — 124k-token catalogs → sub-ms (2612.12523); ToolVisor
  interface virtualization for speculative tool execution — sandbox side
  effects for speculative calls (2612.17637 — complements persistent_executor);
  structure-aware uncertainty → agentic routing in code gen (2612.22031);
  agentic codegen convergence as correctness signal (2612.38770);
  ETHOGRAM trace clustering → reusable procedures (2612.35583);
  Small-LM autonomous operational agents — can 8B hold planning role
  (2612.38017); SLM state-tracking loses task-state across turns —
  environment-side reminders help (2612.21021); SLM fine-tuning decision
  framework (2612.19580); early hallucination detection via confidence
  trajectories (2612.16213); nano-vLLM verified agent-written inference code
  methodology (2612.16993); SpaghettiCodeBench repo maintainability beyond
  task completion (2612.25624 — relevant to ForgeAI self-modifications);
  From Tasks to Projects long-horizon SWE eval (2612.21569); Auditing the
  Winner — critic disagreement upper bound, selectors fail 35–45% on SWE-
  agent trajectories (2612.22849 — quantifies best-of-N limits in eval_pool);
  AgentBlackBox counterfactual world models for agent debugging (2612.13437).
- **Memory**: LLM memory after source revocation — claim persistence +
  targeted invalidation in RAG (2612.12564 — stale-source correctness for
  cached answers); Memory Is Not Permission — poisoned-memory→tool-call
  attacks (2612.40629); Read-Only Is Not Safe — planner/executor trust-boundary
  gaps at multi-agent coding handoff (2612.44870 — mirrors ForgeAI sandbox
  posture); Memory Self-Play (2612.43997); AdaMem (2612.38351); utility-based
  access (2612.43628); long-term memory as DB workload (2612.36815);
  Matryoshka adaptive dimension for on-device vector retrieval (2612.36185 —
  DRAM/flash-tier embeddings fit storage-constrained retrieval);
  quantize-repair-check embedders <16bit (2612.39298); DiskANN throughput via
  residual quantization (2612.40938 — ANN-on-disk for DiskTokenCache-style
  retrieval); Venice spectral rate-distortion VQ for vector search
  (2612.43859); count bytes not vectors — many low-bit vectors beat few FP
  (2612.23342); embedding distortion-rate law (2612.17664 — exact sizing
  guide for retrieval caches); MAG shared-param retrieval/rerank/planning
  (2612.37124); multi-agent memory systems cluster (2612.44916 same-text-
  different-cache, 2612.36815, 2612.43628, 2612.38351).

### C.9 Safety, security & eval integrity

- **PAJ / Pruning Awakens the Jailbreak** (2612.38785, Dec-23 — *subagent
  report had ID typo 2612.38783; verified correct ID*): training-free pruning
  activates dormant backdoors in safety-aligned LMs. *ForgeAI prunes and
  quantizes open weights — audit pruned checkpoints before deployment.*
- **The Compression Tax** (2612.24159): PTQ redistributes safety/fairness
  failures — same caution at quant level.
- **Multi-agent prompt infection**: MASIF — information-flow control extended
  to multi-agent systems via global variable store + taint tracking; single-
  agent IFC (FIDES/CaMeL) breaks at agent boundaries (2612.37946). Directly
  relevant — ForgeAI runs multi-agent + sandboxed code.
- **Sandbox guarantees for self-evolving agents** (2612.20339): what a process
  sandbox can/cannot guarantee — formalizes limits, calibrates
  persistent_executor trust boundary. **AgentBridged Sandbox** (2612.38059):
  isolation model beyond containerization.
- **CoT monitoring**: CoTWatch activation oracles as CoT monitors (2612.30946);
  last-loop silent CoT in looped transformers (2612.32448 — monitorability
  caveat); CoT forgery injection attacks (2612.29723); DISA depth-indexed
  safety audit (2612.32176); refusal recovery across loops (2612.26922);
  reasoning-as-alibi introspective blindness / observer collapse (2612.34295 —
  self-report limits for oversight); GAIT goal-conditioned intent verification
  (2612.14080); adversarial self-play for multi-turn safety (2612.23707);
  Safety and KV Compression Do Not Couple — harmfulness-refusal-guided token
  deletion vs jailbreaks (2612.37759 — KV compression and safety decouple,
  useful negative result); jailbreak-eval measurement error (2612.43355 —
  "Ignore Previous Scores"); SoK jailbreak-eval flaws (2612.19281).
- **Side channels**: Your Cache Leaves a Trail — prompt leakage through CPU-GPU
  KV-cache management (2612.27785 — security caveat for ForgeAI offload
  design); cross-tenant leakage from shared speculative corpora (2612.26615 —
  caveat for history-based spec decoding); LoRA backdoor detection limits —
  weights aren't enough (2612.28778); weight-editor target identification
  after quantization (2612.23086); Auditing LoRA adapters without running the
  model (2612.41691); divide-and-poison dispersed RAG poisoning (2612.19745);
  PrivGate on-device cumulative-leakage control (2612.23838); adaptive SLM
  guardrail LoRA (2612.12682); dual-null LoRA preserves alignment through FT
  (2612.25563); SP-OPD safety-preserving distillation (2612.12969).

### C.10 Small models, data, tokenization & misc

- **IsoLM** (2612.17062, Dec-10): vocabulary-free output heads — replaces
  V×d embedding/unembedding (**50–94% of SLM params**) with frozen contrastive
  semantic manifold (google/embeddinggemma-2) + ZCA whitening + logit
  temperature + residual adapter + bias MLP. 4.77M-param IsoLM beats 22M
  scratch baseline on val PPL; WikiText-103: 16.9× smaller param count.
  Rare-word PPL 1,495× better. *Big footprint lever for ForgeAI's 0.5–1.7B
  models — but it's a new-model architecture decision, not a retrofit.*
- **Diffusion-LM cluster**: continuous diffusion LMs claim beating GPTs on
  intelligence tasks (2612.40371 — verify before believing); TriAD tri-mode
  AR+diffusion (2612.29567); DiffAR intra-block AR (2612.30417); sample-order
  TTS for masked diffusion (2612.30508); don't-restart-loop state carry
  (2612.24815); DiffuMamba-H-8B SSM backbone for diffusion (2612.36106);
  HALO hybrid block diffusion (2612.33231); Basil 1B recipe (2612.37545).
- **Data/tokenizer**: TOFU byte-level tokenizer vocabulary inspection
  (2612.35311 — tokenization bugs bite evals); implicit neural tokenizers
  (2612.26601); task-identity subspace routing (2612.34486); BFPS folded
  prefix-scan context parallelism for linear attention (2612.46190);
  shared-token-coordinates + QK caps for distance modeling (2612.34777);
  RoPE long-range decay theory (2612.34444).
- **Benchmarks/misc**: Senior SWE-bench detail in §B; Recoverable Context
  Compression (2612.12493); evidence-retention benchmark (2612.22551);
  quantized-model think-budget remedy (2612.12635 — 4-bit reasoners ramble
  longer; scheduling recovers speedup); ConciseQuant detail in §C.3;
  real-returns-mirage financial agents (2612.45911) in §C.6.

---

## D. Updated experiment ranking (supersedes §ranking in the targeted digest)

Ordered by (expected gain × probability of working on ForgeAI's stack) ÷ cost.

1. **PRO-KV / PinForge mean-offset audit (C.1)** — cheapest possible check:
   does ForgeAI's int4/NVFP4 KV path subtract per-request key mean before
   quantization? vLLM/llama.cpp both ship the bug class (80%→0%). ~50-line
   probe on lfm3 KV cache. *Do first — could be a live correctness bug.*
2. **AuthorityKV guard on eviction (C.1)** — if ForgeAI evicts agent-prompt KV,
   system>user>tool authority ordering must be protected spans. ~20-line rule
   on top of existing scorers; 91–97% reversal removal in paper.
3. **PSA-style predictive prefetch (C.1)** — extend copy-pointer-prefetch:
   predict next-layer top-keys from current-layer scores, prefetch from host
   during prior-layer compute. 1.6× host-KV decode on Gemma-4-31B. Direct
   upgrade to `cpu_kv_offload`/lookahead path.
4. **Flash-GDN2 kernel check (C.4)** — GDN-2 on SM120/Blackwell; ForgeAI V13
   uses GDN-2 side-paths. Verify code/kernel availability; if Triton/CUDA
   source exists, port behind existing GDN2 path.
5. **Winner's-Curse double-checked acceptance in eval_pool (C.6)** — split
   validation halves for candidate selection; +6.6–8.8pts held-out in paper,
   ~30 lines. Pairs with existing nonce/canary infra.
6. **RSI-Exam-style hidden-input verification for evolve loop (C.6)** —
   visible-test selection rewards spec violations (24.3pt gap). Add held-out
   verifier pass before promotion; aligns with existing eval_pool nonce design.
7. **JIT spec decoding probe (C.2)** — online kernel-regression drafter, no
   offline training, 2.0–2.7× across sizes; compare vs current spec_adapt on
   lfm3. Removes drafter-training tax for every future model.
8. **TurboDecode rollback principle for GDN (C.2)** — O(rd) update-factor
   caching decouples matrix-state commit; 5.75× faster commit than SGLang
   ReplaySSM. If ForgeAI ever spec-verifies on GDN layers, this is the
   enabling trick.
9. **KV bake-off wave-3 (C.1)** — candidates: MEMENTO (reread eviction),
   Keep-What-Will-Be-Read (learned keep/merge), EmbedKV (rate-scalable codec),
   KV-Kashin (2-bit), Healing cross-layer (27–47×), SGF (fixed-state+orbital),
   vs current s4r/int4+host. Iso-budget needle+RULER on lfm3.
10. **H-OPT expert-prefetch drafting (C.5)** — if/when MoE offload matters
    (V14 MoE-FFN): draft-depth≠verify-depth + learned routing forecaster.
    vLLM impl exists to study.
11. **FastRSI generation-replacement pattern (C.6)** — engine edits evaluated
    without cold restart (4.4–30s rebuilds); RevaFX virtual-clock scheduler
    replay = cheap eval before GPU trials. Applies to ForgeAI engine R&D loop.
12. **Looped-LM decode: ROLM (C.4)** — only if looped models adopted; 3.3×
    decode via MoE-style chunk routing, no training. Watch LoopServe/MixLoop
    for scheduling co-design.
13. **SLM tool-learning reality check (C.7)** — notes/RAG teach little to
    0.8–1.7B models that can't already solve multi-turn tasks; only LoRA did.
    Recalibrate live-learning expectations for the 1.7B class.
14. **ConciseQuant-style think-length audit (C.3)** — measure whether ForgeAI's
    quantized checkpoints inflate reasoning length (PTQ overthinking is
    documented); if yes, apply one-sided reflection suppression offline.
15. **IsoLM vocab-free heads (C.10)** — architecture-level: 50–94% of SLM
    params are embeddings; frozen semantic manifold replaces them. Only for a
    future from-scratch SLM, not retrofit.

**Explicitly NOT recommended (new cautions):**
- Don't trust visible-test-only selection for self-edits (spec-violation
  reward is measurable: 24.3pt gap).
- Don't assume KV compression is safety-neutral (Compression Tax; PAJ shows
  pruning activates dormant backdoors — audit quantized/pruned ckpts).
- Don't measure spec-decode wins on microbench only (self-spec gains vanish
  on free-running trajectories; MTP acceptance doesn't transfer across domains).
- Don't assume agent memory reuse is reliable (Experience Mirage; skill
  lock-in; poisoned-memory→tool-call path exists).
- Don't assume SLMs learn tool-use from context alone (notes/RAG failed in
  controlled study; LoRA required).

---

## E. Appendix — full selected-candidate catalog

Every candidate that survived the 3-chunk screen and dedupe (406 records;
picks detailed in section C also appear here verbatim). Sorted by arXiv ID.
One line each: `id | submitted | primary-cat | title`.

2612.12340 | 2026-12-08 | cs.LG | Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning
2612.12385 | 2026-12-08 | cs.CL | LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models
2612.12433 | 2026-12-08 | cs.LG | Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers
2612.12493 | 2026-12-08 | cs.AI | Recoverable Context Compression for Long-Horizon LLM Agents
2612.12523 | 2026-12-08 | cs.AI | Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents
2612.12529 | 2026-12-08 | cs.LG | Do Mixture-of-Experts Transformers Repair Routing Errors?
2612.12564 | 2026-12-08 | cs.CL | LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG
2612.12635 | 2026-12-08 | cs.LG | Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution
2612.12682 | 2026-12-08 | cs.AI | Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness
2612.12838 | 2026-12-08 | cs.AI | RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research
2612.12902 | 2026-12-08 | cs.AI | When Solver Progress Outruns Selection in Self-Evolving Agents
2612.12933 | 2026-12-08 | cs.LG | Poisson-Kernel Attention Initialization for Sparse MoE Pretraining
2612.12939 | 2026-12-08 | cs.LG | Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention
2612.12957 | 2026-12-08 | cs.AI | Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving
2612.12969 | 2026-12-08 | cs.AI | SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking
2612.13265 | 2026-12-08 | cs.LG | How Predictable Is Expert Routing in MoE Models?
2612.13385 | 2026-12-08 | cs.CL | Scaling Looped Language Models: Regularization and Efficiency in Depth
2612.13437 | 2026-12-08 | cs.CL | AgentBlackBox: Learning Counterfactual World Models for Debugging and Repairing Language Agents
2612.13544 | 2026-12-08 | cs.LG | Recovery, Transfer and Forgetting with On-Policy Distillation
2612.13607 | 2026-12-08 | cs.DC | TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale
2612.13790 | 2026-12-08 | cs.AR | BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores
2612.14019 | 2026-12-08 | cs.LG | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression
2612.14065 | 2026-12-08 | cs.LG | Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR
2612.14080 | 2026-12-08 | cs.CR | GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests
2612.14177 | 2026-12-09 | cs.LG | Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell
2612.14213 | 2026-12-09 | cs.LG | TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference
2612.14279 | 2026-12-09 | cs.CL | AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference
2612.14376 | 2026-12-09 | cs.CL | AuthorityKV: Preventing Authority Reversals in KV-Cache Compression
2612.14381 | 2026-12-09 | cs.DC | CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving
2612.14420 | 2026-12-09 | cs.AI | HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV
2612.14864 | 2026-12-09 | cs.AI | Recursive Self-Improvement of Large Language Models: A Meta-Analysis
2612.14885 | 2026-12-09 | cs.DC | Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading
2612.14890 | 2026-12-09 | cs.AI | One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning
2612.14893 | 2026-12-09 | cs.DC | Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving
2612.14972 | 2026-12-09 | cs.LG | CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning
2612.15005 | 2026-12-09 | cs.AI | LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models
2612.15161 | 2026-12-09 | cs.DC | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation
2612.15197 | 2026-12-09 | cs.DC | UnifiedSparse: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving
2612.15230 | 2026-12-09 | cs.AI | Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement
2612.15249 | 2026-12-09 | cs.AI | HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses
2612.15467 | 2026-12-09 | cs.LG | MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design
2612.15731 | 2026-12-09 | cs.DC | HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference
2612.15818 | 2026-12-09 | cs.LG | Healing Unlocks Deep Cross-Layer KV Cache Compression
2612.15928 | 2026-12-10 | cs.LG | LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine
2612.16084 | 2026-12-10 | cs.LG | APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving
2612.16196 | 2026-12-10 | cs.DC | BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving
2612.16206 | 2026-12-10 | cs.DC | Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving
2612.16213 | 2026-12-10 | cs.LG | Early Hallucination Detection in Small Language Models via Confidence Trajectories
2612.16214 | 2026-12-10 | cs.DC | FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation
2612.16243 | 2026-12-10 | cs.LG | KVCC: Compiling KV Cache Optimizations into Production Inference Engines
2612.16328 | 2026-12-10 | cs.AI | HarnessWeaver: Continual Self-Improvement through Task-Conditioned Harness Composition and Model Routing
2612.16389 | 2026-12-10 | cs.LG | Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches
2612.16674 | 2026-12-10 | cs.CL | Better at Tasks, Better at Self-Improvement? Controlling Collateral Regressions in Recursive Self-Improvement via Error Books
2612.16829 | 2026-12-10 | cs.LG | What Makes a Good Rubric Reward? Reinforcement Learning for Coding Agents Beyond Correctness
2612.16905 | 2026-12-10 | cs.CL | Improved Cross Tokenizer Distillation via Sequence Alignment Maximization
2612.16993 | 2026-12-10 | cs.AI | From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM
2612.17062 | 2026-12-10 | cs.CL | From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models
2612.17084 | 2026-12-10 | cs.CL | Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models
2612.17562 | 2026-12-10 | cs.CL | Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement
2612.17590 | 2026-12-10 | cs.DC | BRACE: Distortion-Budgeted KV-Cache Communication and Repair for Efficient Multi-Agent LLM Serving
2612.17637 | 2026-12-10 | cs.AI | ToolVisor: Interface Virtualization for Speculative Tool Execution by AI Agents
2612.17664 | 2026-12-10 | cs.IR | Configuring Project-then-Quantize Embedding Compression: An Exact Distortion-Rate Law and Recall Prediction
2612.17739 | 2026-12-10 | cs.DC | Reducing Verification and Drafting Costs in Lossless Speculative Decoding
2612.17856 | 2026-12-11 | cs.PF | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model
2612.17917 | 2026-12-11 | cs.AI | QuantEL: Quantization-Informed Activation Editing Localization for Hallucination Mitigation in Quantized LLMs
2612.18060 | 2026-12-11 | cs.DC | Downshift: Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving
2612.18073 | 2026-12-11 | cs.CL | PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding
2612.18125 | 2026-12-11 | cs.PF | Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective
2612.18163 | 2026-12-11 | cs.AI | RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving
2612.18209 | 2026-12-11 | cs.LG | Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs
2612.18215 | 2026-12-11 | cs.AI | RedRSI-RL: Recursive Self-Improvement of Post-Training Infrastructure via Memory-Driven Evolving Workflows and Runtime Co-Design
2612.18227 | 2026-12-11 | cs.AI | Separating Weight-Derived and Activation-Dependent Components of Adjacent-Layer KV Dependencies for KV Cache Compression
2612.18252 | 2026-12-11 | cs.AI | DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models
2612.18604 | 2026-12-11 | cs.AI | How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding
2612.18672 | 2026-12-11 | cs.LG | Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models
2612.18769 | 2026-12-11 | cs.AI | RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement
2612.19178 | 2026-12-09 | cs.AR | Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving
2612.19194 | 2026-12-10 | cs.LG | Where Does the Entropy Go? An Entropy Ledger for Reinforcement Learning with Verifiable Rewards
2612.19204 | 2026-12-11 | cs.LG | LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models
2612.19209 | 2026-12-11 | cs.LG | Mitigating Overfitting in Recursive Self-Improvement via Information-Theoretic and Calibrated Semantic Verification
2612.19368 | 2026-12-11 | cs.AI | ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization
2612.19412 | 2026-12-11 | cs.AI | Consolidating Specialized Drafters for Multi-Domain Speculative Decoding
2612.19580 | 2026-12-12 | cs.AI | A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning
2612.19665 | 2026-12-12 | cs.LG | Delay-Aware Online Distillation Scheduling for Continual Adaptation of Edge LLMs
2612.19709 | 2026-12-12 | cs.LG | Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV
2612.19731 | 2026-12-12 | cs.LG | A Calibrated Canary: Per-Input Verification for Sub-8-Bit KV Compression in On-Device Agents
2612.19745 | 2026-12-12 | cs.CR | Divide and Poison: Dispersed RAG Poisoning Evades Similarity-Based Defenses
2612.19754 | 2026-12-12 | cs.AI | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE
2612.19820 | 2026-12-12 | cs.DC | SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs
2612.19886 | 2026-12-12 | cs.LG | Rescaling Removes Most of the Rounded-Loss Advantage of Training Under NVFP4
2612.19950 | 2026-12-12 | cs.AI | Autonomous Self-Optimization of a Variable-Loop Transformer
2612.20186 | 2026-12-12 | cs.LG | One Learning Rate, Many Positional Steps: Position-Aware RoPE Preconditioning
2612.20324 | 2026-12-13 | cs.LG | Why Use Rollouts Only Once? Encore: Efficient On-Policy Distillation with Anchored Rollout Reuse
2612.20339 | 2026-12-13 | cs.OS | Decide on a Copy, Act on Behalf: What a Process Sandbox, Can and Cannot Guarantee for Self-Evolving Agents
2612.20381 | 2026-12-13 | cs.DC | Interlace: Reclaiming Host KV Cache for LLM Agent Workflows
2612.20436 | 2026-12-13 | cs.LG | What to Measure When Allocating Precision in MoE Models
2612.20507 | 2026-12-13 | cs.OS | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity
2612.20546 | 2026-12-13 | cs.LG | Fisher-Hessian Based Mixed-Format Quantization
2612.20551 | 2026-12-13 | cs.LG | SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis
2612.20932 | 2026-12-13 | cs.CL | Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap
2612.21021 | 2026-12-13 | cs.LG | State Tracking and Decision Reliability in Small Language Models: Evidence from Multi-Turn Graph Tasks
2612.21080 | 2026-12-13 | cs.AI | Onus: Guilty Until Proven Better - Self-Improving Tool-Using Agents Without Verifiers
2612.21412 | 2026-12-14 | cs.LG | ST-DAG: Verified State-Transition DAG for Efficient Agentic Reinforcement Learning Rollouts
2612.21533 | 2026-12-14 | cs.AI | Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization
2612.21569 | 2026-12-14 | cs.SE | From Tasks to Projects: Long-Horizon Software Engineering Agents
2612.21620 | 2026-12-14 | cs.CL | Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Inference
2612.21689 | 2026-12-14 | cs.DC | Eidolon: Accelerating OS Agent Serving with Speculative Action Execution
2612.21735 | 2026-12-14 | cs.DC | Virtualizing Long-Context KV Caches with Multipole Far-Field Approximations: Zero-Sync GPU-LRU Offloading Beyond VRAM Limits
2612.21750 | 2026-12-14 | cs.CL | CLOVER: Verifying Recursive Self-Improvement in Open-Ended Question Answering
2612.21771 | 2026-12-14 | cs.AI | RSI-Drift: Do Recursively Self-Improving Agents Evolve in the Right Direction When the World Changes?
2612.21828 | 2026-12-14 | cs.LG | Diagonal State Space Models Are Rational Dictionaries: Closed-Form Orthogonalization Removes Kernel-Bank Collapse
2612.21876 | 2026-12-14 | cs.CL | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding
2612.22000 | 2026-12-14 | cs.LG | Rescuing Zero-Gradient Groups in Agent Reinforcement Learning through Execution-Certified Hindsight Relabeling
2612.22031 | 2026-12-14 | cs.SE | Structure-Aware Uncertainty in LLM Code Generation: From Error Prediction to Agentic Routing
2612.22271 | 2026-12-14 | cs.DC | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving
2612.22274 | 2026-12-14 | cs.LG | Tight VC-Dimension Bounds for Delta Linear Attention
2612.22551 | 2026-12-14 | cs.CR | Testing Context Compression for Long AI Agent Runs: An Evidence-Retention Benchmark
2612.22670 | 2026-12-14 | cs.AI | RSI-Audit: Measuring Frontier Agents on Auditing RL Environments for Recursive Self-Improvement
2612.22689 | 2026-12-14 | cs.AI | Evaluating Recursive Self-Improvement for Agent Token Efficiency
2612.22714 | 2026-12-14 | cs.CL | DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving
2612.22849 | 2026-12-14 | cs.SE | Auditing the Winner: An Upper Bound on What Critic Disagreement Adds Beyond the Selector on SWE-Agent Trajectories
2612.22933 | 2026-12-14 | cs.AI | From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo
2612.22935 | 2026-12-14 | cs.AI | BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching
2612.23086 | 2026-12-13 | cs.LG | Can a weight editor still identify its target after quantization?
2612.23090 | 2026-12-14 | cs.CL | PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning
2612.23342 | 2026-12-14 | cs.IR | Count Bytes, Not Vectors: At Equal Storage, Many Low-Bit Vectors Beat Few Full-Precision Ones
2612.23441 | 2026-12-14 | cs.CL | Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards
2612.23467 | 2026-12-14 | cs.AI | FalseLead: Auditing Research Records for Reliable AI Self-Improvement
2612.23532 | 2026-12-15 | cs.DC | CoKV: Accelerating Multi-Agent Serving with KV Page Ownership
2612.23623 | 2026-12-15 | cs.AI | RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement
2612.23699 | 2026-12-15 | cs.LG | Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding
2612.23707 | 2026-12-15 | cs.LG | Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety
2612.23838 | 2026-12-15 | cs.CR | PrivGate: On-Device Disclosure Control against Cumulative Privacy Leakage in LLM Conversations
2612.23876 | 2026-12-15 | cs.LG | Graph-Looped Transformer
2612.23918 | 2026-12-15 | cs.LG | SpeCo: Unifying Draft Model Training for Speculative Decoding
2612.23924 | 2026-12-15 | cs.AI | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding
2612.24005 | 2026-12-15 | cs.LG | CAPE-MoE: Context-Adaptive Pooling of Experts for On-Device Language Models
2612.24012 | 2026-12-15 | cs.AR | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters
2612.24033 | 2026-12-15 | cs.LG | Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry
2612.24159 | 2026-12-15 | cs.LG | The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models
2612.24291 | 2026-12-15 | cs.AI | ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models
2612.24328 | 2026-12-15 | cs.LG | The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning
2612.24385 | 2026-12-15 | cs.LG | SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning
2612.24410 | 2026-12-15 | cs.LG | Orthogonal Looped Transformer
2612.24452 | 2026-12-15 | cs.LG | Coupled Weight Decay Inflates Forgetting in Continual Learning
2612.24497 | 2026-12-15 | cs.LG | HelixLoop: Scaling Looped Transformers with Loop Transition Blocks
2612.24815 | 2026-12-15 | cs.AI | Don't Restart the Loop: Carrying State in Looped Diffusion Language Models
2612.24932 | 2026-12-15 | cs.LG | Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory
2612.24958 | 2026-12-15 | cs.AI | BoRSI: Brain-Oriented Recursive Self-Improvement for Agents
2612.25092 | 2026-12-15 | cs.LG | Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models
2612.25280 | 2026-12-15 | cs.LG | Zero Entropy Speculative Decoding
2612.25282 | 2026-12-15 | cs.AI | RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams
2612.25365 | 2026-12-15 | cs.AR | Exploring Hardware Support for Ternary LLMs in CPUs
2612.25436 | 2026-12-15 | cs.LG | Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents
2612.25563 | 2026-12-15 | cs.LG | Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment
2612.25624 | 2026-12-13 | cs.SE | Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion
2612.25663 | 2026-12-16 | cs.AI | NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses
2612.25687 | 2026-12-16 | cs.CL | Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers
2612.25716 | 2026-12-16 | cs.CL | PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis
2612.25872 | 2026-12-16 | cs.CL | Can Weight-Space Programming Replace GRPO for LLM Post-Training?
2612.25909 | 2026-12-16 | cs.LG | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding
2612.26034 | 2026-12-16 | cs.CL | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference
2612.26065 | 2026-12-16 | cs.CR | Bit-Exact INT8 Requantization with Sparse Corrections
2612.26085 | 2026-12-16 | cs.DC | EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving
2612.26162 | 2026-12-16 | cs.CL | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding
2612.26243 | 2026-12-16 | cs.LG | Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAttention with Zero-Shot 8x Length Extrapolation
2612.26329 | 2026-12-16 | cs.LG | STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning
2612.26350 | 2026-12-16 | cs.LG | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models
2612.26528 | 2026-12-16 | cs.CL | SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models
2612.26601 | 2026-12-16 | cs.CL | Implicit Neural Tokenizers
2612.26609 | 2026-12-16 | cs.DC | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving
2612.26615 | 2026-12-16 | cs.CR | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving
2612.26652 | 2026-12-16 | cs.LG | The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization
2612.26922 | 2026-12-16 | cs.LG | On Second Thought: Refusal Recovery in Looped Language Models
2612.27214 | 2026-12-16 | cs.LG | Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development
2612.27311 | 2026-12-16 | cs.DC | EvoServe: Evolving LLM Inference Serving Systems through Recursive Self-Improvement
2612.27474 | 2026-12-16 | cs.CL | Tool Use and Reasoning are Key to Weight Space Programming with Open-Weight LLMs
2612.27532 | 2026-12-16 | cs.CL | Penro Loop: The Endless Ascent Inside a Finite Context Window
2612.27534 | 2026-12-16 | cs.LG | IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems
2612.27635 | 2026-12-16 | cs.CL | Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance
2612.27765 | 2026-12-17 | cs.LG | Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression
2612.27785 | 2026-12-17 | cs.CR | Your Cache Leaves a Trail: Prompt Leakage through CPU-GPU KV-Cache Management
2612.27951 | 2026-12-17 | cs.CL | What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models
2612.27983 | 2026-12-17 | cs.AI | Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression
2612.28002 | 2026-12-17 | cs.PF | What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU
2612.28037 | 2026-12-17 | cs.LG | How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use
2612.28220 | 2026-12-17 | cs.CL | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models
2612.28238 | 2026-12-17 | cs.CL | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth
2612.28261 | 2026-12-17 | cs.AI | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding
2612.28368 | 2026-12-17 | cs.CL | AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression
2612.28472 | 2026-12-15 | cs.SE | Assayer V2: A Self-Applicable Graph Format for Evolving Multi-Agent Systems
2612.28478 | 2026-12-17 | cs.AI | Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation
2612.28498 | 2026-12-16 | cs.LG | Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data
2612.28503 | 2026-12-17 | cs.CL | On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score
2612.28778 | 2026-12-17 | cs.CR | Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors
2612.28864 | 2026-12-17 | cs.LG | APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR
2612.28906 | 2026-12-17 | cs.LG | How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits
2612.28907 | 2026-12-17 | cs.AI | DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression
2612.29041 | 2026-12-17 | cs.AI | When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving
2612.29078 | 2026-12-17 | cs.AI | How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks
2612.29096 | 2026-12-17 | cs.AI | Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback
2612.29132 | 2026-12-17 | cs.CL | Recurva: Explicit Recursive Self-Improvement via Nested Loops
2612.29156 | 2026-12-17 | cs.LG | Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention
2612.29360 | 2026-12-17 | cs.LG | In-Context Learning as a Rehearsal of Recovery for Depth Pruning
2612.29415 | 2026-12-17 | cs.CL | DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models
2612.29567 | 2026-12-17 | cs.CL | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model
2612.29723 | 2026-12-17 | cs.CR | Measuring and Mitigating Chain-of-Thought Forgery
2612.29747 | 2026-12-17 | cs.AI | Delta Steering: Can RLVR Math Reasoning Transfer Across Models?
2612.29764 | 2026-12-17 | cs.LG | How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving
2612.29854 | 2026-12-18 | cs.AI | No Expert Left Behind: Calibrating MoE Quantization from the Router Itself
2612.29939 | 2026-12-18 | cs.DC | Reducing KV Cache Restoration Stalls in LLM Serving
2612.30126 | 2026-12-18 | cs.DC | SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow
2612.30167 | 2026-12-18 | cs.LG | Not All Attention Weights Interfere Alike: A Role-Aware Analysis of LoRA Merging
2612.30355 | 2026-12-18 | cs.CL | Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging
2612.30417 | 2026-12-18 | cs.CL | DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models
2612.30441 | 2026-12-18 | cs.LG | FALQON-AMP: Noise Injection for Automatic MXFP8/NVFP4 Mixed-Precision in Fused LoRA
2612.30452 | 2026-12-18 | cs.DC | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel
2612.30508 | 2026-12-18 | cs.LG | Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models
2612.30546 | 2026-12-18 | cs.AI | InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning
2612.30693 | 2026-12-18 | cs.LG | Learning Dynamics for Feedback-Aware Recursive Self-Improvement
2612.30830 | 2026-12-18 | cs.AI | Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation
2612.30841 | 2026-12-18 | cs.LG | EmbedKV: Scalable KV Cache Compression via Embedded Transform Coding
2612.30946 | 2026-12-18 | cs.CL | CoTWatch: Activation Oracles as Chain-of-Thought Monitors
2612.31103 | 2026-12-18 | cs.DC | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference
2612.31105 | 2026-12-18 | cs.DC | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving
2612.31107 | 2026-12-18 | cs.AI | SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing
2612.31111 | 2026-12-18 | cs.AI | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding
2612.31557 | 2026-12-18 | cs.LG | What to Protect, and How: A Unified View of Subspace Protection in Parameter-Efficient Adaptation of Language Models
2612.31559 | 2026-12-18 | cs.LG | NG-LoRA: Closed-Form Natural-Gradient Low-Rank Adaptation for Large Language Models
2612.31670 | 2026-12-18 | cs.LG | StaVER: A Probabilistic Formulation for Stable Routing in Mixture-of-Experts
2612.31797 | 2026-12-19 | cs.DC | ORAS: Opportunistic Runahead for Memory-Constrained Agent Serving
2612.31822 | 2026-12-19 | cs.AI | Recursive Self-Deterioration: When Coupled Learning Mechanisms Undermine Self-Improvement
2612.31837 | 2026-12-19 | cs.LG | Lower Bounds on Layerwise Calibration Error in Post-Training Neural-Network Weight Quantization
2612.31839 | 2026-12-19 | cs.DC | Portix: Efficient LLM Inference Rescheduling via Progressive KV Cache Migration
2612.31856 | 2026-12-19 | cs.CR | Loose Bounds Move Bytes: Certifying Quantized KV Cache Reads
2612.31925 | 2026-12-19 | cs.DC | MonoKV: A SuperPOD-Native Unified KVCache Pool for Efficient LLM Serving
2612.32032 | 2026-12-19 | cs.CL | WitnessPlay: Autonomous Counterfactual Discovery Outperforms Frontier Judges in Reasoning RLVR
2612.32088 | 2026-12-19 | cs.AI | Lucky Runs or Real Lessons? Evidence-Gated Memory for Self-Improving Multimodal Agents
2612.32176 | 2026-12-19 | cs.AI | DISA: A Depth-Indexed Safety Audit for Looped Language Models
2612.32217 | 2026-12-19 | cs.AI | MoE-Suika: Reusing Quantized Draft Weights for Lossless MoE Expert Offloading
2612.32221 | 2026-12-19 | cs.CV | MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization
2612.32448 | 2026-12-19 | cs.AI | Reasoning under a cover text: the "last-loop" memory of a looped transformer can make its chain of thought silent about its computation
2612.32455 | 2026-12-19 | cs.CL | MANTA: Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation
2612.32523 | 2026-12-19 | cs.LG | Evaluating the Resilience of Quantized DNN Models under Microscaling Data Formats
2612.32635 | 2026-12-19 | cs.LG | Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding
2612.32638 | 2026-12-19 | cs.CL | Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse
2612.32722 | 2026-12-20 | cs.AI | When Visible Rules Fail: Rule Violations and Safeguards in Self-Evolving Agents
2612.33053 | 2026-12-20 | cs.AI | From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses
2612.33075 | 2026-12-20 | cs.LG | Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization
2612.33182 | 2026-12-20 | cs.LG | From Below Random to Safe RL Rewards: Failure Modes and Calibration Thresholds of Small GRPO Judges
2612.33231 | 2026-12-20 | cs.CL | HALO: Hybrid Attention-Linear Block Diffusion Language Models
2612.33266 | 2026-12-20 | cs.LG | SSP: Self-Speculative Prefill
2612.33353 | 2026-12-20 | cs.CL | Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models
2612.33368 | 2026-12-20 | cs.LG | Trust-Region On-Policy Sparse Optimization for Pruning Reasoning Language Models
2612.33405 | 2026-12-20 | stat.ML | When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers
2612.33476 | 2026-12-20 | cs.LG | FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models
2612.33628 | 2026-12-20 | cs.CL | Keep What Will Be Read, Merge What Does Not Conflict:Learned KV Cache Compression for Streaming Inference
2612.33746 | 2026-12-20 | cs.AI | Recursive Autonomous Science through Self-Improving Agent Harnessing
2612.33774 | 2026-12-21 | cs.DC | Fast and Accurate 2:4 Pruning with Per-Block Column Permutations
2612.34081 | 2026-12-21 | cs.LG | Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models
2612.34295 | 2026-12-21 | cs.AI | Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices
2612.34363 | 2026-12-21 | cs.DC | Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents
2612.34421 | 2026-12-21 | cs.LG | Mix Merge: Improving LLM Pre-Training by Merging Across Data Mixtures
2612.34444 | 2026-12-21 | stat.ML | On the Long-Range Decay of RoPE Inner Products
2612.34486 | 2026-12-21 | cs.CL | Task Identity Lives in a Subspace: Parameter-Free Routing and Geometry-Managed Expert Allocation for Continual Learning of Language Models
2612.34721 | 2026-12-21 | cs.LG | FolioKV: State-Complete Prefix Reuse for Disaggregated Sparse-Attention Serving
2612.34737 | 2026-12-21 | cs.CL | Continual Learning from a Year of News: How Data Exposure Shapes Fact Acquisition and Forgetting in LLMs
2612.34777 | 2026-12-21 | cs.CL | Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps
2612.35041 | 2026-12-21 | cs.AI | Speculative Decoding Already Knows Where Your Model Is Unsure
2612.35114 | 2026-12-21 | cs.AI | CLS-RSI: Complementary Learning Systems for Recursive Self-Improving Agents
2612.35119 | 2026-12-21 | cs.SE | Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers
2612.35155 | 2026-12-21 | cs.AI | The Winner's Curse in Recursive Self-Improvement
2612.35311 | 2026-12-21 | cs.CL | TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level
2612.35527 | 2026-12-21 | cs.CL | StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache
2612.35583 | 2026-12-21 | cs.SE | ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior
2612.35758 | 2026-12-21 | cs.CL | Just-in-Time Speculative Decoding
2612.35846 | 2026-12-21 | cs.DC | H-OPT: Drafting Beyond Verification for Expert Caching in MoE Inference
2612.36051 | 2026-12-22 | cs.LG | End-to-End Scaling Ladders via Item-Response Scaling Laws
2612.36074 | 2026-12-22 | cs.CL | BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache Compression
2612.36106 | 2026-12-22 | cs.AI | DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone
2612.36177 | 2026-12-22 | cs.AI | Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents
2612.36185 | 2026-12-22 | cs.AR | Efficient On-Device Vector Retrieval with Matryoshka Adaptive Dimension
2612.36261 | 2026-12-22 | cs.CL | RLPgR: Reinforcement Learning from Dependency-Aware Progress Rewards
2612.36285 | 2026-12-22 | cs.AI | ADIS-Law: Unified Scaling Laws for Annealing-Phase Domain Injection in Large Language Models
2612.36316 | 2026-12-22 | cs.LG | AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation
2612.36450 | 2026-12-22 | cs.AR | SFFS: Sparse FlashAttention with FP8 Softmax
2612.36549 | 2026-12-22 | cs.CL | CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards
2612.36638 | 2026-12-22 | cs.LG | Learning Layer-Specific Ternary Thresholds via Hypernetwork Meta-Optimization
2612.36815 | 2026-12-22 | cs.DB | Long-Term Memory as a Database Workload: Foundations, Systems, and Research Frontiers
2612.36934 | 2026-12-22 | cs.DC | Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes
2612.37014 | 2026-12-22 | cs.LG | One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement
2612.37069 | 2026-12-22 | cs.DC | Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving
2612.37124 | 2026-12-22 | cs.CL | MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters
2612.37417 | 2026-12-22 | cs.LG | Two-pass Trajectory Calibration for Post-training Quantization
2612.37545 | 2026-12-22 | cs.LG | Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training
2612.37570 | 2026-12-22 | cs.LG | Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning
2612.37709 | 2026-12-22 | cs.LG | FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding
2612.37744 | 2026-12-22 | cs.LG | Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE
2612.37932 | 2026-12-22 | cs.SE | Adaptive Test Selection and Refinement for Reinforcement Learning in Program Repair and Unit Test Generation
2612.37946 | 2026-12-22 | cs.CR | Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems
2612.38017 | 2026-12-22 | cs.AI | Small Language Models as Autonomous Operational Agents
2612.38059 | 2026-12-22 | cs.CR | AgentBridged Sandbox: Multi-Agent Isolation for Secure AI Workflows
2612.38168 | 2026-12-23 | cs.LG | Diversity-Preserving RLVR via Information Projection
2612.38260 | 2026-12-23 | stat.ML | Threshold Kernels: How Discrete Jumps Govern Dense Low-Bit Training
2612.38351 | 2026-12-23 | cs.AI | AdaMem: Adaptive Memory Selection and Ordering for LLM Agents via Reinforcement Learning
2612.38356 | 2026-12-23 | cs.DC | Atrium: Toward Oracle-Level KV Cache Management
2612.38463 | 2026-12-23 | cs.AI | Skill Lock-In: Silent Retirement Failures in Self-Evolving LLM Skill Libraries
2612.38485 | 2026-12-23 | cs.LG | PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters
2612.38535 | 2026-12-23 | cs.LG | ProFiMoE: Promotion-Aware Multi-Fidelity Inference for Mixture-of-Experts Models
2612.38770 | 2026-12-23 | cs.SE | Can Agentic-based Code Generation Convergence serve as a Correctness Signal?
2612.38774 | 2026-12-23 | cs.CL | LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining
2612.38783 | 2026-12-23 | cs.AI | Select Before You Act: Pre-Commitment Guidance for Agentic On-Policy Distillation
2612.38796 | 2026-12-23 | cs.DC | Locating the Errors That Matter in a Quantized KV Cache
2612.38926 | 2026-12-23 | cs.LG | Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Limits of Linear Reconstruction, and Geometry-Aware Approximations
2612.38937 | 2026-12-23 | cs.CL | Beyond Fixed Budgets: Efficient KV Cache Eviction via Adaptive Top-p (ATP)
2612.39043 | 2026-12-23 | cs.LG | SERESA: Selective Recurrence Restriction for State Space Duality Acceleration
2612.39087 | 2026-12-23 | cs.CL | Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding
2612.39298 | 2026-12-23 | cs.IR | Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits
2612.39353 | 2026-12-23 | cs.AI | Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate
2612.39491 | 2026-12-23 | cs.DC | TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving
2612.39507 | 2026-12-23 | cs.AI | The Goodhart mirage: how frontier benchmarks distort rankings and inflate optimization gains
2612.39579 | 2026-12-23 | cs.DC | WicketKV: Coordinating KV Cache I/O and GPU Admission in LLM Serving
2612.39608 | 2026-12-23 | cs.CL | Polyphase Looped Language Models
2612.40067 | 2026-12-23 | cs.LG | Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference
2612.40227 | 2026-12-24 | cs.CL | Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution
2612.40254 | 2026-12-24 | cs.AI | Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding
2612.40371 | 2026-12-24 | cs.CL | Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks
2612.40441 | 2026-12-24 | cs.LG | Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis
2612.40458 | 2026-12-24 | cs.DC | Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed
2612.40477 | 2026-12-24 | cs.AI | KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models
2612.40629 | 2026-12-24 | cs.AI | Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory
2612.40677 | 2026-12-24 | cs.DC | TorchSpec: A Framework for Disaggregated Speculative Decode Training
2612.40738 | 2026-12-24 | cs.LG | MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization
2612.40938 | 2026-12-24 | cs.DB | Improving DiskANN Search Throughput with Residual Quantization, Query-Dependent Entry Points, and Block Reuse
2612.40980 | 2026-12-24 | cs.AI | SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models
2612.41054 | 2026-12-24 | cs.CL | DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing
2612.41143 | 2026-12-24 | cs.LG | Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models
2612.41241 | 2026-12-24 | cs.AI | DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization
2612.41292 | 2026-12-24 | cs.AI | Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents
2612.41482 | 2026-12-24 | cs.AI | ReBound: Readout-Aware Boundary Pruning for Efficient Mamba Prefill
2612.41547 | 2026-12-24 | cs.LG | What Does Straight-Through SGD Converge To? Rounded Activations and Quantized Weights
2612.41691 | 2026-12-25 | cs.LG | Just Look at the Weights: Auditing LoRA Adapters Without Running the Model
2612.41702 | 2026-12-25 | cs.DC | Beyond the PCIe Bottleneck: Attaching a KV Cache Memory Pool to the Scale-Up Fabric
2612.41726 | 2026-12-25 | cs.LG | U-Loop: Rethinking Recurrent Computation in Looped Transformers
2612.41831 | 2026-12-25 | cs.AI | Kanon: Infrastructure-Level Recursive Self-Improvement for LLM Accelerator Kernels
2612.41870 | 2026-12-25 | cs.LG | Where Does the Adapter Go? Disentangling Sub-Step Deletion from Group-Scale Collateral Damage in Quantized LoRA Merging via Subspace-Compensated Folding
2612.41918 | 2026-12-25 | cs.DC | Who Moved My Decode Memory? Recovering Lost KV Cache in Disaggregated LLM Serving
2612.41927 | 2026-12-25 | cs.SE | AutoSE: A Local-First Software Engineering Agent for Small Open-Weight Models
2612.41966 | 2026-12-25 | cs.DC | Minimizing Queueing Externality for Prefill Routing in Disaggregated LLM Serving
2612.41967 | 2026-12-25 | cs.AI | ReFrame: Elastic Expert-KV Memory Sharing for Mixture-of-Experts Serving
2612.41976 | 2026-12-25 | cs.AI | Real-Time Computer Use Agents with Asymmetric Self-Play
2612.41996 | 2026-12-25 | cs.CL | The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers
2612.42271 | 2026-12-25 | cs.CL | Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models
2612.42394 | 2026-12-25 | cs.LG | Bounding Token Divergence to Unlock Stable Reinforcement Learning for Large Language Models
2612.42536 | 2026-12-26 | cs.CL | What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models
2612.42805 | 2026-12-26 | cs.AI | S-GAP: Saliency-Stratified Group Alignment via Permutations for Efficient LLM Prefill with N:M Activation Sparsity
2612.42842 | 2026-12-26 | cs.LG | PinForge-QuasiQuant: GPU-Native DC-Centered Hadamard Lloyd-Max KV-Cache, Live 4K-16K transformers.Cache, and 36/36-Win Vector Compression
2612.42984 | 2026-12-26 | cs.LG | LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation
2612.42997 | 2026-12-26 | cs.LG | HAPC: History-Aware Probe Correction for Query-Agnostic KV Cache Compression
2612.43236 | 2026-12-27 | cs.LG | CAPS: Taming Failure Tails in RLVR Without Rewarding Surrender
2612.43487 | 2026-12-27 | cs.LG | Learning to Correct Attention Output for Key-Value Cache Merging
2612.43564 | 2026-12-27 | cs.CL | FastLoop: Accelerating Inference of Looped Language Models
2612.43628 | 2026-12-27 | cs.CL | Which Memories Should a Dialogue Agent Use? Utility-Based Access to Long-Term Memory
2612.43779 | 2026-12-23 | cs.LG | TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent Language Models
2612.43788 | 2026-12-27 | cs.LG | Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement
2612.43859 | 2026-12-27 | cs.LG | Venice: Universal Spectral Rate-Distortion Quantization Framework for Vector Search
2612.43935 | 2026-12-27 | cs.CL | YuLan-Hybrid: A MoE Language Model with Hybrid Linear and Sparse Attention
2612.43960 | 2026-12-27 | cs.CL | CommunityMix: Pretraining Data Mixture through Metadata Community Detection
2612.43997 | 2026-12-27 | cs.CL | Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone
2612.44169 | 2026-12-28 | cs.LG | Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill
2612.44440 | 2026-12-28 | cs.LG | Gumbo: Gumbel Optimized High-Temperature Speculative Sampling
2612.44503 | 2026-12-28 | cs.LG | A Few Advantage Signs Can Make or Break On-Policy Distillation
2612.44512 | 2026-12-28 | cs.LG | QUESO: Storage-Assisted Quantization Error Compensation for On-Device LLM Inference
2612.44660 | 2026-12-28 | cs.CR | Polyphony: Recursive Self-Improvement for Agent Red-Teaming
2612.44752 | 2026-12-28 | cs.LG | Rubrics as Selectors: Quality-Aware Trajectory Downsampling for Reinforcement Learning with Verifiable Rewards
2612.44757 | 2026-12-28 | cs.DC | Efficient Serving of LLM Agents on MoE Models
2612.44870 | 2026-12-28 | cs.CR | Read-Only Is Not Safe: Isolation Gaps and Specification Laundering at the Multi-Agent Coding Handoff
2612.44913 | 2026-12-28 | cs.LG | KV-Kashin: Codebook-Free Two-Bit KV-Cache Compression
2612.44916 | 2026-12-28 | cs.OS | Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents
2612.45079 | 2026-12-28 | cs.CL | LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader
2612.45137 | 2026-12-28 | cs.DC | Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving
2612.45300 | 2026-12-28 | cs.DC | FastRSI Technical Report: Fast, Non-Intrusive Recursive Self-Improvement on Production Inference Engines
2612.45342 | 2026-12-28 | cs.CL | RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection
2612.45343 | 2026-12-28 | cs.LG | Constant Share: Compute-Optimal Recursive Self-Improvement
2612.45398 | 2026-12-27 | cs.LG | Beyond Warm Starts: When Does Better Discovery Translate into Better Self-Improvement?
2612.45573 | 2026-12-28 | cs.CL | BRACE-KV: Risk-Controlled Budget Selection for KV-Cache Compression
2612.45579 | 2026-12-28 | cs.LG | Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU
2612.45632 | 2026-12-28 | cs.CR | GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions
2612.45860 | 2026-12-29 | cs.CL | Calibrating Long-Range Attention with Semantic Needles for Long-Context Pretraining Data Selection
2612.45911 | 2026-12-29 | cs.AI | Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents
2612.45975 | 2026-12-29 | cs.LG | Train on the Detour: Forward-Efficient Data Selection from Label-Anchored Flows
2612.45988 | 2026-12-29 | cs.LG | LeapStep: Learning to Reduce Recurrent Computation in Looped Transformers
2612.45999 | 2026-12-28 | cs.AI | Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization
2612.46042 | 2026-12-29 | cs.CL | FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding
2612.46053 | 2026-12-29 | cs.AI | Cadence: bounded two-tempo recursive self-improvement in language-model agents
2612.46180 | 2026-12-29 | cs.AI | From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers
2612.46190 | 2026-12-29 | cs.AI | BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention
2612.46239 | 2026-12-29 | cs.DC | Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving
2612.46444 | 2026-12-29 | cs.LG | RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps
2612.46493 | 2026-12-29 | cs.AI | CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models
2612.46503 | 2026-12-29 | cs.AI | When Mismatches Overlap: Concurrent Verification for Speculative Decoding
2612.46551 | 2026-12-29 | cs.LG | SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs
2612.46599 | 2026-12-29 | cs.LG | DStream: Parallel Speculative Decoding with Streaming Target Features
2612.46644 | 2026-12-29 | cs.CV | Draft Sparse Attention for Parallel Speculative Decoding
2612.46785 | 2026-12-29 | cs.AI | REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash
2612.46794 | 2026-12-29 | cs.DC | Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models

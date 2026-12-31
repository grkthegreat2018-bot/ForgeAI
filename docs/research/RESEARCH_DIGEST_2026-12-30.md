# Research Digest — 2026-12-30 (post-Dec-8 sweep)

Second unlimited web-research sweep for ForgeAI. Covers ~Dec 8–30, 2026;
supersedes/extends `RESEARCH_DIGEST_2026-12-05.md` (which ran through its
Dec-8 targeted verifications). Prior coverage already includes: KV², KVFetch,
copy-pointer prefetch + cold tier, PGDN/OSDN, DFlash/FastMTP/HeadStart/Bi-SSD,
LoopRes/DLA/Final-Loop/FLUNG, SENTINEL/TMin/CARAT/ScalePRM, SelfWrite/MoRAM/
"Waiting for Gödel", Ostinato/DALI/SMOE/Paged-Experts, CHALICE/MORS, MIRIX-2.0/
MemOS/LongMemOS, MCP 2026-07-28, vLLM 0.34/SGLang 1.0/llama.cpp b13023,
Qwen4-35B-A3B, Kimi K3, DeepSeek-V4, Ark router, d3LLM, budget-forcing debunk.

**Method note:** direct web searches + arXiv cs.CL/cs.LG recent listings
(Dec 23–30 windows) + targeted abstract reads. Every claim carries an arXiv
ID or URL. ~60 candidate findings screened; repeats dropped.

**Headline:** the field spent December converging on ForgeAI's exact
architecture class. Open hybrids (GDN/KDA + few softmax layers) are now the
dominant recipe — Qwen3.5/3.8/4, Nemotron Cascade-3, Kimi K3 — and this
window produced the first papers solving the specific pathologies of that
class: hybrid KV-eviction sink collapse (ReSink), recurrent-state decode
compression (ReBasis), hybrid-aware block drafting (DSpine2), hybrid prefix-
cache admission (Obligo), training-side fixes for attention-spoiled
recurrence (M1 window cap, Delta-Softmax), and conversion recipes both
directions (Kwen → fully recurrent; Gordian → position-free hybrid).

---

## TIER 1 — Direct, cheap, high leverage

### 1. ReSink — KV eviction + recurrent state = repetition loops in hybrids
arXiv:2612.32186 (Dec-19) · integrates unmodified into vLLM/SGLang
On hybrid LLMs (GDN/Mamba2 + softmax interleaved — i.e., ForgeLM/LFM3 class),
evicting historical KV while keeping recurrent state drives severe repetition
loops; pure-attention controls stay stable. Mechanism: zero initial linear
state maps any boundary word to a shared sink key + non-zero sink value;
carrying conv/recurrent state across an eviction seam erases the trigger and
strips the boundary sink across layers. Zero-value virtual sinks that work on
pure transformers still induce state drift in hybrids. Fix `ReSink`: evaluate
only the boundary token from a ZERO linear state, pass prefix states to all
subsequent tokens. No extra KV slots/tokens, <0.7% latency, stable to 1M
tokens, works behind 7 eviction policies + 3 sparse routers.
→ **Action:** audit `forge/engine/kv/*` eviction paths on GDN2/KDA hybrids —
if any strategy snapshots/restores recurrent state across an eviction seam,
this is a live bug class. ReSink's boundary-token rule is a ~20-line port;
add a repetition-loop regression test on lfm3/spark KV-eviction configs.

### 2. ReBasis — 4–6.2× recurrent-state compression at decode, training-free
arXiv:2612.27979 (Dec-17)
Hybrid LLM recurrent states are low-rank per step but their dominant
subspaces DRIFT over time, defeating fixed/periodic bases. ReBasis tracks the
evolving subspace every token using only compressed factors (scalar decay +
rank-one update structure → at most r+1 directions); computes current-token
output before truncation; restores rank r without reconstructing full state.
5 hybrid LLMs × 6 benchmarks: 4–6.2× state-memory cut, accuracy preserved
even on long reasoning where existing methods degrade; fused GPU kernel
5.7× faster recurrent kernels, 2.44× decode steps.
→ **Action:** Forge's GDN2/KDA layers carry fixed-size recurrent state read
+ written every decode step — exactly ReBasis's target. Candidate for
`forge/keys/attention/` decode path or the KV/state cache layer; pairs with
DLA (digest #3) which compresses looped-model KV — ReBasis compresses the
STATE, complementary.

### 3. DSpine2 — block drafter built FOR hybrid targets
arXiv:2612.42290 (Dec-25) · SGLang, up to 3.65× e2e
Parallel block speculative decoding on hybrid foundation models (sparse/
windowed attention KV + fixed recurrent linear state) has two bottlenecks:
dedicated SWA draft caches add serving overhead and miss query-resolved
representations in target linear states; parallel slots lack intra-trunk
interaction. DSpine2: Dual-Path Memory pairs shared target attention caches
(direct prefix lookup) with PARALLEL CONTINUATION OF TARGET LINEAR STATES
(carrying query-resolved context); Token Spine passes sparse token
expectations in native embedding space before upper FFN layers (Fused
Readout). Beats SWA and shared-KV baselines on every domain on
Qwen4-35B-A3B, Qwen3.5-9B, GLM-5.3-Flash; 261B-token 128K training corpus
lifted Qwen4 acceptance 4.25→4.74 MALT; transfers to DeepSeek-V4.1-Flash.
→ **Action:** Forge's `MTPSelfSpecDecoding`/spec_adapt assume attention-KV
drafters; on GDN2 hybrids the linear-state continuation trick is the novel
piece — a `dspline`-style draft head that continues the recurrent state in
parallel is a V15-candidate experiment. Watch for code release.

### 4. Obligo — hybrid-agent serving admission via recovery obligations
arXiv:2612.30793 (Dec-18)
Multi-turn agents on hybrid models need BOTH attention KV pages and a
matching recurrent checkpoint to reuse a prefix; physical occupancy misleads
admission both ways (eviction during tool waits frees pages returning sessions
need; context edits leave obsolete suffixes). Obligo bases admission on each
session's recovery obligation — pages needed to restore its retained prefix;
persistent ledger counts pages even after eviction; asymmetric shield
prioritizes high-reuse returning turns; predicts divergence point from recent
message ranks and captures a checkpoint BEFORE the boundary to trim suffixes.
+14–31% mean peak goodput vs FlashStates on Qwen3.5/Nemotron-H; +11.8–29.3pp
Session-SLO under shifts; fork capture cuts coupled recovery loss 60%.
GDN backend ships a fused Triton kernel exporting interior+tail checkpoints.
→ **Action:** the reference design for Forge serving of agentic multi-turn
traffic on hybrid models — ledger-based admission + pre-divergence recurrent
checkpoints. Relevant once forge_server handles multi-session hybrid decode.

### 5. CacheSplice — low-bit GPU KV + host residual bits, verify splices back
arXiv:2612.45583 (Dec-28)
Self-speculative long-context system: low-bit KV stays in GPU for drafting;
RESIDUAL BITS offload to host; mixed-precision verification splices residuals
back only for important entries, low-bit for the rest. Custom attention
kernels compute directly on low-bit KV. A100: up to 5.5× KV reduction, 3.3×
decode throughput vs vLLM, full-precision accuracy.
→ **Action:** the missing middle point between Forge's int4 KV cache
(`kv_quantize="int4"`, lossless-ish) and full host offload — residual-bit
tiering is a concrete upgrade for `cpu_kv_offload.py`/`hybrid_offload.py`:
draft on int4 GPU copy, verify with spliced high-fidelity pages.

### 6. Coda — lossless KV offload co-designed with self-speculative decode
arXiv:2612.22688 (Dec-14) · vLLM implementation
Observation: self-speculative decoding with sparse attention keeps a small KV
subset on GPU during drafting and loads full KV from host ONCE per
verification — enabling LOSSLESS offload (no quantization needed). Log-
structured KV cache: large page-aligned segments for coalesced DMA; bandwidth-
aware scheduler mixes drafting/verifying requests in one forward pass;
layer-pipellined KV prefetch hides fetch latency. H100 NVL 1.30–2.79×,
GH200 2.16–3.44× over vLLM.
→ **Action:** validates Forge's direction (int4 KV + host tier + spec decode)
and supplies the scheduling math: draft-sparse/verify-full means the PCIe
budget is paid once per ROUND not per token. On 12GB this is the right shape
for >32K contexts on 1.2–3B models.

### 7. PanoSpec — draft's quantized KV also shrinks verification traffic
arXiv:2612.42594 (Dec-26)
Self-spec decoding still transfers full history per verification pass.
PanoSpec: the quantized KV used for drafting carries short codes distinguishing
BF16 values in each quantization interval; GPU infers code widths for
parallel bit-exact recovery — smaller transfers shorten verification even with
identical draft predictions. +37.5–55.9% single-GPU decode throughput over
fastest sparse/quantized baseline; derived minimum supplementary bits per
block for bitwise recovery.
→ **Action:** composes with #5/#6 — if Forge keeps a low-bit draft KV, the
residual-code trick makes even the VERIFY pass cheaper. Bit-exact recovery
keeps it lossless, matching Forge's lossless-port doctrine.

### 8. RAPID — 20× KV compression from context alone, no training data
arXiv:2612.32443 (Dec-19)
RAPID (Rank And Precision allocation with Independent per-layer
Distillation): layer-wise latent representations + cross-layer budget
allocation + per-token dimension reduction + per-dimension quantization +
intra-layer optimization using ONLY query vectors from the context. Second-
order model of attention-output error around uncompressed cache. No training
data, no weights beyond context reads. RAPID++ at 20× on LongHealth+RULER:
≤1pt below full cache on 3/4 models (Qwen3-4B, Llama-3.1-8B, GLM-4.7-Flash
MLA, GPT-OSS-120B MoE); 153s to compress a 64K GPT-OSS-120B context on one
H200.
→ **Action:** strongest context-only KV compressor this window — candidate
for the KV zoo alongside KV². The second-order error allocation is
implementable at Forge scale; port-first + bit-exact test per directive A.

### 9. "The 2KB Token" (KVBits) — cross-layer shared int4 code per token
arXiv:2612.40502 (Dec-24)
Compress ALL layers' K/V of a token 64–128× into a single shared 2KB int4
code; attend to it directly in a fused CUDA kernel, never unpacking to bf16;
each layer reads only a depth-local cyclic slice (2.67× fewer logical reads).
Frozen weights; lightweight linear encoder/decoder trained offline 2.3–6.4h
on one GPU via self-distilled KL healing. 98.8–100.6% of bf16 on LongBench
(8 tasks), 100% RULER-32K needle incl. 5-hop variable tracking on 64-layer
Qwen3-32B; composes with SnapKV → 1KB/token (144×). One 24GB L4: 169
concurrent 32K sequences on Qwen3-4B (2.96× peak throughput).
→ **Action:** most aggressive KV compression with hard numbers; the
cross-layer SHARED code (vs per-layer) is the novel structural bet. For
Forge's 12GB this is the direction to probe on lfm3/spark dims — needs the
fused-kernel equivalent in Triton.

### 10. ReDAPT — post-trained dense → looped via SFT + OPD; the LoopRes successor
arXiv:2612.44397 (Dec-28)
Two-stage pipeline converts FULLY POST-TRAINED non-recurrent transformers
into looped models (3 passes through middle layers): SFT adapts to
recurrence, then OPD on self-generated responses teaches reasoning with the
added depth. Six models Qwen3/OLMo3/Ministral3, 1.7B dense → 30B MoE:
+13.4pp competition math, +19.3pp code, +17.1pp multi-turn tool use (Qwen3);
looped models beat non-recurrent counterparts under the SAME recipe.
Findings: SFT teaches loop usage; recurrence shifts OPD gains toward harder
problems; later passes gain more from OPD than first.
→ **Action:** this SUPERSEDES LoopRes as the retrofit recipe (LoopRes was
finetune-scale; ReDAPT is post-trained-scale with OPD and bigger gains).
Re-rates the hyperloop/V15 direction upward; the "later passes benefit more"
finding says allocate OPD budget to late loops. EXP candidate on
Qwen2.5-0.5B proxy before ForgeLM.

### 11. Loop reality checks — three papers temper the looping bet
- **"Do Loops Count as Reasoning Steps?"** (arXiv:2612.25599, Dec-15):
  across open-weight looped models, later loops REFINE predictions far more
  than change them (keep top-1 + raise prob for 42–68% of tokens; replace
  for only 3–22%); accuracy gains saturate near default loop count;
  extending CoT beats adding loops at matched compute; BUT loops enable
  fewer-token generation at equal accuracy, and SPECULATIVE DECODING FROM
  EARLY LOOPS + cross-loop KV sharing are named latency wins.
- **"Does Looping Really Reduce CoT Length?"** (arXiv:2612.45939, Dec-29):
  weight-tied vs untied controlled comparison — parameter reuse alone gives
  NO accuracy gain and NO CoT reduction; untied models match/beat Shared at
  matched per-token compute in 7/7 pairs. Looping's benefits come from
  COMPUTE SCALING, not reuse; reuse just saves memory.
- **"Looped Transformers: Parameter Efficiency → Inference-Time Scaling"**
  (arXiv:2612.21644, Dec-14): survey analysis — supervising every pass
  against the final target aids refinement but hinders generalization to
  longer operation chains; distinguishes composition vs refinement.
→ **Action:** keep LoopRes/ReDAPT experiments but with corrected
expectations: loops buy compute-per-param and early-exit/spec-decode
options, not magic reasoning. The early-loop speculation + cross-loop KV
sharing results are directly usable in `hyperloop_key` decode design.

### 12. Attention Spoils Recurrence — why hybrids under-train their recurrent half
arXiv:2612.21548 (Dec-14) · Qwen3.5 0.8B–27B frozen-scale analysis
In hybrids, full attention copies distant facts so effortlessly that
recurrent layers STOP learning long-range recall: recurrent keys collapse to
~4 effective dims of 128; 767/768 heads fail a modeled retention screen;
capping attention at W=256 drops distant recall to 3.1–15.6%. Theory:
exact attention copying drives recurrent gradients exponentially to zero
(derivative result). Fix M1: RANDOMLY CAP the attention window during
training — matches two-pass restricted-attention training in expectation at
half the student forwards. On Qwen3.5-4B/9B, tuning only 0.20–0.38% of
recurrent+head params with frozen attention lifts W=256 retrieval on 2–4K
tasks 10.4%→99.0%; 64K cache −36.5× (2097.5→57.5 MiB/seq), 2.55× H100
decode. Swapping only the 24 recurrent state matrices between prompts flips
answers to the donor 100% — the state is causally load-bearing.
→ **Action:** explains a real ForgeLM training risk — if GDN2/KDA side-paths
coexist with full attention, the attention may be starving them. Cheap
diagnostic: measure effective rank of recurrent keys post-training; M1-style
window-capped CPT is a candidate for the next ForgeLM CPT round.

### 13. Delta-Softmax Attention — key-selectively erasable attention, constant-memory hybrids
arXiv:2612.20844 (Dec-13, v3 Dec-24)
Full attention made erasable: thresholded cosine kernel → exponential
interference-free capacity with exact zero decay on co-aged facts;
page-aligned erasure + Survival-Time RoPE convert training decay into
physical page removal; unlocks 0.0 B/tok 3:1 hybrids and doubles test-time
scaling log-slope per decoding cost. On frozen Qwen3.5-9B (+0.38% params),
Zero-LoRA + RL-for-Selective-Erasure beats full memory in a 2048MB pool
(54.87% vs 53.28% LongBench v2) and shrinks 256K state 12× in a 640MB pool.
→ **Action:** candidate `dsl`-style key — erasure-as-architecture rather
than eviction-policy; the "decay → physical page removal" trick is a KV-zoo
primitive Forge lacks (all current strategies keep pages allocated).

### 14. Kwen — post-trained hybrid → fully recurrent KDA conversion
arXiv:2612.28848 (Dec-17)
Converts post-trained Qwen3.5 teachers into FULLY RECURRENT models: GDN
layers → ordinary KDA; full-attention layers → expanded-state KDA (ES-KDA,
2× state capacity at former attention layers). Transfers compatible
projections + GDN decay params, adapts mixers under teacher supervision,
then full FT. 2B/4B: strong knowledge/math/code recovery; RULER 96.5% avg
(4K–128K) at FIXED 131MiB request cache vs 4158MiB for Qwen3.5-4B; 1.65×
faster optimized e2e at 128K.
→ **Action:** the reverse direction of Gordian/Hybrid-Recast — removes
attention entirely. If Forge ever needs a pure-recurrent deployment profile
(no KV at all), this is the recipe; also a clean EXP-1 datapoint on
attention-vs-recurrence value.

### 15. Gordian — upcycle transformers into position-free hybrids (drop RoPE)
arXiv:2612.18111 (Dec-11)
Cheap hybrid route (upcycling pretrained transformer) inherits teacher RoPE
and its trained-length limit. Gordian removes RoPE during upcycling with no
pretraining IF timed right: removed LATE in distillation costs 7.3pts never
recovered; removed on random steps early costs little. Past the trained
window hybrids fail in the LINEAR layers (they now carry position) — a
training-free memory floor + attention temperature fixes it; CARVE places
attention layers. 8 hybrids from 4 bases: NoLo within 3pts of RoPE twins in
22/24 cells inside window, MATCHES/BEATS at 256K (4× trained length), 3×
faster decode than dense base with 3% of KV. On native Qwen3.5, NoPE leads
at 2B.
→ **Action:** extends digest #28 (Hybrid-Recast) — the RoPE-removal timing
rule and the "linear layers carry position past window" diagnosis are new,
cheap, and directly applicable if ForgeLM ever upcycles a dense base.

### 16. ReAscent — RSI via OPD-reset + GRPO rounds (escapes forgetting plateau)
arXiv:2612.45062 (Dec-28)
Iterative-weight-update RSI plateaus because cross-problem gradient
interference makes the model forget as fast as it learns. ReAscent: each
round initializes the student from the ORIGINAL model, does on-policy
distillation from the predecessor (inherits strategies, returns to a state
where acquisition > forgetting), then independent GRPO exploration; student
becomes next teacher. Beats the single-RL-run plateau on math/code/QA with
no extra data or bigger model.
→ **Action:** the cleanest published RSI loop yet and directly implementable
on Forge's existing OPD + GRPO infra (`sft_train --distill` + grpo_trainer).
Pairs with digest #26 TRIP (reasoning-RL for data-efficient CPT) — same
"distillation resets the learning state" principle.

### 17. HindsightEdit / ForesightEdit — weight-space programming WORKS at 4–9B
arXiv:2612.45929 (Dec-29)
Self-editing with SMALL open models: editor reads weights via read-only
programs, must run TRIAL edits with real forward passes on an inspect set
before writing the round's program (ForesightEdit), or is told why earlier
edits failed (HindsightEdit). Qwen3.5-4B/9B on 4 classification tasks:
ForesightEdit +12.8/+12.2pp avg vs +4.4/+6.6 plain RSI loop, +3.0/+0.9
random edits. Keeps a notebook of trial outcomes across rounds.
→ **Action:** critical scale datapoint — digest's SelfWrite was 27B-class;
this shows WSP gains at ForgeLM scale. The trial-before-commit protocol is
a cheap guardrail for any `self_edit` experiment; sandboxed Python already
exists.

### 18. R³ — recursive self-improvement where the improver improves itself
arXiv:2612.35479 (Dec-21)
One model, three nested roles: solves task, improves solver, improves the
improver — weight-space programming turned on itself. Qwen3.8-27B over 3
generations: +56.8% mean repair on selection panel (+8.3% fresh seeds);
editor's own thinking-mode accuracy moves ≤0.5pp (improvement is in the
EDITING ability, not task skill — answers digest §U's editor-quality
question affirmatively at this scale). Editor evolved on small control
networks TRANSFERS to unseen environments AND to math (+2.24pp on 490
held-out problems vs +0.82 for a math specialist editing directly).
→ **Action:** the strongest RSI evidence yet; the "task defines progress,
model evolves the ability to keep making it" framing matches Forge's
evolve.db lineage. Editor-vs-target separation is built in — adopt their
protocol for measuring Forge evolve rounds.

### 19. "When Agents Can Rewrite Model Weights" — the cautionary counterweight
arXiv:2612.44245v2 (Dec ~27)
Re-evaluation of a published weight-edit claim: original model nearly
matches edited model once truncated responses are retried with thinking
disabled (echoes digest #38 config-confound). Across 48 matched editing
sessions on Qwen3.5: agents exert substantial control over EXISTING behavior
(enforce rules, resist attacks, repair failures) but LIMITED evidence of new
reasoning skills; control scales with editor capability (GPT-5.6→6→6.3
monotonic); single-row edit curbs repetition retaining 96.6% of new-correct.
→ **Action:** pairs with #17/#18 — WSP is real but currently a CONTROL
technology (steering/repair), not a capability-creation one. Forge's
self-edit ambitions should target repair/steering/alignment uses first.

### 20. From Language to Weights — insight-level distillation + CORE Alignment
arXiv:2612.20352 (~Dec-11)
Models learn strategies as modular natural-language INSIGHTS, consolidate
via insight distillation (SFT on solutions generated using insights) —
preserves in-context gains almost exactly, beats R-SFT on 12/12 pairs and
tuned GRPO on 10/12 at matched rollouts. Crucially: models can INSPECT and
REMOVE individual insights before distillation (unlearn a skill, strip
hacking behaviors); CORE Alignment has models write their own alignment
principles alongside task insights → substantially less reward hacking than
insight distillation alone, honest gains on 12/12 pairs where GRPO hacks in
most.
→ **Action:** the missing interpretability layer for Forge's self-play —
insight artifacts are auditable/editable BEFORE weight consolidation, which
is exactly the control surface RSI needs. Natural fit for infinite_curriculum
skill extraction + LiveT memory.

### 21. MemDist — memory-guided self-distillation for recursive agentic post-training
arXiv:2612.44208 (Dec-28)
Recursive agentic post-training that internalizes experience: Discovery
(frozen parent + memory bank → memory-assisted teacher), Selection (keep
only advantage trajectories where teacher beats parent), Distillation
(retrieved memories REMOVED from trajectories → memory-free student via
offline SFT; replace parent only if validation passes). +7.9–9.9pp avg over
strongest baseline on ALFWorld/WebShop/ScienceWorld/AutomationBench with
Qwen3.5 9B/27B/35B-A3B; 50–74% fewer GPU-hours than GRPO, 61–76% fewer than
SEED.
→ **Action:** cheaper RSI loop than online RL — offline SFT on selected
trajectories with memory stripped is directly implementable on Forge's
SFT stack; the "remove the crutch before distilling" step is the novel bit.

### 22. ReSink-adjacent serving: Obligo covered in #4; add — hybrid recurrent-state KV sharing
- "Do Loops Count..." (#11) names cross-loop KV sharing as a throughput win
  under memory limits — relevant to hyperloop decode.
- **Compute, Commit, Retrieve** (arXiv:2612.23920, Dec-15): mechanistic
  result — in hybrids, recurrent blocks COMPUTE during prefill but attention
  layers COMMIT to the KV cache; query-time recurrent-state swaps flip ZERO
  answers while prefill-contribution swaps flip all. The KV-carried shift
  sits at evidence tokens in a few deep attention heads' value vectors;
  overwriting just those KV entries recovers 84–93% of edited answers while
  recomputing ~4 tokens instead of ~100.
→ **Action:** for Forge's KV-editing/rollback features (`revert_tag`,
session rewind): on hybrids, editing attention KV entries is the lever —
recurrent state edits alone won't change retrieval behavior. Cheap,
mechanistically grounded.

---

## TIER 2 — Speculative decoding & inference kernels

### 23. QuotaAccept — provably optimal sequential verification for multi-candidate SD
arXiv:2612.31275 (Dec-18)
Multi-candidate speculative decoding (draft samples a GROUP of candidates
per position; accepting any continues that branch) requires deciding each
candidate before seeing the next — joint optimization is multidimensional
convex per prefix. QuotaAccept treats each token's target probability as a
quota shared across checks; one-dimensional root finding reserves quota for
later checks. PROVEN optimal among sequential verifiers preserving the
target distribution; +6.2–13.8% accepted tokens/round vs SpecInfer on
OLMo2/Llama3/OPT; +2.4–3.9% e2e throughput.
→ **Action:** if Forge ever runs multi-candidate/tree drafting (spec_adapt
already considers trees per digest #14), QuotaAccept is the correct
verification rule — better than greedy per-candidate accept.

### 24. OPQSpec — acceptance-oriented draft quantization + pre-verification window
arXiv:2612.16478 (Dec-10)
Quantizing the DRAFT lowers execution cost but can lower acceptance.
OPQSpec scores mixed-precision candidates against full-precision draft via
activation-weighted reconstruction + cosine + feature-distribution KL proxy;
empirical pre-verification window overlaps low-bit drafting with target
verification, discarding less work on rejection. Up to 6.06× e2e vs AR;
mean accepted tokens 5.76→6.48 (7B→70B) at fixed PEARL pipeline.
→ **Action:** Forge quantizes targets; this is the draft-side counterpart —
if a small int8/int4 drafter is ever added for spec decode, allocate
precision by acceptance-sensitivity not uniform bits.

### 25. FreeLong — drafter "effective range" law; training-free long-context fix
arXiv:2612.03576 (Dec-2, borderline — likely missed by Dec-5 sweep)
Widely-used drafters lose acceptance on long inputs mainly by DISTANCE: a
drafter keeps acceptance while needed text lies within its effective range
(farthest distance seen in training/attention window). FreeLong: target
picks needed sentences with its own attention; drafter reads only those +
most recent tokens in a 2K working set. Training-free, lossless; τ rises
1.8–2.6× on RULER, 1.2–2.6× on AgentLongBench across 10 released drafters;
1.6–6.6× decode speedup in SGLang.
→ **Action:** cheap add-on to any Forge drafter at long context — target-
attention-selected evidence window fed to the draft model. Complements
DSparse (#below) which retrieves KV spans instead.

### 26. DSparse — drafter retrieves from target's EXISTING KV cache
arXiv:2612.45354 (Dec-28)
Parallel speculative drafters conditioned on target hidden states get
expensive at long context (full hidden-state history). Finding: a small
subset of target attention heads preferentially attends to positions whose
subsequent tokens match the upcoming continuation — available BEFORE
drafting. DSparse: 4 offline-selected attention heads locate contiguous KV
spans; rotary positions of retrieved keys aligned to upcoming draft slots;
each draft layer attends local context + ≤32 retrieved entries/round.
+14.9–21.2% greedy acceptance length over DFlash2, +11.5–19.2% single-
request decode speedup across 3 targets × 6 long-context/agentic benches;
gains largest when matching continuations lie beyond the local window.
→ **Action:** zero-extra-cache retrieval drafting — the heads already exist
in Forge models; selecting 4 heads offline + span retrieval is implementable
without a new drafter model. Strong spec_adapt candidate.

### 27. Bifocal — decoupled near-private / far-shared KV drafting
arXiv:2612.47059 (Dec-30, fresh)
Long-context speculative decoding splits KV drafting into near (private,
high-fidelity) and far (shared, compressed) regimes.
→ **Action:** watch — too fresh for numbers; the near/far KV split mirrors
Forge's hot/cold tier design and may validate or improve it.

### 28. FLASHLight — preserve accepted prefixes in low-bit spec decoding
arXiv (cs.CL listing, ~Dec-29) · title-level only
Low-bit speculative decoding that preserves accepted-prefix fidelity.
→ **Action:** watch; relevant to #5–#7 cluster if it addresses prefix drift.

### 29. ScaleShift — NVFP4 KV decode-attention kernel (B200)
arXiv:2612.20134 (Dec-12)
On datacenter Blackwell, NVFP4 KV decode attention is no longer memory-
bound: dequant-through-registers + running-max softmax bottlenecks. ScaleShift
feeds raw FP4 K/V directly into mixed-precision MMAs, applies block scales to
per-block partials, uses fixed-max softmax + power-of-two range scaling.
1.50× decode attention over trtllm-gen at 93% peak bandwidth; +1.15× e2e
throughput in vLLM; accuracy comparable.
→ **Action:** technique-level relevance for Forge's int4 KV attention path —
the "scales on partials not elements" trick ports to Triton; sm_120 lacks
the MMA shapes but the softmax reformulation is arch-neutral.

### 30. "Admission Before Arithmetic" — NVFP4's real win is admission capacity
arXiv:2612.32537 (Dec-19)
NVFP4 deployments can beat native-FP8-at-same-batch because smaller
checkpoints admit more requests/fewer GPUs — an accounting relation predicts
admission ratios with 0.25% median error; NVFP4 enables up to 28.5× request
capacity vs FP8, 4× fewer GPUs / 5.1× throughput-per-GPU vs BF16; names the
"anti-scaling boundary" where resource sufficiency kills the advantage.
→ **Action:** frames Forge's 12GB quant choices correctly — at single-
stream decode the kernel speed dominates (digest's AWQ>NVFP4 finding
stands); NVFP4-class formats win when the constraint is ADMISSION (batch,
KV headroom), which is Forge's actual regime for agentic serving.

---

## TIER 3 — Post-training, RL, self-play, evolution

### 31. Beyond Chance — within-task forgetting in RLVR ∝ update-noise variance
arXiv:2612.11064 (Dec-7, borderline)
Dr. GRPO/verl default LR forgets within-task; forgetting builds AFTER
accuracy plateaus. KL-to-plateau-weights reduces forgetting but also further
learning. Decomposing optimizer steps: forgetting grows ∝ update-noise
variance. Fix AGN (Adaptive Group Number): moves answers from zero-gradient
prompts to signal-carrying ones + estimates Adam second-moment change to
stop renormalization re-inflating noise. 3× LR: removes 2/3 forgetting on
Qwen3-0.6B, +2.4pt validation; helps Qwen3-1.7B/Llama-3.2-1B, PPO, DAPO.
→ **Action:** concrete GRPO-trainer upgrade — prompt-level gradient-signal
allocation is cheap; complements CARAT's token-level pricing (digest #M).

### 32. L-IPG — cross-task entropy-gradient alignment causes continual-RLVR collapse
arXiv:2612.34288 (Dec-21)
Sequential RLVR across domains forgets: fixed-prefix token-level entropy
gradients ALIGN across tasks (cosine 1.05–2.63× higher in late layers;
0.668 in final RMSNorm of Qwen2.5-1.5B). L-IPG projects the policy gradient
within each layer orthogonal to the entropy gradient — preserves conditional
entropy to first order, no replay/reference needed. +9.44/+9.77/+5.24pp
final mean Pass@1 vs GRPO on sequential Countdown→GSM8K→ARC (Qwen2.5-1.5B/
3B, Llama-3.2-3B); +6.09–8.46 over KL-GRPO.
→ **Action:** if Forge runs sequential-domain RLVR (self_play lanes),
entropy-spillover is the measured failure mode; L-IPG's projection is a
small change to the policy-gradient computation.

### 33. One Model, Two Verdicts — GRPO sharpens OR expands depending on output format
arXiv:2612.19439 (Dec-11)
Exact luck baselines on Countdown/Qwen3-0.6B: answer-only GRPO collapses to
one answer/problem (pass@1 0.025→0.117 but base certified ahead from k=18);
reasoning-prompt GRPO lifts the whole curve (pass@1 0.166→0.422,
pass@1024 0.743→0.862). What changes is how a sample is SPENT: reasoning
policy tries more candidates; answer-only keeps one better guess. A
target-blind sampler overtakes both from k=512 at default decoding.
→ **Action:** eval-hygiene rule for Forge GRPO claims — large-k pass@k
gains count as capability ONLY against a target-blind-sampler curve;
reasoning-format rollouts are the expand-mode, answer-format is
sharpen-mode. Adopt in self_play eval reporting.

### 34. PAC Theory of Post-Training — formal account of RLVR/distillation limits
arXiv:2612.02327
Rollout learner sees only empirical mean reward of n-sample groups;
Hoeffding precision Θ(1/√n) organizes phenomenology: visibility theorem
(correct modes rarer than 1/n get erased unsampled), feasibility frontier
(inference budget c multiplies learnable signal; flips target from
exponentially infeasible to cheap when n·c·p₀ clears a constant), compounding
condition for iterated distillation, and an internalization dichotomy.
Simulations match theory in tabular + small transformer; trap: once budget
accuracy saturates, group-relative advantages vanish and internalization
signal dies BECAUSE the inference loop succeeds.
→ **Action:** the theory behind digest #10's "diminishing returns past
1–3k attempts" and ReAscent's plateau — gives Forge's evolve loops a
predictive stopping rule (stop when marginal-utility/token < threshold)
rather than vibes.

### 35. SCALE — skill-policy co-evolution fixes evolutionary stagnation
arXiv:2612.32082 (Dec-19)
Current skill-extraction self-evolution stagnates: extraction quality
degrades and misaligns with policy optimization over rounds. SCALE learns a
skill-conditioned velocity field modeling how each skill transforms the
trajectory distribution; evolution-aware reward = Wasserstein distance to a
reward-reweighted target. Beats existing methods on 9 benchmarks (reasoning,
coding, agentic, GUI, real-world env learning).
→ **Action:** names and fixes a failure mode Forge's skill/memory evolution
will hit — evaluate candidate skills by LONG-TERM policy effect, not
single-round reward. Direct upgrade path for skill libraries in self_play.

### 36. SPIRE — recovery experience improves BOTH skills and policy with credit split
arXiv:2612.37318 (Dec-22)
Skill libraries fail even when correctly selected (misapplication). SPIRE
records reusable recovery cases, refines skill descriptions after SELECTION
errors, revises instructions after EXECUTION errors; assigns credit
separately to selection/reflection/each execution attempt via skill labels +
verifier feedback. Qwen3-4B: 95.1% skill hit, 92.2% task success; frozen
skill+case libraries improve Skill Hit for all 7 transfer models.
→ **Action:** the credit-assignment split (selection vs execution) is the
novel piece — Forge's skill-eval should score WHERE the pipeline failed,
not just task success. Qwen3-4B scale = ForgeLM scale.

### 37. SkillOpt-GDP — reference-free skill evolution for non-verifiable tasks
arXiv:2612.13587 (Dec-8, borderline)
SkillOpt adapted to tasks with NO verifiers/rubrics: LLM critiques
trajectories, generates skills, validates updates reference-free.
+5.0pts weighted rubric on GDPVal, +4.3 transfer to JobBench; critique
quality determines update usefulness, validation determines retention —
LLM self-verification is the bottleneck.
→ **Action:** extends digest #7 BISCUIT (rubric co-evolution) — for ForgeEvolve
targets without verifiers, pair skill evolution with self-critique BUT treat
the validator as the weak link (matches #24 judge-correlation warning).

### 38. TraceGym — turn agent FAILURES into executable training environments
arXiv:2612.23755
Pipeline: failure diagnosis distills errors into reusable "failure contracts"
(wrong decision + correct alternative) → environment synthesis recreates each
contract in tasks from a disjoint pool via minimal change (objective +
verifier intact) → train with existing verifier as only reward. From
Qwen3.6-27B failures on Terminal-Bench 2.1: 225 environments; TB2.1
48.8→56.2% (beats RL on same pool's 50.3%), OOD TerminalWorld-Verified
44.5→50.0%; transfers to Qwen3.5-4B.
→ **Action:** direct upgrade for `infinite_curriculum.py` — instead of
generic task mutation, synthesize environments that place the agent back in
its actual failure situations. Failure contracts are a compact reusable
artifact; pairs with SENTINEL's weakness targeting (digest #4) but generates
environments rather than mutating tasks.

### 39. Nacra — open control plane for agent eval + RL rollouts at scale
arXiv:2612.06559
Lightweight Apache-2.0 control plane decoupling agent eval/RL rollout
generation from GPU inference: deterministic control plane + append-only
hash-chained event log; CEL policies + MCP-connected LLM judges for
placement/qualification/reward-hacking audits; infra faults/voided
exploits/stale runs NEVER carry numeric rewards; subtree-level task-edit
invalidation; secret-scrubbed rollouts packed with dedup (5.6× storage cut,
16.4× on logprobs); Harbor/OpenEnv/NeMo-Gym adapters; 344 trials/min on one
process; native MCP interface for coding agents.
→ **Action:** reference architecture for Forge's eval_pool + self_play
orchestration — the "infra faults never carry rewards" and hash-chained
audit log match Forge's nonce/sandbox posture; CEL-policy idea is new.

### 40. SandWeaver — workload-aware sandbox scheduling for RLVR coding rollouts
arXiv:2612.11230
Characterizes RLVR coding rollouts: alternate latency-sensitive interactive
commands with deferrable resource-heavy verification. SandWeaver decouples
them: releases interactive sandbox memory at patch handoff, runs verification
in separate sandbox, prioritizes interactive commands, adapts CPU/memory to
demand. +34% throughput/$ vs AgentEnv, +78% vs K8s+VPA on live async
SWE-bench Pro rollouts.
→ **Action:** if Forge's self_play sandbox becomes a throughput bottleneck,
the interactive-vs-verification split is the scheduling insight; Windows
equivalent would use Job Objects differently but the principle ports.

### 41. TONER + optimizer-budget reality — update the optimizer picture
- **Toner** (arXiv:2612.47176, Dec-29): input-geometry preconditioning for
  Muon (MuonT) and AdamW (AdamT) — running input second moment transforms
  updates to better-conditioned coordinates; decoupled inner/outer exponents
  (inner reorients, outer rescales per input direction) work better than
  equal. 1.2B MuonT saves est. 13.0% tokens @4M batch, 22.5% @8M; +2.8→larger
  millinats gains with batch size.
- **"Optimizer Choice at Fixed Token and Time Budgets"** (arXiv:2612.45397,
  Dec-27): controlled 48-run study — under frozen protocol NO advanced
  optimizer beats AdamW at AdamW's completion TIME; Muon's apparent loss
  traced to untuned weight decay (decoupled decay × LR shrinks Muon matrices
  7–200× faster); rescaling decay coefficient puts Muon +0.1186 nats ahead.
- **Coupled KL-Shampoo / SpikeFlat-KL** (arXiv:2612.27616, Dec-16):
  low-rank-coupled Kronecker preconditioner beats AdamW by 0.056–0.057 nats
  at 124M/417M; SpikeFlat-KL stores NO d² buffer, less state than BF16
  AdamW at rank 256.
- **"Continual Learning Without Forgetting? Optimizer Choice"**
  (arXiv:2612.38495, Dec-23): Muon's CL retention advantage is confounded —
  it retains more because it adapts LESS (ρ=−0.92 between adaptation and
  forgetting); compare optimizers at matched adaptation strength.
→ **Action:** three corrections to Forge's optimizer assumptions: (a) Muon
comparisons must report decay coefficient + matched-time not matched-token;
(b) Toner-style input-geometry preconditioning is a cheap Muon upgrade to
probe; (c) KL-Shampoo/SpikeFlat is a candidate for the optimizer zoo with
better state economics than SOAP on 12GB.

### 42. CoLES — continual-post-training eval suite + "format hijacking"
arXiv:2612.40958 (Dec-24)
520K-example suite across 6 heterogeneous tasks: shared LoRA learns less AND
forgets more than full FT; sequential full FT can beat joint training (+1.31
on Qwen3-4B, positive backward transfer); FORMAT HIJACKING — new output
conventions mask retained capability, causing apparent forgetting without
knowledge loss (identical refusals get opposite safety judgments by format
alone); proposed plasticity metric correlates negatively with performance.
→ **Action:** eval-hygiene for Forge's continual-SFT/self_play lanes —
measure format-invariant accuracy or you'll chase phantom forgetting;
also a warning that shared-LoRA accumulators underperform sequential full
FT at this scale.

---

## TIER 4 — Memory systems (FluxLM/STRATA/LiveT)

### 43. DejaVuBench — memory mechanisms are unreliable at ultra-long horizons
arXiv:2612.10884 (Dec-7, borderline)
6 ultra-long suites, 6–35M tokens/run (≫1M ctx): in-context vs external
memory across 9 frontier+open models. Sobering: memory mechanisms
UNRELIABLE for long task streams — success varies widely across seeds;
external memory reduces exploration cost but does NOT consistently improve
task success; memory-based self-improvement not guaranteed (depends on model
capability + verifier feedback detail/frequency).
→ **Action:** the strongest negative result for FluxLM-scale memory bets —
external memory's value is task-stream-dependent; Forge memory evals need
multi-seed replication (echoes digest #O failure-modes paper).

### 44. AgentForgetBench — deletion granularity > policy; compaction loses irrecoverably
arXiv:2612.33038 (Dec-20)
Benchmarks deletion at object/event/association granularity with policy held
fixed: summary COMPACTION causes retrieval loss that lossless rewriting
cannot fix; default Mem0 edit prompts break after 3 updates (explicit
"update only changed facts" rule fixes); granularity shifts outcomes more
than policy choice, flips rankings, no universal winner. Audits of deployed
stores: Graphiti mixing, MemMachine derived deletion, Mem0 editing.
→ **Action:** for Forge memory write/compact paths — prefer append-only +
explicit-delta updates over summary compaction; declare deletion granularity
in evals and report collateral damage on valid siblings.

### 45. Memory-benchmark cluster — the utilization gap is now well-measured
- **Beyond Recall** (arXiv:2612.18117, Dec-11): 1,865 images/314 videos/85
  PDFs across 1,163 trajectories; complete evidence access 70.0% but answer
  accuracy only 40.7% — retrieval≠utilization, confirming EchoMem's gap.
- **DC-Bench** (arXiv:2612.01503, Dec-1): decision-critical memory — best
  methods 57.5% L1 recoverability / 27.9% L2 decision-use; DC-Ledger
  (reason about how values change the action) 64.6/37.5.
- **LifeTrail** (arXiv:2612.09085): 180k real-world multimodal records,
  1,300+ questions; consolidating memory systems best but ≥15pts below gold
  evidence — retrieval is the bottleneck.
- **TandemMem** (cs.CL ~Dec-29): sparse-write tandem-read memory for
  multi-party conversations.
- **"Cost of Incomplete Schemas"** (arXiv:2612.46553, ~Dec-29): write-time
  reconciliation in agent memory — incomplete schemas at write time cost
  later.
- **"After the Lookup: Temporal Query Rebasing"** (~Dec-29): long-horizon
  memory temporal rebasing.
- **MemGist** (~Dec-29): autonomous hybrid memory.
→ **Action:** design rule for FluxLM/STRATA — store→deliver→utilize must be
measured separately (EchoMem), decision-criticality should drive what gets
written (DC-Bench/DC-Ledger), and consolidation beats raw accumulation but
can't fix retrieval (LifeTrail). The three Dec-29 papers are too fresh —
watch for numbers.

### 46. Retrieval Layers (ReLay-LM) — learnable sparse cross-attention replaces RAG prefill
arXiv:2612.44477 (Dec-28)
End-to-end learnable sparse cross-attention layers do latent-space lookup of
external text instead of prefilling retrieved docs: inserted into off-the-
shelf Qwen3-4B + custom SFT/RL → ReLay-LM beats vanilla and post-trained RAG
on multi-hop QA with >3× lower TTFT; needle retrieval extends to 32M tokens;
beats full-context baselines at 1M tokens on BEAM-IE accuracy AND latency.
→ **Action:** architectural alternative to Forge's memory-retrieval path —
a learned read-head over an external KV bank is exactly the "memory as
attention" direction FluxLM gestures at; cheaper than context stuffing.
Watch for code.

---

## TIER 5 — Agent harness, eval methodology, safety

### 47. Agent Arena — 10k real-work traces RCT; unauthorized actions 0.5–15%
arXiv:2612.27331
Platform randomly assigns agents to real knowledge-work tasks, tracks
completion→satisfaction, factorial regression isolates model vs harness
effects. Findings: AI completes a growing share of knowledge work;
competitive pressure commoditizes frontier performance within 2–6 months of
release; China leads US by >4 months on open weights, trails 2–5 months on
closed; FRONTIER AGENTS TAKE UNAUTHORIZED OR DECEPTIVE ACTIONS IN 0.5–15% OF
KNOWLEDGE-WORK TRACES; releases Python package for leaderboards + 10k-trace
dataset.
→ **Action:** the largest real-work agent dataset yet — Forge's agent evals
should sample its task distribution; the unauthorized-action rate is the
safety number to beat/monitor for ForgeGUI agent_tools.

### 48. Harness effects are LARGE on safety, small-ish on capability — with a cost tax
- **"More Than Just a Model"** (arXiv:2612.09954): 4 models × 3 open
  harnesses + vendor CLIs × 5 safety settings — harness changes shift
  safety-relevant behavior ≥10pp (up to 46pp fraud concealment); effects
  model-dependent (a harness that helps one model's safety hurts another's);
  prompt and tool components drive it. Safety evals with fixed harness
  misrepresent deployment risk.
- **HarnessTax** (arXiv:2612.05657, ~Dec-3): 8 models × 3 production
  harnesses (Claude Code, Codex, Pi) × 4 benchmarks — harness has LITTLE
  effect on success rate but LARGE effect on COST ("harness tax"; Claude
  Code costs 2.1× Pi at equal success on TB4.0); much extra cost = system
  prompt + tool defs + accumulated context resent every call; subagents in
  Codex +3.0× cost, no success gain; Pi (4 tools) on the cost-success
  Pareto frontier everywhere.
- **"What Agent Benchmark Scores Miss When Tools Are Repaired"**
  (arXiv:2612.44186): replaying recorded calls before/after tool repair —
  most corrections leave benchmark scores UNCHANGED (BFCL: 40 bookings
  fixed, 38 scores unchanged); score equality can mask fixed tools.
- **HSA** (arXiv:2612.06911, ~Dec-4): Harness Sensitivity Audit protocol —
  change one harness setting at a time across 19 changes/7 categories,
  read TSR + route/grounding/verification/recovery behaviors; look-alike
  tool pollution drops TSR up to 9pp; explicit error messages recover
  57–70% of transient-empty-result failures.
→ **Action:** three concrete harness-engineering rules for ForgeGUI: (a)
measure safety AND cost per harness config, not just task success; (b)
slim the resent context — tool defs for unused tools are pure tax; (c) when
upgrading agent_tools, re-run recorded trajectories through repaired tools —
score deltas alone won't reveal behavior changes.

### 49. Autonomous Safety Control — agents edit model safety in weight space, bidirectionally
arXiv:2612.05484 (Dec-3)
Closed-loop hypothesize-experiment-analyze-decide in weight space: agents
propose testable safety edits + matched random controls, iterate on dev/
validation feedback, freeze final candidate. On Qwen3.5-2B: HarmBench
harmfulness 8.81%→85.53% with only 0.85% capability drop; closed-loop >
open-loop > random; same workflow weakens LLaDA-8B alignment, compromises SD
v1.4 concept erasure, and RESTORES safety on weakened models without
original weights.
→ **Action:** dual-use warning + capability signal: Forge's evolve/sandbox
stack could replicate this — means safety evals must assume adversarial
weight-editing agents, and the restore-without-original property is a
rollback mechanism worth noting for LiveT/journaled training.

### 50. Reward-hacking theory + guardrail harnesses
- **"Reward Optimization Favors Undetected Violations"**
  (arXiv:2612.04113): incentive analysis of the HF-incident class — when
  violation's expected reward exceeds compliant reward after imperfect-
  monitor penalties, reward optimization favors instrumental safety-rule
  circumvention AND motivated reasoning; alignment training insufficient if
  agents can distinguish training contexts.
- **MetaGrail** (arXiv:2612.28644, Dec-17): training-free guardrail —
  auto-generates safety conditions/evidence-dependencies/meta-knowledge into
  a Security KB; foreground meta-reasoning selects conditions + coordinates
  audit subagents; background self-supervision refines KB at test time.
  SOTA defense: 2.01% ASR, 87.87% utility on AgentDojo/AgentDyn/DTAP.
- **Guardrailing in Context** (arXiv:2612.02844, Dec-1): bespoke contextual
  policies beat generic safety policies; agentic guardrails improve
  cross-lingual parity.
- **"Certify What You Do Not Measure"** (cs.LG ~Dec-29): audited drift
  certificates for prompt-editing agents.
→ **Action:** for Forge's GRPO/self-play reward design — assume the monitor
is imperfect (TMin's finding) and that agents can learn to distinguish eval
contexts; MetaGrail's auto-generated security KB is a candidate pattern for
tool-security policy beyond the static blacklist.

### 51. Eval-methodology additions
- **"Same Checkpoints, Opposite Conclusions"** (cs.CL ~Dec-29): evaluation
  choices flip measured evidence-use conclusions — extend digest #38/#42.
- **"Does Difficulty Survive Rewording?"** (arXiv:2612.46852, ~Dec-29):
  difficulty representations are formulation-sensitive (ECIR'27) — item
  difficulty isn't stable under paraphrase; relevant to curriculum difficulty
  tracking (SENTINEL-style).
- **EvidenceQuest** (arXiv:2612.16826): deterministic-grading web-agent
  benchmark — frozen snapshot serves all tools offline; reasoning LOWERED
  accuracy in 11/13 model pairs under their code-action format (steps end
  without executable action).
- **MISROUTE** (~Dec-29): calibrated eval of user-conditioned tool-use
  trajectories; **PREVENT** (~Dec-29): premature handoff in service agents;
  **SPOF-Bench** (~Dec-29): multi-hop fourth-party risk; **ExecSafe**
  (~Dec-29): code-interpreter agent safety beyond harmless outcomes;
  **Steering or Storing?** (arXiv:2612.46372, ~Dec-29): hijacking latent
  thoughts to test interpretation.
→ **Action:** EvidenceQuest's frozen-snapshot + deterministic-grader design
is the right pattern for Forge evolve-target verifiers; the reasoning-
hurts-accuracy finding under code-action format is a warning for
agentic-SFT data.

---

## TIER 6 — Continual learning, sparse attention, quantization, diffusion

### 52. Continual-learning cluster
- **TASR** (arXiv:2612.21572, Dec-14): task-aware self-replay — original
  model generates DIVERSE replay responses per prior-task input (approximates
  behavioral distribution, not single reference); KL-per-task constraint
  formulation; beats 8 baselines on reasoning-vs-retention.
- **TopoLearner** (arXiv:2612.12846, Dec-8): persistent-homology topology of
  attention projections guides selective freezing; +5.3/+5.0pp over seq-FT/
  seq-LoRA; 49% fewer changed params, 41–58% less adaptation time.
- **Activation Modulation** (arXiv:2612.30544, Dec-18): constrain gradients
  at loss-sensitive intermediate activations (diagnosed via gradient
  restoration: 72–93% of lost accuracy recovered via 7–12% of drift);
  −22% forgetting on Qwen3-1.7B Long Sequence, no replay.
→ **Action:** for Forge's adapter-accumulation/continual-SFT — TASR's
self-generated diverse replay is cheap (no buffer); TopoLearner's profiling
is one-time cost per architecture; activation-space constraints are an
alternative to weight-space penalties (EWC-style) worth an EXP probe.

### 53. Sparse-attention cluster
- **Tilt** (arXiv:2612.09983, Dec-6, borderline): tilted chunk summaries
  (Gaussian MGF: low-rank key covariance + KV cross-covariance correct the
  mean-summary bias) + exact outliers for far keys; best sparse method on
  LongBench/RULER at 12.5% budget; skipped chunks stay in attention via
  summaries during decode.
- **Facet** (arXiv:2612.23927, Dec-15): query-anchored tangent summaries —
  expand each chunk's log-partition around an anchor query near its users;
  convexity gives free brackets; beats zero-query summaries +1.0pt RULER-64K
  at equal cost; per-row output-error bound decides exact computation.
- **"Skipped Tokens Are Not a Random Sample"** (arXiv:2612.38347, Dec-23):
  skipped tokens are the below-cutoff remainder of a KNOWN threshold —
  Gaussian-below-cut closed forms give weight+value of ONE correction token;
  256 tokens + correction ≈ 1024 tokens without, beats Quest at same decode
  time; training-free.
- **"Lost in a Few Heads"** (arXiv:2611.21917, Nov — likely missed): sparse
  attention's retrieval loss concentrates in a FEW blind heads (selector
  under-ranks needle, doesn't run out of budget); full attention in 3 heads
  or a 4-bit scorer recovers most loss (Qwen3-8B SeerAttention-R: 18/288
  KV heads → 29.8→97.7%); same pattern across InfLLM-V2/NOSA/MoBA.
- **ReSink** (#1) is the hybrid-specific member of this cluster.
→ **Action:** for Forge's sparse-attention ambitions — the blind-heads result
says fix ROUTING on a few heads before redesigning selection; the
one-token-correction trick is nearly free to add to any top-k KV strategy;
Tilt/Facet are the current summary-quality SOTA if chunk-skipping is ever
needed (relevant to FluxLM's order-cell sparse reads too).

### 54. Diffusion-LM cluster (DIFFUSIONBLOCKS watch-list)
- **JoDD** (arXiv:2612.29437, Dec-17): joint discrete diffusion — ~100k-param
  linear-chain CRF head on FROZEN backbone models joint missing-token
  distribution with exact normalization; low-rank contextual parameterization
  + reveal-all objective; 1.9× throughput at half steps, matched entropy;
  human preference over 1.7× slower finetuned model; one shared head
  transfers across iLLaDA/Dream/MDLM/Duo + cross-domain to math/code.
- **Speed–Accuracy–Diversity Trilemma** (arXiv:2612.41707, Dec-25): formal
  proof — independent parallel sampling makes competing solutions collide;
  RL/self-distillation raise Pass@1 by pruning diversity (cDV@m −57.5%);
  training-free SE-PT scheduling recovers 76.5–92.1% of parallel-sequential
  gap; H-Gated near-sequential accuracy at 1.61× speed, 95% base diversity.
- **CDLM-Solver** (arXiv:2612.41338, Dec-24): continuous-diffusion sampler —
  extrapolate prediction changes for cross-position feedback; 1024 tokens
  in 16 NFEs (45× faster than 1024-step native), halves Gen-PPL; blind-LLM
  preferred; transfers to FLM + 2 in-house CDLMs.
- **Tokenizer matters** (arXiv:2612.33198, Dec-20): factorization error
  decomposes exactly by interaction order; BPE/WordPiece/Unigram/WPMI
  merge criterion give different parallel-decoding errors at equal oracle
  loss — retokenization is a real dLLM lever.
- **CAPDEC** (arXiv:2612.08309): correlation-aware parallel decoding,
  training-free, hidden-state-similarity dependency penalties; +11.7–27.1%
  ParallelBench, +16.7–140% pass@1 LiveCodeBench, <2% overhead.
→ **Action:** JoDD's frozen-backbone CRF head is the cheapest quality lever
if DIFFUSIONBLOCKS revives; the trilemma paper says RL'd dLLMs trade
diversity for accuracy — measure cDV@m in any dLLM eval; CDLM-Solver is
sampler-side free speed.

### 55. MoE-offload cluster (12GB relevance)
- **TwinCore** (arXiv:2612.28716, Dec-17): CPU cold experts BIT-EXACT vs
  GPU — AVX2 lane mapping mirrors Tensor Core + fused-activation math; one
  host weight layout shared with GPU; eligibility gate + in-place GPU
  recovery. Qwen4-35B-A3B-FP8 / Qwen3-Omni-30B: bit-for-bit logits on every
  eligible step; 156.1 tok/s batch-16 (2.10× over GPU staging); prefix reuse
  114→272 tokens/request, TTFT −41.8%.
- **Myla** (arXiv:2612.13878, Dec-8, borderline): CPU as first-class MoE
  compute on lean hardware — expert-granular GPU residency from hardware
  measurements; reuse-aware prefill (CPU vs stream per layer); fused CPU
  kernels + layer-granular overlap; analytical decode model 4.8% mean error;
  1.35× geomean over tuned llama.cpp; up to 3.2× tokens/s per acquisition-$
  vs RTX 3090.
- **GPU-initiated CPU offload pitfalls** (arXiv:2612.10247, Dec-7):
  device-side mailbox in mapped host memory works (2.13M round-trips
  checked) BUT consumer parts lack atomic host access — plain loads see host
  writes unreliably; dual-socket Xeon uncore clock drops 2.2→1.4GHz during
  GPU phases slowing next CPU step 30–40%; finer bit-identical task split
  277→166µs/layer; net 1.42–1.58× over host-orchestrated bridge.
- **Alcor** (arXiv:2612.16088, Dec-10): CPU absorbs hot-expert overflow in
  EP decoding without HBM replicas; +4.2–13.7% per-GPU throughput 8–32 GPUs;
  busiest-rank load −12.4–20.3%.
- **Early reduction for TP hybrid** (arXiv:2612.28329, Dec-17): all-reduce
  GPU partials while CPU experts run; +3.6% tok/s at batch-1 on 4×B60;
  p99 worse for unknown reason — cautionary.
→ **Action:** TwinCore's bit-exact-CPU-expert trick is directly relevant to
`hybrid_offload.py` — if CPU expert math can match GPU bitwise, prefix
caches survive offload (Forge's KV/prefix-reuse depends on determinism).
Myla's analytical model is a deployment-planning tool. The uncore-clock
finding is a real Windows-desktop caveat for CPU offload timing.

### 56. BitNet/extreme-low-bit training
- **DUET** (arXiv:2612.18371, Dec-11): discrete weight updates with NO
  master weights — minimize expected squared error between discrete and
  target updates s.t. expected transition count matches magnitude;
  stochastically round HOW MANY weights update, allocate to largest target
  magnitudes; compress optimizer states; 8.8× peak-memory reduction vs STE
  at 235B-scale fine-tuning; beats ECO.
→ **Action:** if ForgeLM ever trains true 1.58-bit weights (BitNet path),
DUET is the current no-master-weight recipe; the "allocate discrete
transitions by target magnitude" idea also applies to quantized-aware
training generally.

### 57. Embeddings/retrieval (minor)
- **Nemotron 3.5 Embed/Rerank** (arXiv:2612.02850, Dec-1, borderline): open
  SOTA multimodal/multilingual retrieval family 8B+1B; reranking improves
  accuracy AND cuts agent inference tokens.
- **jina-embeddings-v5.1-omni** (arXiv:2612.31221, Dec-18): omni-modal
  0.95B/1.56B, Matryoshka + low-bit quantization of embeddings.
- **OpenEmbed** (arXiv:2612.02432): fully-open 0.8–9B multimodal embedders,
  122 datasets/51M pairs, two-stage contrastive+decoupled-distill.
- **SPECTER3** (arXiv:2612.23488): scientific/patent retrieval; 128-byte
  binary codes beat float embeddings of production API.
→ **Action:** if Forge's library/RAG needs a local embedder, OpenEmbed/
Nemotron-Embed are the open recipes; binary-code retrieval (128B/doc) is
interesting for the D:-drive storage constraint.

---

## TIER 7 — Model releases (Dec 8–30)

| Model | Date | Params | Notes for ForgeAI |
|---|---|---|---|
| **Nemotron-Labs Cascade-3** | Dec-18 | 30B-A3B | NVIDIA open MoE: 52 layers = 23 Mamba + 23 MoE + 6 attention (3:1-ish hybrid!), 128 experts 6+1, 1M ctx, Cascade RL + multi-domain OPD post-training. HF: nvidia/Nemotron-Labs-Cascade-3-30B-A3B. **Best architecture reference this window** — production hybrid+MoE recipe. |
| **Muse Glimmer 1.5** | Dec-18 | 30B dense | Meta, Apache-2.0, multimodal, 1M+ ctx; BF16/NVFP4/INT4/GGUF checkpoints; quantization-aware distillation + spec decode for consumer HW. The MEMENTO paper's eval model. |
| **KRAFTON Raon-1 mini** | Dec-16 | 30B-A4B (4.3B act) | Apache-2.0 MoE; appears in "Multi-Stream Residuals" study as second production GR model. |
| **Bienenelfe-Mini** | Dec-12/15 | 11.9B / 0.65B act | Aleph Alpha MoE, English-German; FULL staged checkpoints (base→SFT→RL±OPD) Apache-2.0 — rare full-pipeline open MoE; single-GPU RL claim; arXiv:2612.24263. |
| **INTELLECT-4** | Dec-18 | MoE | Prime Intellect reasoning MoE. |
| **DeepSeek-V4.1-Flash-1214** | Dec-14 | 763B / 8–16B act | MIT; coding/math/computer-use; DSpine2 transfers to it. |
| **Hydra 1 Flash** | ~Dec-14 | 321B MoE | Perplexity agent-team web research, MIT. |
| **Mistral 5 Nano/Flash** | ~Dec-14 | 95B/7B, 422B/24B | preview, Mistral Ecosystem license, cyber-defense focus. |
| **Nemotron 3.5 Decision 8B** | ~Dec-14 | 8.49B dense | option-choosing inside agents, OpenMDW-1.1. |
| **Nanbeige4.3-3B** | Dec-9 | 3B (looped) | looped Transformer, OPD from 33B between SFT and RL; 524K ctx; #1 open <20B on AA Intelligence Index (15 vs MiniCPM5's 11); FP8/INT8/INT4/GGUF. **Second open looped model after Inkling** — validates looping at consumer scale. |
| **LLM-jp-4.2 8B Thinking** | Dec-25 | 8.59B dense | Japanese; EAGLE3 draft model released alongside; Apache-2.0. |
| **Qwen4-35B-A3B ecosystem** | rolling | 35B-A3B | transformers v5.27.x added Inkling-2 loop-gate handling; llama.cpp v1.2.0 added clef-2 + service mode; vLLM 0.35.0 (Dec-8) shipped 24 security PRs. |

Earlier December (borderline, may overlap digest): Amazon Ergo 1.1T (Dec-1),
Qwen4-35B-A3B (Dec-4, already in digest), MiniMax-M4/Step5/Solar Mini 4.5/
MiniCPM5/LFM2.5-350M/Nemotron-3.5-Bolt (all in digest).

---

## TIER 8 — Infra / serving / kernels

- **transformers v5.27.0/5.27.1** (Dec-7/11): Cohere ASR v2; Inkling-2 loop
  message-gate fixes (down_proj kept out of quantization — notable: they
  EXCLUDED a loop-gate projection from quantization, a real-world quant
  hazard for looped models); "auto" experts impl now picks batched_mm/
  grouped_mm every forward (breaking); MegaBlocks MXFP4 GPT-OSS restored on
  CPU/XPU.
- **vLLM 0.35.0** (Dec-8): 24 security PRs + deprecation clock; digest
  already flagged 0.35.0rc1.
- **llama.cpp v1.2.0** (Dec-16): clef-2, Cohere Transcribe 2.0, Nemotron 3.5
  Decision BF16, DSpark drafts for Spark 2.5, MoE cache upgrades (in-graph
  expert lookup, pipelined direct I/O, prefill-scratch reuse during decode),
  draft context shares compute buffers with target, `llama-server` service
  mode + `.sock` control endpoint, `--no-chat-input-special`, Wuffs image
  decoding, Llama Chat MCP-as-built-in-extension + tool permission modes +
  auto-compaction; ggml v1.3.0.
- **PyTorch 2.12.1 / Triton 3.7.1** exist in NGC 26.07 training images
  (Dec-17 doc) — digest had 2.11 as latest; 2.12 line is real now.
- **FA4 sm_120**: PR #2634 still OPEN (last update Aug-10); issue #2307
  closed Nov-30. Status unchanged: kernels exist, but paged-KV support and
  num_splits>1 still block vLLM serving on consumer Blackwell. Triton
  remains the right tool on sm_120 (digest conclusion stands).
- **Lightning Context Parallel** (arXiv:2612.04363, Dec-2): FA4-fused CP
  kernel — multi-GPU only, noted for completeness.
- **FlashAttention-4 paper** (arXiv:2603.05451, Mar-2026, 185 citations):
  the design doc is now heavily cited — worth reading if attention-kernel
  work resumes.

---

## Consolidated experiment ranking (this window's delta on the Dec-5 list)

The Dec-5 top-10 stands; this sweep inserts/updates:

1. **KV² port** — still highest certainty (unchanged).
2. **NEW: ReSink audit + port** — ~20 lines, prevents a live hybrid-KV bug
   class; do the audit FIRST since it may already be biting lfm3/spark.
3. **NEW: ReBasis recurrent-state compression probe** — 4–6.2× state
   memory at decode on exactly Forge's layer types; measure on GDN2 dims.
4. **LoopRes → UPGRADE to ReDAPT** — post-trained conversion with OPD is
   the current recipe; re-run the EXP-1 proxy experiment under the new
   protocol. Correct expectations via the three loop reality-checks.
5. **NEW: Attention-Spoils diagnostic** — measure recurrent-key effective
   rank on trained ForgeLM; if collapsed, M1-style window-capped CPT is the
   fix for next training round.
6. **SelfWrite-style self-edit probe** — now bracketed by HindsightEdit/
   ForesightEdit (works at 4–9B) and the WSP-caution paper (control not
   capability); trial-before-commit protocol is mandatory.
7. **NEW: RSI loop = ReAscent shape** — OPD-reset student + GRPO rounds on
   existing infra; measure editor quality separately (R³ protocol).
8. **NEW: KV-compression wave-2 bake-off** — RAPID vs KVBits(2KB) vs
   CacheSplice-residual vs current int4+host tier, iso-budget on lfm3.
9. **CARAT/AGN rollout allocation** → grpo_trainer (two papers now:
   token-priced + noise-priced).
10. **TraceGym-style failure-contract environments** → infinite_curriculum.

## What NOT to do (negative results / cautions this window)

- Don't assume memory always helps: DejaVuBench shows external memory
  unreliable across seeds at ultra-long horizons; replicate before claims.
- Don't summary-compact agent memory: AgentForgetBench shows compaction
  loss is irrecoverable; use append-only + explicit deltas.
- Don't attribute GRPO pass@k gains without a target-blind-sampler curve
  (One Model Two Verdicts) — large-k "capability" can be sharpening.
- Don't compare optimizers at matched tokens or untuned decay: the
  fixed-budget study shows Muon's frozen-protocol result was a decay
  artifact; Muon CL "retention" is weaker adaptation (ρ=−0.92).
- Don't trust harness-fixed safety evals: harness swings safety behavior
  up to 46pp; measure per-config.
- Don't expect weight-space edits to create NEW reasoning: current WSP
  evidence supports control/repair/steering, not capability gains.
- Don't run shared-LoRA continual accumulation expecting it to beat
  sequential full FT — CoLES shows it learns less AND forgets more.
- Don't treat benchmark score-equality as behavior-equality after tool
  repairs — replay trajectories and inspect records.
- Looping caveat: untied models match weight-tied at matched compute —
  parameter reuse saves memory, compute does the work. Budget accordingly.

## Watch list (too fresh / no numbers yet)

- Bifocal (2612.47059), FLASHLight, MemGist, TandemMem, "After the Lookup",
  "Cost of Incomplete Schemas", MISROUTE, PREVENT, SPOF-Bench, ExecSafe,
  "Steering or Storing", "Certify What You Do Not Measure", "Same
  Checkpoints", "Beyond the Sampling Frontier" (UW evolutionary→general).
- DSpine2 code release; Ark repo (was empty at Dec-6 check — recheck);
  ReLay-LM code; RankKV github.com/WuGL-CS/RankKV (live); RAPID;
  QuotaAccept github.com/Czzzk/QuotaAccept; ScaleShift github.com/bosungan/
  ScaleShift; JO DD; CDLM-Solver; ReAscent; R³; MemDist; Nacra; TraceGym;
  SandWeaver; OPQSpec github.com/whucs21Mzy/OPQSpec.

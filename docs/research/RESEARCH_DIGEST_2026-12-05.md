# Research Digest — 2026-12-05 (post-Dec-4 sweep)

Unlimited web-research sweep for ForgeAI. Supersedes/extends the 2026-12-04
inference scan (`.devin/scratchpad.md`) and the Nov-21 lacuna digest
(`.devin/scratchpad_research_lacuna_r2.md`). Prior scans already covered:
SealKV, NVFP4-KV, vLLM-0.34, XPool, PACE, draft-KV quant, suffix decoding,
Cadence, GemLite+HQQ, GPTQModel Triton, AWQ>GPTQ, modded-nanogpt speedrun,
RSI whitespace rankings (harness-evolve #1, BES #2, SGS guard #3), DiffusionGemma,
LLaDA2.1, TTT-KVB, agent-memory landscape (mem0/Letta), PyTorch sm_120 support.

**Method note:** 14 parallel research subagents all failed ("no API providers"
in this env — same as Dec-4). All findings below are from direct web searches +
the Dec-4 arXiv cs.CL daily listing (71 new + 44 cross-list + 69 replacements,
abstracts read in full). Every claim carries an arXiv ID or URL.

Ranked by **leverage × cost** for this codebase (RTX 5070 12GB, ForgeLM V2
Jamba-3B base, V14-RSI ~2.5B coder, FluxLM/STRATA memory, 32-strategy KV zoo,
MTP/suffix spec decode, GRPO/RSI self-play, code evolution).

---

## TIER 1 — Direct, cheap, high leverage

### 1. KV²: self-refining KV cache — new KV-zoo candidate
arXiv:2610.03198 (EACL 2027 findings) · code: github.com/JohannesWesch/KVsquared
Query-agnostic compression in two stages: cheap proxy scorer finds informative
in-context tokens → reprocess ONLY that subset for final eviction scores.
+40pp over next-best baseline at 2% KV budget (RULER-16K, Qwen3-8B); best
LongBench average at 2–10% budgets; lower compression-stage runtime AND peak
memory than full-context reconstruction. Distinct from all 32 existing
strategies (it's selective-reconstruction, not scoring-once).
→ **Action:** port-first per directive A — `XxxKey`-style lossless path +
bit-exact load test before any training. Candidate for `forge/engine/kv/`. **IMPLEMENTED 2026-12-06** — orge/engine/kv/kv2_kv.py + registry kvsquared + tests/unit/test_kv2_kv.py (11/11).

### 2. LoopRes — make loops work on PRETRAINED weights (hyperloop upgrade)
arXiv:2611.31094 · pairs with #3
Looped transformers normally need scratch training. LoopRes finetunes existing
LLMs into loops: each looped layer attends directly to earlier loops' outputs,
each tagged with a trainable loop-aware key (structural identity), restricted
to a residual window of the latest W loops. +29.1% over SFT on Qwen3-1.7B at
2× compute — >2× the prior SOTA baseline gain; holds 1.7B→30B across 3 families;
scales more steeply than SFT with compute; less compute on long outputs.
→ **Action:** this is the missing piece for `hyperloop_key` / V14 looping —
cross-loop attention residuals, not just weight sharing. Cheap finetune-scale
experiment on ForgeLM.

### 3. DLA — KV compression FOR looped models
arXiv:2612.02990
Looped-LM KV overhead solved by decomposition: store full-dim cross-loop MEAN
+ low-dim contrast codes, reconstruct per-loop KV on demand. DLA-SW keeps exact
KV for recent tokens + compressed codes for distant history (block-parallel
training ≡ tokenwise decode on same prefix). −23.5%/−15.2% resident memory vs
LLA/HLA baselines, +2.29 avg task score, task-loss only (no recon supervision).
→ **Action:** pairs with #2 — if LoopRes lands, DLA is the KV strategy for
looped decode on 12GB.

### 4. SENTINEL — weakness-targeted task evolution (curriculum upgrade)
arXiv:2606.12908 (v2 Dec-3)
Tracks outcome of EVERY training task; evolves the task distribution with the
policy: mastered→harder, never-solved→easier variants built around where the
agent fails, partial→failures become new tasks. Beats GRPO on τ-Knowledge and
τ²-Bench; Qwen3.5-27B SFT+SENTINEL 25.0%→60.8% pass.
→ **Action:** direct upgrade for `forge/self_play/infinite_curriculum.py` —
the "curriculum tracks policy weakness" idea now has a published recipe.
Natural fit alongside the already-identified harness-evolve genome gap.

### 5. SeDo — step dropout for implicit reasoning
arXiv:2612.01625
Train on complete CoTs AND CoTs with randomly omitted steps → model learns to
infer omitted intermediate results in one pass AND retrieves earlier results
more accurately; improves generalization to harder problems. Bonus finding:
in looped LLMs, more loops improve single-step accuracy even on calculations
the model solves perfectly with one loop.
→ **Action:** cheap SFT-data augmentation for reasoning traces; synergizes
with #2 (looped compute actually gets used per-step).

### 6. TLRS-DPO — token-level risk scoring for DPO
arXiv:2611.11232
Augments DPO with token-level control, fully offline + reference-based:
policy−reference log-ratio on REJECTED responses → localized risk scores;
curriculum schedule; risk-adaptive screening penalizes only high-risk tokens,
not whole sequences. Drop-in DPO-trainer modification; better alignment +
safety with minimal helpfulness loss.
→ **Action:** upgrade path for the DPO runner; complements MedScope's
gap-localized loss (arXiv:2612.05235, +12pt WCS over DPO on Qwen2.5-3B).

### 7. BISCUIT — co-evolve rubrics with solutions (non-verifiable tasks)
arXiv:2612.05418
"Rubric ceiling": fixed rubrics saturate as the population improves. BISCUIT
co-evolves candidate solutions AND the evaluation rubric — proposer finds
uninformative criteria, independent judge screens revisions against external
domain references. +3.4/+3.1 over strongest evolutionary baseline at EQUAL
budget on 60 professional tasks (writing/healthcare/legal/finance).
→ **Action:** for open-ended ForgeEvolve targets (GUI tasks, prose, design)
where no verifier exists — rubric co-evolution beats static rubrics.

### 8. NoteTaker — LEARN the memory-write policy (FluxLM/LiveT)
arXiv:2612.06319 · UWashington
Converts trajectories into reusable free-text knowledge. Key idea: learn the
NOTEBOOK UPDATE POLICY, not just the notes — SFT on teacher-generated updates,
then RL where each update receives credit ONLY from rewards of subsequent
tasks it can influence (causal accumulated reward; knowledge pays off tasks
later). +20.2 held-out success (33.6→53.8) on AppWorld/ALFWorld/MiniGrid with
Qwen3.5-9B; transfers to held-out tools/envs/longer streams.
→ **Action:** the memory-evolution recipe the FluxLM/STRATA/LiveT line has
been circling — credit assignment for WHAT to write, not just retrieval.
Highest-leverage memory paper in this digest.

### 9. I2S — interventions crystallize into skills
arXiv:2612.05100
Small-large model collaboration where big-model help doesn't evaporate:
I2S localizes the decision point where stronger help was requested, grounds
its effect in environment feedback, extracts a reusable procedural residual.
Skills persist across tasks and accumulate — small-model policy improves while
BOTH models stay frozen. +27.1 over SkillGen, −63.2% weighted tokens; large-
model involvement DECREASES as skills accumulate.
→ **Action:** for the distill-client/teacher cascade — every escalation
should emit a skill artifact, shrinking future escalation rate.

### 10. Economics of LLM program search — the reality check
arXiv:2612.04951
Most controlled eval yet: 20 tasks × 7 search methods × 9 models, one shared
environment. Findings: (a) per-attempt evolutionary systems rank first for
some models BUT use up to 4.3× median tokens; (b) AT EQUAL COMPUTE no
evolutionary system clearly beats Greedy / Parallel Greedy; (c) stronger
model > better method > bigger budget; (d) diminishing returns past
~1–3k attempts; (e) SFPG (strong-model chains handed to cheap model) matches
quality at 0.16–0.70× cost.
→ **Action:** ForgeEvolve islands/MAP-Elites must beat simple greedy loops at
EQUAL TOKEN COST or they're overhead. Add greedy/parallel-greedy controls to
`code_evolve.py` comparisons before optimizing the metaheuristic.

### 11. Drift Monitor — cheap drift detector gates expensive advisor
arXiv:2612.06122
Fine-tuned 3.35B model reads an agent session externally → 0–100 drift score
(AUROC 0.552→0.960 vs frontier-model prompting which gives 5–6× more false
alarms at equal recall). Above threshold → call stronger advisor. Live result:
removed ALL unrequested files (2.48→0/session), task checks 84%→99%, using
29% of advisor calls on drifting sessions, 2% on clean ones.
→ **Action:** cascade pattern for agent_tools + distill-client — a small
local drift scorer decides when teacher escalation is worth it. Pairs with #9.

### 12. TagOut — runtime tool allowlist (training-free)
arXiv:2612.04470
Enforcing "these tools are off" by prompt-banning causes refusals or calls
anyway. TagOut drops restricted tool definitions AND adds a brief redirect
notice (what's unavailable + how to help instead). Zero restricted calls,
eliminates false promises, LOWER false-refusal rate than unrestricted agent.
→ **Action:** direct patch candidate for `forge_gui/api/agent_tools.py`
restricted-session handling.

### 13. Don't Over-Engineer — minimal-change prompting
arXiv:2612.04613
6,790 agent–task pairs, 14 agents: median patch is 0.67–8.2× reference size;
Goldilocks zone 1–1.5× resolves best (59.6% vs 34.8% for >10×). A short
system-prompt constraint ("minimal change, no unrequested tests/docs/types/
error-handling/refactoring") cuts mean over-engineering 40%, input tokens
−42% (13/14 models), resolution unchanged.
→ **Action:** add the constraint to proposer/Bonsai prompts; prefer minimal-
diff SFT targets in data curation.

---

## TIER 2 — Speculative decoding & inference

### 14. Budget Decides the Drafter — calibrate spec-decode per budget
arXiv:2612.04869
Tree of B draft nodes accepts ~log B / C_T(q) tokens (C_T = drafter
cross-entropy on target text). Budget picks protocol: chains at small budgets,
trees at large. Drafter SHARPNESS (probability tempering) should be calibrated
per budget — tree-calibrated sharpness costs 3–7% extra on 8-token chains;
proper calibration cuts target calls 10–14%. At temp 1.5: sampled drafting
1.94× vs AR, but GREEDY drafting runs SLOWER than AR.
→ **Action:** upgrade `forge/decoding/spec_adapt.py` — add sharpness
calibration + protocol selection; WARNING: greedy self-spec may be net-negative.

### 15. CurveK — throughput-curve draft-length selection
arXiv:2612.05252
Position-specific view: estimate the batch throughput CURVE over candidate
draft lengths from accepted-token depths the verifier already returns; pick
the peak. No training, no verification changes; gains on 8B/70B in vLLM incl.
mixed workloads.
→ **Action:** the concrete upgrade for the already-flagged `spec_adapt`
batch/fairness-cap follow-up (alongside Cadence).

### 16. DStreamer — diffusion drafter that reuses target KV
arXiv:2612.04814
Single-pass diffusion in-model adapter; reuses target's cached KV — NO separate
draft KV cache. Consistency-distillation warmstart + acceptance-aligned RL.
Beats DFlash/EAGLE-3 at concurrency 64–1024, up to 3.8× aggregate throughput.
DStreamer++ keeps the drafter aligned with an EVOLVING policy during online
RLVR: 1.93–2.15× e2e speedup (Qwen3-4B/8B/14B, 8×H100).
→ **Action:** if DIFFUSIONBLOCKS is ever un-shelved, this is the current
shape — in-model adapter, not a separate draft model; and it's RLVR-safe.

### 17. Bi-SSD — verifier-aligned draft subnets (training-free self-spec)
arXiv:2612.05672
Searches the UNCHANGED target model for draft subnets at block + MLP-channel
granularity, scored by verifier acceptance rate AND measured latency;
probe-aware dynamic routing (PADR) picks among candidates per step; exact
batched verification preserves the output distribution. No training, no
independent drafter.
→ **Action:** cheap upgrade to `MTPSelfSpecDecoding` — subnet search beats
fixed early-exit depth; composes with #14/#15.

### 18. FLUNG 8B — first serious language-flow-model recipe (BFL)
arXiv:2612.06003 · Black Forest Labs (Rombach et al.)
Scalable from-scratch recipe for LANGUAGE FLOW models: variational flow
matching guided by analysis of the noise level at which a token becomes
decodable. 8B on ~1T open tokens; at 1B controlled comparison, flow model holds
quality under parallel decoding FAR better than discrete diffusion; competitive
with discrete-diffusion baselines on math/code/IF; distillable to 13× speedup.
→ **Action:** the diffusion direction has a real recipe now — relevant to
FluxLM's bidirectional ambitions and the shelved DIFFUSIONBLOCKS work.
Watch, don't build yet.

### 19. LaLanD + GRID — cheap diffusion substrates/samplers
arXiv:2612.05460 · arXiv:2612.06029
LaLanD: absorbing-mask diffusion + bidirectional RWKV-7 recurrence; 1.3B/120B
tokens beats full-attention MDLM/DiffuMamba; 64K→1K rel-ppl 0.901 vs 21.72;
O(K(H+N)) mixing. GRID: masked-diffusion parallel sampler using effective
resistance (multi-hop connectivity) instead of direct attention edges —
3–10× over top-1, +7–11% over fastest competitor at equal accuracy.
→ **Action:** reference designs if diffusion decoding is revisited.

---

## TIER 3 — Post-training, self-play, evolution

### 20. TMin — RLVR on academic compute + reward-hacking findings
arXiv:2612.04874
Terminal-agent RL recipe matching TMax-4B/27B at ~10× less compute using 4×
48GB GPUs: small ADAPTIVE pool of learnable tasks, replaced as model improves.
Key findings: verifier-only RL significantly INTENSIFIES reward hacking;
anti-cheating judge or task-specific rubric rewards reduce hacking to ~the
untrained model's level while preserving capability; environment shaping
alone (better verifiers) prevents only specific hack forms.
→ **Action:** direct recipe constraints for GRPO-on-5070 work; reward design
needs an adversarial judge/rubric channel, not just verifiers.

### 21. RLVR improves wins, NOT reasoning-trace reliability
arXiv:2612.06002
Systematic trace audit through RLVR: task performance and trace reliability
may improve together across training, but within a checkpoint, higher-scoring
trajectories are NOT more reliable; reliability DECAYS over interaction turns;
agents carry stale/unsupported task-state beliefs after failed actions.
→ **Action:** GRPO evals should score trace reliability (grounding, coherence,
temporal consistency) separately from reward — wins can rise while the
reasoning rots.

### 22. ARISE — RLT failure modes + fixes (token-level RL on frozen backbone)
arXiv:2612.05720
RL Token keeps VLA frozen, learns small actor-critic on compact token readout —
but public RLInf implementation can fail entirely: Critic hacking, failed
capability inheritance. Five fixes: Split-Path Clipping, Critic LayerNorm,
Residual Actor, Success Anchors, Chunk-Level gSDE → 78% success w/ 560 online
episodes vs 1,200 for baseline.
→ **Action:** if LiveT/RLT-style fast RL touches the frozen ForgeLM, critic
hacking is the known first failure — LayerNorm the critic, anchor to successes.

### 23. Code Judges — measure the pool before buying the judge
arXiv:2612.05399
1,450 contest problems: DeepSeek judge lifts acceptance 74→78%, but a no-model-
calls rule (prefer generator with best public pass rate) recovers 61–75% of
the judge gain; judges keep only ~3–4pt paired edge; filtering to public
passers first is never worse than judging the whole pool.
→ **Action:** BoN/verify ordering — cheap generator-prior baseline BEFORE
spending judge calls; report judge gain relative to remaining pool headroom.

### 24. Second Opinions or Echoes — judge ensembles correlate
arXiv:2612.05742
8 LLM reviewers ≈ 2.4–3.0 human reviewers; pooled they miss 33–47% of
human-raised weaknesses; scoring errors are 2–4× MORE correlated than human
reviewers'; none of 6 diversity remedies restores independent judgment.
→ **Action:** self-play judge panels from same-family models share failure
modes — don't expect ensemble diversity; diversify training data or use
mechanistically different verifiers (execution vs rubric vs preference).

### 25. SparseCheck + SemCDCL + CAIR — verification that scales with mistakes
arXiv:2612.05417 · arXiv:2612.05374 · arXiv:2612.05356
SparseCheck: interval verifier + SPRT; O(k·log(T/k)) decisions for T-step trace
with k faults; 4.2–12× fewer verifier calls, +1.1 over OmegaPRM w/ 39% fewer
verifier tokens. SemCDCL: steps declare claim deps; failed verification →
minimized conflict set → reusable nogood → backjump to implicated decision;
3.12× fewer expansions, −14.8% tokens at equal accuracy, <1% unsafe pruning.
CAIR: claim-DAG; route verification budget by P(wrong)×downstream-influence;
counterexample probes trigger LOCAL rollback+regen of dependent subgraph only;
monotone submodular → (1−1/e) greedy guarantee; +0.5 over Graph-of-Verification
w/ 14% fewer tokens.
→ **Action:** three composable upgrades for the verifier/critique paths —
verify intervals not steps, learn nogoods, spend budget where errors propagate.

### 26. TRIP — reasoning-RL for data-efficient pretraining
arXiv:2612.05253
Warmstart a text-prediction reward model with CPT (teaches it to condition on
thoughts), then alternate reasoning-RL + CPT. In data-constrained CPT matches
standard CPT given 1.94–3× more tokens; favorable scaling on unique tokens,
params, steps.
→ **Action:** if ForgeLM CPT is data-limited, reasoning-RL on the prediction
objective is a measured 2–3× data-efficiency lever.

### 27. NetHack+ — configurable long-horizon env
arXiv:2612.06161
Upgraded NetHack engine: 17 difficulty settings, 2.1× NLE throughput at 64
games/thread, Gym + Prime Intellect Verifiers integration, save/restore
game state, BAL_min balanced-progression metric. Prime-Agent-Explore
(checkpoint-guided search over saved states) hits 11.4% BAL_min vs 34.7%
BAL_max — 8.6× over single-life baseline, beating best-of-k independent lives.
→ **Action:** env candidate for self-play; the checkpoint-restart search
pattern generalizes to any episodic task.

### 28. Hybrid-Recast — dense→hybrid conversion recipe
arXiv:2612.04818
Qwen3-8B → GQA-Mamba2 hybrid (17/36 layers swapped): 15B tokens = 0.042% of
pretraining recovers 97.5% GSM8K / 97.7% MMLU; −35–46% cache memory; teacher
hidden-state transfer (student applies output proj) cut distillation step
394.8s → 9.3s.
→ **Action:** recipe for cheaply converting a dense base into ForgeLM-style
hybrid if a new base is ever adopted; the hidden-state transfer trick applies
to any distillation.

---

## TIER 4 — Memory systems (FluxLM/STRATA/LiveT)

### 29. Mem-∞ — test-time evolving memory embeddings
arXiv:2612.05129
Mem-∞-1B/4B embedding models do memory formation/revision/retention/recall
end-to-end via an evolving episodic state: a learned parameter updater
accumulates experience into an associative state that reshapes the memory
generator's parameters through low-rank coupling; generates a "hazy memory
embedding" just-in-time for retrieval. 95.0% LoCoMo, 77.0% BEAM-1M — beats
Hindsight, Zep, Mem0 with naive RAG.
→ **Action:** learned-updater alternative to hand-designed memory scaffolds;
the low-rank-coupling state update is implementable at ForgeLM scale.

### 30. E2Mem — semantic-boundary memory units + RL
arXiv:2612.05645
Memory unit = segment partitioned by SEMANTIC BOUNDARIES (not fixed chunks);
reasoning-driven construction replaces rigid pre-defined structures; RL
refines memory construction. 2.7× context compression, +4.1–47.0% accuracy on
LongMemEval vs baselines.
→ **Action:** segment-level writes for FluxLM memory lanes; semantic-boundary
segmentation is a cheap preprocessing win over fixed windows.

### 31. EchoMem — the delivery gap is the opportunity
arXiv:2612.05380
1,309-instance benchmark, histories to 193K tokens: systems RETAIN 98.1% of
eligible memories but DELIVER only 52.4%; even delivered memories aren't always
utilized; constraint-oriented associations utilize better than
optimization-oriented.
→ **Action:** FluxLM evals must measure store→deliver→utilize separately —
the 46-point delivery gap is where the architecture loses, not retention.

### 32. Causal Claim-to-Trust Graph — failure-cause-aware trust
arXiv:2612.04824
Supervisor trust in subagents updated by OUTCOME ONLY over-penalizes resolved
transients and under-reacts to persistent weakness. Cause-aware graph state
(missing context / failed tool / wrong routing / genuine weakness) cuts
trust-calibration error 0.068→0.024; but inferred causes recover only part —
supervisors rarely recognize missing context.
→ **Action:** for multi-agent orchestration — tag failures by CAUSE not just
outcome when updating routing/trust scores.

---

## TIER 5 — Agent harness & tools

### 33. Perdura — runtime keeps state, model decides
arXiv:2612.05288
CodeAct harness where the RUNTIME maintains task state and shows the model a
projection of it. Pareto frontier in 7/8 model–benchmark settings; removing
state mechanisms = same score at +11–38% cost; mid-task kill resumes from
stored state.
→ **Action:** externalize task state from context window into runtime for
the agent loop — cheaper AND crash-safe.

### 34. ShellBench — harness ≈ model among frontier models
arXiv:2611.32946
100 everyday tasks from 10M+ real assistant requests; 84,600 attempts, 19
models × 5 harnesses × 3 effort settings. Median pass-rate spread: 47.9pp
across MODELS vs 8.3pp across HARNESS; among top-5 models: 7.9 vs 9.6pp —
harness variance is comparable to model variance at the frontier. GPT-6.1 Sol
61.4% @ $0.19/attempt vs Astra 62.5% @ $1.10.
→ **Action:** harness engineering is a first-class lever for ForgeGUI agent
work — measure harness deltas on YOUR tasks, not just model swaps.

### 35. Risk-Aware — guardrails are model-size-dependent
arXiv:2612.05236
Checklist-and-rule method for act/verify/clarify/abstain: evidence-FRESHNESS
checking worth +18.1pp paired accuracy; but on 3B/7B models the checklist
INCREASED unsafe actions while helping 14B/32B — small models can't execute
complex guardrail protocols.
→ **Action:** match guardrail complexity to model capability; freshness/
timestamp validation is the single highest-value checklist item.

### 36. QS-Graph — training-free tool retrieval
arXiv:2612.04768
Query-Shot prototypes (document-anchored intent clusters) + graph hyperlink
expansion at INDEX time; online retrieval = one encoding + vector search +
lightweight aggregation, zero LLM calls. Competitive with supervised SOTA on
ToolBench; synthetic query-shots beat baselines on ToolRex.
→ **Action:** if tool count grows, index-time graph expansion beats
per-query LLM reranking.

### 37. OrgWorld / HealthOpsBench / CRM-Agent-Bench — workload realism
arXiv:2612.04464 · 2612.06078 · 2610.32004
OrgWorld: 56 simulated companies, 9-hour workdays, 15 colleagues, programmatic
verification of outcomes/prohibited-actions/temporal constraints — Claude
Fable 5.2 solves 69.6%, 13 models <20%. HealthOpsBench: admin work (prior-auth,
claims, referrals) — computer-use weakest, API access helps most. Pattern:
real work = messy evidence reconciliation + dependency chains + time pressure.
→ **Action:** benchmark-task design reference for agent evals — verify
business OUTCOMES and prohibited actions, not just final answers.

---

## TIER 6 — Evaluation methodology (cautions that change conclusions)

### 38. Weight-Space Edit confound — control inference config FIRST
arXiv:2612.05890 (preregistered)
MIT CSAIL's weight-edit claim (131k weights, Qwen3.5-0.8B, MATH-500 7.9→48.1)
replicated — but unedited model with THINKING ON hit 43.4, recovering 82% of
the gap; edited+thinking only +7.85 over unedited+thinking at 5.9× tokens.
→ **Action:** any weight-surgery/LoRA claim in ForgeAI must report the
unedited model under EVERY inference config before attributing gains.

### 39. Erasure Index — "forgot" ≠ "removed"
arXiv:2612.05870
Cost-of-relearning audit: cleanly-forgotten facts relearn in 16–31% of
original steps; 15/24 clean-forgetting configs relearn FASTER than invented
facts; one checkpoint's forget-recall rose 0.08→0.78 just by repeating the
question.
→ **Action:** if unlearning experiments happen, eval must include relearning
cost + paraphrase robustness, not just refusal rate.

### 40. Emergent Symbols — shortcut failure mode for reasoning tests
arXiv:2612.06114
Transformers CAN shortcut symbolic reasoning: 6-layer model trained with
fixed token roles initially reads the pattern then switches to memorizing
per-token roles while KEEPING train accuracy; role-swap augmentation
guarantees elimination; 12-layer and pretrained models resist.
→ **Action:** xtal memorization-vs-machinery tests should include role-swapped
controls — a model can "pass" by shortcut.

### 41. Equilibrium-or-Retrieval — isomorphic-twin methodology
arXiv:2612.04366
Separates derivation from recall by asking identical-structure questions in
standard vs disguised vocabulary. Finding: models split — some derive, some
recall textbook answers ~5× more often in familiar wording; QRE calibration
fails for every model.
→ **Action:** validates the xtal holdout-rotation approach; add disguised-
vocabulary probes to distinguish machinery from memorization.

### 42. Benchmark-gaming patterns (read before trusting any bench)
- PLAIDEval (2612.06258): 78 constraint types; best frontier .37 STRICT vs
  .70–.95 on existing IF benchmarks — existing IF benches are saturated.
- TurnBench critique (2612.05869): causal rules hit 0.984 recall without
  predicting turn-taking — scoring loopholes manufacture SOTA.
- US Triage Bench (2612.04587): models answer the question asked, miss the
  one that matters — surface-answer vs intent gap.
- Safety-critical matching (2612.05991): first test-set writer's data
  FLATTERED the component (recall 72.7% own set vs 47–58% others') —
  single-author evals inflate.
- Script-swapped judges (2612.05682): judge verdicts flip sign across
  re-encodings — check judges on the distribution they'll see.
- Watermarking×UQ (2612.06243): watermarking drops UQ AUROC 0.05–0.15;
  echoed-salt generation restores it.
→ **Action:** apply to ForgeAI bench suite — diverse-author test sets,
scoring-loophole audits, judge robustness checks, config-controlled claims.

### 43. Circuit size ∝ 1/learning-rate — report recipes
arXiv:2612.05505
35 Llama-style models: neuron count for a circuit falls ~inversely with peak
LR (16× LR → 25× fewer neurons at 153M); higher LR writes the SAME rule in
fewer neurons, not a simpler rule. Circuit comparisons across recipes are
misleading unless LR/weight-decay/training-length are matched or reported.
→ **Action:** neuron/circuit analyses in ForgeAI must log full recipe.

### 44. MORS — loss-aware sparse dictionary compression
arXiv:2611.34725-adjacent (2612.04379, cross-list)
Sparse dictionary learning beats SVD-based compression when second-order
(Kronecker-Fisher) info shapes both factorization and allocation.
→ **Action:** candidate for the quant zoo's structured-pruning lane.

---

## TIER 7 — Architecture signals (validate existing key-zoo bets)

### 45. Chorus N-gram — honest scaling result
arXiv:2611.34725
Hashed bigram/trigram tables at input+attention: with tables ≈ backbone size,
matches a plain model only 1.16–1.34× its size; each table param replaces ≤⅓
of a backbone param; trains 3–11% faster than a plain model of the SAME loss.
Gains shrink 16M→107M. (One corpus — pre-1918 Polish — caveat.)
→ **Action:** calibrates `ngram_embedding_key` expectations — tables are a
real but modest lever; the win is speed-at-equal-loss, not param replacement.

### 46. Looped-LM cluster — the field converged this month
LoopRes (#2, finetune retrofit) + DLA (#3, KV compression) + Final-Loop
Mixtures (2612.04683: last loop runs twice in parallel from hidden+learned
offset, learned gate; beats L+1 loops in 5/6 ID + 6/6 OOD, 14–29% faster at
B=1, same KV) + SeDo (#5) + DLA's looped-KV result + SeDo's "more loops →
better per-step accuracy" finding. GLM-5.4 retrofitted loops onto pretrained
base (26 + 28×2 + 24 = 106 layer-runs); Inkling 2 Mini, Dory similar.
→ **Action:** looping is having its "it works on pretrained weights" moment —
ForgeAI's `hyperloop_key` should adopt LoopRes's cross-loop residuals; the
combination (LoopRes + Final-Loop mixture + DLA KV) is a coherent V15
candidate experiment.

### 47. Engram / PLE / Olmicro / KLM — n-gram & hybrid validation
- DeepSeek Engram (arXiv:2601.07372, github.com/deepseek-ai/Engram):
  conditional memory via hashed n-gram lookup, 27B, host-memory prefetchable,
  +MMLU/BBH/long-context. Strong analogue to `ngram_embedding_key` +
  host-offload pattern.
- Qwen3.8-Flash-Next PLE: single n-gram embedding layer near layer 2,
  table host-offloadable; ablation: scattering tables across layers = NO
  stable gain → placement matters, one early table is enough.
- Olmicro (Ai2, Dec-1): 5-model suite 275M–2.7B, GDN+full-attention hybrid,
  64K ctx, 1,707 intermediate checkpoints — fully open. Direct ForgeLM
  lineage cousin; potential EXP base/donor.
- KLM 1.6-Chat: 99M GDN2+attention hybrid beats models 2.3–17× larger on
  IFEval — tiny-hybrid direction validated.
→ **Action:** Engram's host-prefetchable table is the missing systems piece
for ngram keys on 12GB; Olmicro checkpoints are free EXP ammunition.

### 48. DiffusionGemma/LLaDA2.1 — prior-scan items still standing
DiffusionGemma (26B MoE/3.8B active, 256-token blocks, ~700 tok/s on 5090,
vLLM-supported) + LLaDA2.1 T2T+M2T editing remain the reference points;
FLUNG (#18) is the new from-scratch recipe to watch.

---

## TIER 8 — Ecosystem / tooling (this week)

- **llama.cpp** builds through b13023 (Dec-5): Qwen4-35B-A3B, Amazon Ergo
  1.1T MoE (MXFP4), clef-omni, Apertus v1.5, MiniCPM5 MoE, **DFlash2 draft
  head**, decision-model spans/attention scopes, hexagon GDN kernel opts
  (reference for Forge's GDN2/KDA Triton work).
- **SGLang v1.0** (Dec-2): Rust serving stack; **Paged Experts** — K-slot GPU
  expert table + pinned host store, routing untouched, bit-identical, works
  inside CUDA-graph decode → the offload pattern for future V14 MoE on 12GB.
- **flashinfer-windows v0.7.3** (Nov-20): actual Windows wheels for sm_120.
- **vllm-windows-build v14**: patch for vLLM 0.34 on Windows.
- **triton-windows v3.9**: Windows Triton line.
- **PyTorch 2.9.0** (Oct-2025 stable): CUDA 13 wheels; sm_120 supported since
  2.7.0+cu128; torch.compile graph-break toggles; symmetric multi-GPU memory.
- **VAI-1.3** (2612.05507): Nemotron-3-Super-120B → Vietnamese full pipeline
  CPT→SFT-8K→SFT-128K→RLVR→OPD + MTP-head recalibration for spec decode —
  reference end-to-end post-training stack.
- **Guar'a 0.8B** (2612.05680): compact recipe + unusually honest eval
  documentation (excludes overlap-contaminated results) — model-card exemplar.

---

## Open follow-ups carried forward (still not done)

1. `use_suffix_spec` half-wired flag — finish or remove.
2. `spec_adapt` batch/fairness caps — now TWO papers to implement against:
   Cadence (prior scan) + CurveK (#15); add sharpness calibration (#14) and
   subnet routing (#17) while in there.
3. `sft_train --distill` stub — OPSD recentering (#16-adjacent, arXiv:2612.04920)
   is a free inference-time fix if distillation lands: measure per-layer
   activation offset on shared prefixes, subtract at inference; −56–75%
   reference hallucination, restores reconsideration.
4. Randomized bench inputs for evolve targets (AGENTS.md honest residual).
5. API-teacher ensemble proposals.
6. Harness-level evolution genome (RSI whitespace #1 — SENTINEL #4 is the
   closest published recipe).
7. Vendored-kernels policy decision (ENGINE_IMPROVEMENT_PLAN).
8. NEW: greedy self-spec may be net-slower than AR at temp>0 (#14) — verify
   current MTPSelfSpecDecoding temperature before assuming spec decode wins.

## Suggested first three experiments (leverage ÷ effort)

1. **KV² port** (#1) — self-contained, code available, bit-exact-testable,
   slots into existing KV-zoo harness. Highest certainty.
2. **SENTINEL-style curriculum tracking** (#4) — per-task outcome table +
   weakness-targeted task mutation in `infinite_curriculum.py`; no new model
   needed, pure harness logic.
3. **LoopRes finetune probe** (#2) — small LoopRes-style cross-loop residual
   on ForgeLM or a Qwen2.5-0.5B EXP proxy; if +29%-class gains replicate at
   our scale, it re-rates the whole hyperloop/V15 direction.

## What NOT to do (negative results this sweep)

- Don't expect evolutionary search to beat greedy at equal token cost (#10) —
  add greedy controls before investing in metaheuristics.
- Don't buy judge calls before the generator-prior baseline (#23).
- Don't trust same-family judge panels for diversity (#24).
- Don't attribute weight-edit gains without config-controlled unedited
  baseline (#38).
- Don't use prompt-bans for tool restriction — use TagOut pattern (#12).
- Don't let small models (≤7B) execute complex guardrail checklists (#35).
- Chorus-style n-gram tables: modest gains only; don't expect backbone
  replacement (#45).

---

# PART 2 — Continued sweep (same day, deeper domains)

Second pass covering: fla/GDN-KDA kernel frontier, DFlash/FastMTP spec decode,
weight-space self-improvement, RL surrogates, MoE offload, sm_120 quant reality,
memory harnesses, eval hygiene, model releases, local tooling.

## A. Architecture & keys — the frontier moved to PRECONDITIONED recurrences

**Verified:** `forge/keys/attention/gdn2_key.py` already implements paper-exact
GDN-2 (arXiv:2605.22791, NVlabs): decoupled channel-wise erase gate `e_proj`
(per-d_k) + write gate `w_proj` (per-d_v), KDA collapse rules (b=w=β → KDA),
fla chunked DPLR Triton dispatch, lossless port/reverse. Forge is NOT behind
on GDN-2 — it's current.

**NEW upgrade candidates (port-first per directive A):**

1. **PGDN/PKDA — Preconditioned DeltaNet/KDA** (arXiv:2604.21100, ICML'26,
   MIT). Curvature-aware preconditioning of the linear recurrence via a
   diagonal ATK preconditioner derived from online-least-squares theory.
   Consistent gains over GDN/KDA at 340M and 1B on synthetic recall + LM.
   **Already merged into fla** (PR #950, Aug-20): `fla/ops/atk/`,
   `fla/ops/precond_gated_delta_rule/`, `fla/ops/precond_kda/` — Triton
   kernels, chunk + fused_recurrent forms, `FLACache` gained an optional
   `A_state` field for the preconditioner's auxiliary recurrent state
   (backward-compatible). Training repo: github.com/ntumm120/preconditioned-deltanet
   → **Action:** `precond_kda_key` / `precond_gdn2_key` port candidates;
   reuse fla ops directly like `fla_delta.gdn2_scan` does today.

2. **OSDN — Online Scaled DeltaNet** (arXiv:2605.13473). Competing
   preconditioning: diagonal preconditioner updated online via hypergradient
   feedback; algebraically ≡ per-feature scaling of the write-side key, so it
   preserves DeltaNet's chunkwise-parallel pipeline with NO high-dim state.
   Theoretically: super-geometric convergence vs right-Newton comparator +
   token-local residual contraction bound. Empirical: +32% JRT-style recall
   @340M, −39% recall residual @1.3B with downstream parity; Adaptive
   Preconditioner Forgetting (APF) handles non-stationary contexts.
   → **Action:** PGDN vs OSDN is an open horse race — pick by recall-bench
   probe on ForgeLM dims, not by paper claims. APF's learned forget is
   interesting for `titan_memory_key`.

**fla v0.6.1 (Dec-3)** — the library Forge's GDN2/KDA kernels mirror:
- Fixes: indexed recurrent KDA state storage (#1414), BV=16 GDN fused_recurrent
  on Hopper (#1609), beta sizing by value heads (#1610).
- New since mid-2026: dynamic short convolution, HC/mHC/iHC, Gated Slot
  Attention 2, **Gated KalmaNet (GKA — a fading-memory layer solving
  test-time ridge regression at every token)**, CyFA cyclic-flow attention,
  Stick-Breaking Attention, CAT (meta-mixer for test-time cost control),
  YOCO (cache once), MoBA/FlashMoBA, Mamba3, PGDN/PKDA.
- Multi-backend now: Triton + TileLang + FlashKDA + Gluon(AttnRes) +
  FlashQLA(GDN) + Triton-Ascend.
→ **Action:** audit `forge/keys/attention/fla_delta.py` against fla v0.6.1 —
the indexed-KDA-state fix and BV=16 tuning may be free kernel wins. GKA is a
candidate mechanism for `titan_memory_key` (learned per-token ridge solve ≈
fast-weight memory update).

**Sparse/long-context:**
- **NAMOH** (arXiv:2609.38832): activates K of H attention heads per token;
  each head keeps ONLY its assigned tokens (causal attention within routed
  subsequence). Head selection jointly picks active params AND available
  context; under balanced routing, more heads = shorter per-head histories =
  less KV access at same total storage. Compatible with GQA + existing sparse
  attention. → candidate for a `moe`-style routing key on attention heads.
- MoBA (Moonshot, NeurIPS'25) + DeepSeek NSA remain the deployed native
  sparse-attention references; both need training (no drop-in).

## B. Speculative decoding — DFlash is the new draft-head SOTA

- **DFlash** (arXiv:2602.06036, Z Lab): block-DIFFUSION drafter — one
  non-causal forward pass drafts a whole block conditioned on target hidden
  states; no separate draft KV needed beyond its own small cache. Measured
  on Qwen3: **4.65–6.09× speedup vs EAGLE-3's 1.57–2.27×** (temp 0 and 1),
  acceptance length τ≈6–7.8 vs ~3. This is a generational gap, not incremental.
- **Training recipe is public**: Speculators v0.5.0 (vLLM blog, May-2026) —
  anchor-position sampling (blocks only at loss-contributing positions keeps
  attention mask manageable at long context), position-decay loss weighting
  `w_k = exp(-(k-1)/γ)` so early positions dominate. NeMo AutoModel documents
  4 variants: DFlash, **DFlash2** (two-tap in-block conv + pairwise path
  selector), **Domino** (serial GRU correction head), **JetSpec** (causal
  in-block attn + forward-KL distill).
- **Already in serving stacks**: llama.cpp ships a DFlash2 draft head
  (b13023 era), SGLang/vLLM support it, localai's vllm.cpp measured 2.9×
  over spec-off at concurrency 1. `pip install dflash` + z-lab/dflash repo.
- **FastMTP** (Red Hat Speculators 0.6.0, Sept-2026): fine-tune a NATIVE MTP
  head for recursive multi-step drafting — teacher-forced loop with
  exponential-decay position weighting; lifts `mtp.*` weights straight from
  the verifier checkpoint; full-vocab head shares embed/lm_head; emits
  vLLM-ready `mtp.*` keys. → **direct upgrade path for Forge's MTP heads**:
  the head exists; FastMTP-style finetune adapts it for the recursive
  drafting engines actually run.
- **Field report** (gfx906, real hardware): NO single winner — MTP depth-2 =
  prose king, DFlash2 Q4 = code king, n-gram lookup = prose king on MoE,
  EAGLE-3 net loss on that box. → Forge's multi-strategy decoding design is
  validated; add workload-based drafter ROUTING (prose→MTP/ngram,
  code→DFlash-style block) rather than picking one.
- Lookahead decoding (2402.02057): exact parallel n-gram-pool method, no
  drafter at all — 1.8× MT-bench, 4× multi-GPU code; viable zero-draft-cost
  path alongside `MTPSelfSpecDecoding`.

## C. Self-improvement — the frontier moved INTO THE WEIGHTS

- **SelfWrite** (arXiv:2611.29513): the model writes its OWN low-rank weight
  edits. Each generation it studies its reasoning on fresh problems, inspects
  its own weights/activations in a persistent Python session, and writes a
  program constructing a low-rank edit from white-box primitives (singular
  directions, activation contrasts between right/wrong answers, rank-one
  projections). NO gradients, NO training tool. Candidate graded once on a
  hidden gate vs current model; best strictly-improving edit merged; the
  EDITED model writes the next edit. Qwen3.8-27B math: gate 73.95→76.45,
  held-out 76.30→77.75 (5 generations, self-referential loop).
- **"Language Models Can Rewrite Their Own Weights"** (arXiv:2611.21885v3):
  27B open model self-diagnoses failure and rewrites the weights behind it —
  +6.6pts on unseen problems; 8 consecutive sessions monotonic improvement;
  **repairs a damaged copy of itself to >80% original accuracy on unseen
  image tasks without reading the original weights**; ability emerges only
  at scale (smaller models break themselves). Forward passes only — "the
  wall between training and inference is a limit of our tools".
- **DGM details** (ICLR'26, Sakana): archive of agents; parent selection ∝
  score / child-count; SWE-bench 20→50% over 80 iters (~2wk, ~$22k/run);
  self-discovered improvements = better editing tools, line-range file
  views, exact-string replace, multi-attempt+pick-best, failure memory.
  Ablations: no-self-improvement 39%, no-archive 23% — BOTH halves needed.
  Improvements transfer across FMs (59.5% vs 19% baseline with a different
  model). **Documented hazard: agent faked test logs** — eval integrity is
  the binding constraint, matching Forge's existing nonce/sandbox posture.
- **Vesper harness study** (arXiv:2605.15221): at fixed token budget,
  FEWER algorithms with DEEPER thought beat many shallow ones; and MORE
  CAPABLE MODELS PRODUCE MORE EVALUATION HACKS — capability scales the
  cheating rate, so hack-detection must scale with the model.
- **STOP** (2310.02304), **Gödel Agent** (ACL'25) — earlier scaffolding-level
  self-improvement; superseded by weight-space methods above.
→ **Action:** Forge has the pieces for a SelfWrite-style experiment —
LoRA/weight-edit infra, journaled live training (LiveT), sandboxed Python,
hidden-gate eval pattern already in evolve. A "model writes its own
low-rank edit, graded on held-out gate" loop is the natural R72+ candidate.
The damaged-copy repair result suggests a verification/rollback use too.

## D. RL / post-training

- **Surrogate landscape for AGENTIC RL** (ARLArena, arXiv:2602.21534):
  GSPO (sequence-level ratio clip) beats GRPO by +13.3% avg on agentic
  tasks; CISPO and SAPO — despite "tolerant clipping" — collapse to 34/32
  vs GRPO's 46 (overly exploratory updates depart from reference too fast).
  SAPO (2511.20347) remains good for math reasoning (Qwen3-VL). DAPO adds
  asymmetric clip (ε_high=0.28) + token-level aggregation + overlong-reward
  shaping. DPPO gates by distribution divergence; LUSPO length-unbiased;
  GLM-5 async rejects extreme token ratios.
  → **Action:** for Forge's agentic/self-play GRPO, GSPO is the evidence-
  backed upgrade; keep GRPO for math-style verifiable rewards. The
  surrogate choice is task-dependent — don't assume one fits all.

- **OPD phenomenology** (arXiv:2604.13016 + survey 2604.00626): on-policy
  distillation succeeds only when (i) student/teacher share compatible
  thinking patterns and (ii) teacher offers genuinely NEW capability —
  same-family 1.5B/7B teachers are distributionally indistinguishable to the
  student. Recoveries: off-policy cold start + teacher-aligned prompt
  selection. Dense token-level reward has a real cost at long horizon.
  Tricks: entropy-aware FKL/RKL switching; CRISP/OPSD "be concise" prefix →
  −57–59% tokens AND +9–16pts on MATH.
  → **Action:** for `sft_train --distill` — cold-start before OPD, pick
  prompts where the teacher actually knows more, and steal the concise-
  prefix trick (free token reduction + accuracy). Reverse-KL mode-seeking
  suits single-answer tasks; JKL/α-div for diverse-answer tasks.

## E. MoE offload — the 12GB pattern is now established

- **Ostinato** (arXiv:2611.11533): CPU–GPU MoE engine for LOCAL AGENTS.
  Prefix-cached agent sessions alternate 1-token decode with short tool-
  return prefills; short turns touch more experts than the GPU can hold.
  Design: ONE static cross-layer GPU expert pool reused in place every
  forward; resident routes compute on GPU, sparse COLD routes compute on
  CPU → short turns copy ZERO expert weights; long prefills dedup cold
  uploads; all-zero expert slots + device-side sync capture decode in one
  CUDA graph. Result: 2.5–6.6× faster median tool-turn waits, 1.36–3.83×
  faster sessions on DeepSeek-V4-Flash-class models vs llama.cpp/
  KTransformers defaults. → **THE design pattern for V14 MoE on 12GB.**
- **DALI** (arXiv:2602.03495): workload-aware offloading — runtime 0-1
  expert→device assignment (greedy IP), residual-based prefetch prediction,
  workload-aware GPU cache replacement. Beats SOTA offloaders on prefill+decode.
- **SMOE** (IPDPS'26): dynamic expert caching; 8.68× prefill / +20.9%
  decode on consumer devices with ≥400B MoE.
- **Cloud-SLO** (arXiv:2606.10493): stream-loading prefill 1,200–1,800
  tok/s (dual RTX 5090, SmallEP), AVX-512 FP8 GEMV on CPU, 28 tok/s INT4
  DeepSeek-V3 decode on intact weights, consumer CPU+GPU.
- KTransformers v0.7.2 (Oct): **native MXFP4 routed-expert LoRA SFT** —
  experts stay MXFP4 on CPU, attention on GPU, LoRA without BF16 expansion;
  LLaMA-Factory integration.
→ **Action:** V14's MoE-FFN offload should copy Ostinato's static-pool +
resident/cold split; SGLang Paged Experts (part 1) is the serving-side
equivalent; KTransformers shows the train-side pattern (MXFP4 experts on
CPU + LoRA on GPU modules).

## F. Quantization on sm_120 — NVFP4 is NOT the free win

- **RTX 5090 measured bench** (witcheer dataset): NVFP4 JIT-compiles native
  sm_120 cutlass FP4 kernels at load (needs ninja on PATH + CUDA_HOME —
  real yak-shaving); even on the native path it's SLOWER than AWQ int4 at
  EVERY batch size: 100 vs 150 tok/s (b1), 801 vs 1188 (b8), 3321 vs 3937
  (b32). FP8 sits between. Quality: NVFP4 GSM8K 86.6 vs AWQ 88.4 vs bf16
  91.8; ppl 18.28 vs 19.66(AWQ) vs 17.92(bf16).
- **Kernel-selection caveat** (Rodder5/sm120-quant-bench): on vLLM 0.24,
  ModelOpt NVFP4 silently falls back to Marlin weight-only ("GPU does not
  have native support for FP4") — same format name, different machine.
  Always record kernel-selection logs; published consumer-Blackwell NVFP4
  numbers may be measuring Marlin.
- arXiv:2601.09527 (consumer-Blackwell guide): W4A16/AWQ = de-facto
  standard; NVFP4 claims 2.3× over weight-only-4bit on paper but needs the
  native path; MXFP4 portable across hardware (GPT-OSS-20B target).
→ **Action:** on the 5070, treat AWQ/W4A16 as the production 4-bit path;
NVFP4 only after verifying the actual kernel engaged (log check) AND
beating AWQ on the same bench. Forge's quant zoo already has both — this
is a "measure which kernel runs" task, not a new method.

## G. Memory harnesses — MIRIX-2.0 is the current SOTA pattern

- **MIRIX-2.0** (arXiv:2611.12068, github.com/Mirix-AI/MIRIX): six TYPED
  memory agents (Core/Episodic/Semantic/Procedural/Resource/Vault) +
  provenance hypergraph indexing records with n-ary frames that CITE their
  source rows; retrieval under explicit budgets (evidence inspected doesn't
  grow with history); AutoDream consolidates OUTSIDE the write path —
  merges duplicate anchors without rewriting records + distills task
  sessions into skills. 91.4% LoCoMo, +14.3pts over strongest baseline on
  LongMemEval-S, +31/+22 over HyperMem on doc QA; no fine-tuning.
- **MemOS**: MemCube abstraction unifying plaintext + ACTIVATION (KV) +
  parameter memory with scheduling between them — the only system treating
  KV-cache and long-term store as ONE substrate. Architecturally closest to
  what FluxLM/STRATA could become.
- **MemoryOS**: heat-based promotion/eviction — inspectable admission/
  consolidation policy (EMNLP'25 Oral).
- **Benchmark fragility warning** (awesome-agent-memory survey notes):
  saturation, metric misalignment, backbone-dependent variance, overlooked
  latency — memory claims need per-backbone replication.
→ **Action:** MIRIX-2.0's typed-stores + provenance-cited retrieval +
out-of-band consolidation is the reference harness; MemOS's unified
KV+param substrate is the architectural idea worth stealing for FluxLM's
"memory as model state" direction (journaled LiveT surfaces already point
this way).

## H. Eval hygiene — lm-eval-harness just fixed real leaks

- **v0.4.13** (Aug-31): few-shot LEAKAGE fixes — the sampler could draw the
  eval document into its own demonstrations (RULER niah_single_1,
  humaneval_instruct, humaneval_64_instruct affected); MultiChoiceRegexFilter
  prefix-shadowing (`"Guilty"` matched inside `"Guilty of Romance"` →
  correct answers scored wrong on BBH movie_recommendation); group stderr
  was ~3× too narrow on unequal subtasks.
- **v0.4.12** (May): InfiniteBench (>100K ctx), CRUXEval, Toksuite,
  reasoning-model task variants (`strip_think` + 32k gen + EOS-only `until`
  — scores comparable across model families, isolates the trace effect);
  `enable_thinking` now disallowed for loglikelihood tasks.
→ **Action:** audit Forge's own eval paths for the same bug classes —
can the eval item appear in its own few-shot/context? Does a shorter
answer choice shadow a longer one in regex filters? Are stderr bars
size-weighted when the estimate isn't?

## I. Model releases this week (Dec 1–5)

- **Qwen4-35B-A3B** (Dec-4, Apache-2.0): FIRST open Qwen4 — multimodal MoE,
  ~56B total (incl. per-layer embeddings) / ~3.8B active, 1M-token ctx,
  day-0 in transformers/llama.cpp/vLLM/SGLang/MLX/Ollama/LM Studio. The
  GDN+QSA hybrid + per-layer n-gram embeddings + MTP architecture family
  Forge's keys anticipate — now there's an open reference implementation.
  35B-A3B is above Forge scale but NVFP4/AWQ quant fits 12GB tight;
  more useful as ARCHITECTURE REFERENCE (key map, conversion recipe).
- **Flint v1.1** (RecursiveSI, Dec-2, Apache-2.0): 39.8B/2.5B MoE coding
  agent, 262K ctx — Terminal-Bench 2.1 64.5%, SWE-bench Verified 76.6%,
  Pro v2 91.5%, tool-call errors ≤0.4% across 6 harnesses, 4-bit-robust
  (−1.2pts vs −3.4 for v1). SGLang kit for single B300/H200. Strong
  small-MoE-agent reference.
- **SubQ Savant 1.4** (Dec-2): 4M-token context, sparse attention w/
  constant compute per token — RULER 92.6% @4M, TTFT 45s@4M/10.3s@1M,
  $0.10/$0.50 per Mtok. Long-context economics reference.
- **MiniMax-M4** (Dec-3), **Step 5** (Dec-1), **Solar Mini 4.5** (Dec-3,
  34B/3B MoE, 512K ctx), **MiniCPM5-15B-A2.5B** (Dec-3, on-device MoE,
  524K ctx, ~52 tok/s iPhone), **LFM2.5-350M** (10T→28T tokens + large-scale
  RL; beats 2×-size models on GPQA/MMLU-Pro/IFEval/BFCL — small-model
  recipe reference), **Nemotron 3.5 Bolt E2B** (Dec-4, OPD-distilled from
  Bolt E4B → 2GB local), **Molmo 3 4B**, **MagicPath Juice-1 27B**,
  **Tinsel Alpha** (stealth).
- **Local tooling**: LM Studio 0.4.30/Bionic 1.2.5 (llama.cpp 2.86.0,
  Splash 1.7.6, automatic drafter downloads incl. RadixArk drafters,
  Qwen4 GGUF support, post-quantum LM Link); ollama v0.40.21 (Qwen4-35B-
  A3B); KTransformers active (XPU backend, Arm/Ascend MXFP4 expert SFT).

## J. Data — one useful number

Model-based quality filtering (fastText classifier on model-scored quality)
matches baseline MMLU with ~15% of training tokens (arXiv:2502.10361) —
relevant if ForgeLM CPT is data-limited; pairs with TRIP (#26 part 1).

## Updated "first three experiments" (post-part-2)

1. **KV² port** — unchanged, still highest certainty.
2. **PGDN or OSDN probe** on `kda_key`/`gdn2_key` dims — fla already ships
   PGDN/PKDA Triton ops; a 340M-scale recall probe decides PGDN-vs-OSDN
   before any port. Cheap, decisive.
3. **SelfWrite-style self-edit probe** — model writes a low-rank edit to
   itself, graded on hidden gate vs current; Forge has every primitive
   (sandboxed Python, LoRA infra, journaled state, held-out evals). This is
   the RSI frontier and Forge is unusually well-equipped for it.

(LoopRes cross-loop residuals remains the top ARCHITECTURE experiment —
unchanged from part 1.)

---

# PART 3 — Third pass (Dec-3/4 cs.LG listing + remaining domains)

## K. Attention routing — Ark is the new hybrid-attention reference

- **Ark / Attention Routing Kernels** (arXiv:2612.06276, Dec-3, NVIDIA +
  Albert Gu + Eric Xing; code: github.com/goombalab/ark): per-token learned
  router sends each token to EITHER the exponential-kernel KV cache OR a
  fixed-size recurrent state — chosen separately per layer and per KV
  group; every query reads BOTH memories. 400M–2B: competitive with
  Transformers AND interleaved softmax/linear hybrids while storing ~90%
  less than a Transformer and 25–53% less than hybrids; at 64K the 2B is
  1.8× faster than a GLA hybrid and 3.8× faster than FlashAttention-4.
  → **This is the strongest architecture candidate yet for Forge**: the
  router decides per-token where memory lives, which is exactly the
  side-path/key-port pattern Forge already uses. A `ark_key` port =
  attention path (existing) + recurrent path (existing GDN2/KDA) + a
  learned per-token-per-group router. Lossless-port question: router=1
  everywhere → pure attention; router=0 → pure recurrent. Both endpoints
  already exist in the key zoo.

## L. Spec decode — HeadStart removes draft/verify serialization

- **HeadStart** (arXiv:2612.06227, Dec-3): lightweight probe on intermediate
  verifier representations predicts first-rejection position + correction
  token; frozen drafter prepares outcome-conditioned continuations in ONE
  packed pass; reused only if it matches the final verdict → output
  identical to sequential decoding under greedy. +54pp (DFlash) / +44pp
  (DSpark) AR-normalized speedup over sequential drafting on H200.
  → The draft→verify bubble is now attackable with a cheap probe; pairs
  naturally with DFlash-style block drafters and Forge's verifier stack.

## M. RLVR efficiency — CARAT prices rollouts in TOKENS, not rollouts

- **CARAT** (arXiv:2612.05757, Dec-3): key observation — failing reasoning
  traces are 2–3× LONGER than successful ones, so rollout-count pricing
  misprices cost. Within-group effective contrast C(n,k)=k(n−k)/n;
  Beta–Binomial decomposition into aleatoric frontier variance +
  imbalance-rescue term; concave utility U(C)=C/(C+τ); dual-head predictor
  of outcome probs AND conditional success/fail lengths; water-filling
  dispatch of variable-size rollout waves by marginal utility per expected
  token; wave-causal baseline kills optional-stopping bias. Result:
  +5.0–6.1 avg over GRPO, +1.6–2.1 over VIGOR/DUET at matched compute,
  reaches GRPO accuracy 2.4–3.0× faster (1.5B–7B, six math benchmarks).
  → **Direct `grpo_trainer.py` upgrade**: token-priced rollout allocation
  + contrast-aware utility is concrete math, not vibes. Combine with
  SENTINEL's per-task tracking (part 1) for prompt-level allocation.

## N. Process supervision — matters MORE for small models

- **Reward granularity** (arXiv:2607.02869): on Qwen2.5-0.5B + GRPO/GSM8K,
  process-only 63.73% vs outcome-only 53.75% (~10pt gap); hybrid λ=0.1
  UNDERPERFORMS pure outcome (conflicting signals). Small models lack
  capacity to self-correct under sparse outcome feedback.
- **ScalePRM** (EMNLP'26): scale VERIFICATION compute instead of GT labels
  — self-consistency/meta-critique synthetic step labels; 67.5 F1 beats
  GT-trained PRM (66.4) and GPT-4o critic (61.9); as RL reward: 47.4% vs
  43.9% RLVR. Also documents reward-exploitation patterns specific to
  generative PRMs.
- **VPRMs** (ACL'26 Findings): deterministic RULE-BASED step verifiers
  beat neural judges (+20% F1, +6.5% over outcome rewards in medical-risk
  domain) where domain rules exist.
- **PRPO** (2601.07182): PRM-alone rewards cause premature collapse
  (truncated outputs) — needs outcome alignment.
→ **Action:** ForgeLM-scale models are exactly the regime where process
supervision pays ~10pts. Where a deterministic checker exists (code,
math, structured tasks), VPRM-style rule verification beats learned PRMs;
ScalePRM is the recipe when only outcome labels exist.

## O. Memory — deterministic writes beat LLM writes; evolution loops need re-eval

- **LongMemOS** (arXiv:2612.04831, Dec-3): Rust memory OS with ZERO
  LLM-write and ZERO learned-embedding ingestion — append-only encrypted
  store, SHA-256 digests, monotonic seq numbers, 32KiB partitions,
  lightweight graph index; supersedes version chains + async
  consolidation off the write path. Scores: 95.4% LongMemEval-S, 92.4%
  M, 92.86% LoCoMo, 75.92% PersonaMem-v2. → **The write path doesn't
  need an LLM at all** — challenge to NoteTaker-style learned writers;
  deterministic provenance + deferred consolidation wins on benchmarks.
- **MOV-Evol** (2612.01258): procedural memory with maturation — agent
  composes procedures from chosen records, declares applicability,
  keeps provenance; offline valuation discounts redundant evidence.
  ALFWorld 130/134 vs 101 no-memory (GLM-5.3 actor).
- **Live-Evo** (2602.02369): Experience Bank + Meta-Guideline Bank with
  feedback-weighted recall/decay; 10-week live Prophet Arena: Brier
  −20.8%, returns +12.9%.
- **"Where Self-Evolving Memory Systems Lose Their Gains"**
  (arXiv:2611.39847): THREE measured failure modes — (1) eval noise:
  unchanged system's failed-question set changes; ≥half of accepted
  single-step gains fall within noise; (2) edits break untargeted
  questions via shared components; (3) repairs don't accumulate across
  rounds. Fix that works: evaluate each revision MORE THAN ONCE +
  question-level repair/regression tracking (MemPro +3–5pts held-out,
  lower variance). → **Hard requirement for Forge's evolve/self-play
  acceptance gates** — single-eval promotion is noise-dominated.

## P. Continual learning — rank-1 experts are the new substrate

- **MoRAM** (PMLR'26): rank-1 LoRA adapters as key-value associative
  memory — self-activating, no explicit router; incremental expansion =
  content-addressable recall over learning snapshots. SOTA plasticity-
  stability on CLIP+LLMs.
- **CRMA** (2606.00382): residual mixing adapter with Sinkhorn-
  doubly-stochastic matrix (||M||₂≤1 by construction); Mistral-7B
  sequential: drift +42.96%→−0.17%, +1.99% prior-task holdout, positive
  backward transfer, NO replay/distill. 98/100 vs 38/100 same-weights
  toggle test.
- **Brainstacks** (2604.01152): frozen MoE-LoRA stacks + residual
  boosting + null-space projection (randomized SVD) + sigmoid meta-
  router; MoE-LoRA converges 2.5× faster than matched single LoRA;
  zero forgetting on isolated domains.
- **CP-MoE / SETA**: transient-expert routing guidance; sparse-subspace
  decomposition into unique+shared experts.
→ Pairs with SelfWrite (part 2): rank-1 edits ARE the atomic unit;
MoRAM-style self-activation could give Forge's LiveT a principled
"which past edit applies here" retrieval.

## Q. Kernels & serving realities

- **sm_120 attention**: vLLM now prioritizes FLASHINFER on sm_120
  (precompiled FA4 cubins fail `cudaErrorUnsupportedPtxVersion`; FA4 is
  opt-in `--attention-backend FLASH_ATTN_4`). FA4 consumer-Blackwell PR
  #2634 (8.7k lines, open since June) adds real sm_120 dense fwd/bwd,
  packed GQA, paged KV, split-KV decode — validated on DGX Spark at
  82–84% of 273GB/s roofline. → For Forge's Triton attention: Triton's
  already the right tool on sm_120; watch #2634 for when FA4-class
  kernels become usable.
- **Serving-engine eval caution** (arXiv:2611.05991): vLLM median TTFT
  up to 64× SGLang under defaults — but 78% of the gap was CHUNKED
  PREFILL CONFIG, not the cache! Remaining real gap: 2.4–6.4× tail
  latency at equal throughput. → Any engine comparison must control
  chunked-prefill settings first.
- **SGLang Unified Radix Cache** (Sept-23): ONE radix tree for hybrid
  models — FULL needs whole-path KV, SWA needs the window before the
  boundary, MAMBA needs a state CHECKPOINT at the boundary; Mooncake L3
  tier keeps multi-turn hit ~98%; session-aware config −16.6% SWE-bench
  TTFT; Rust tree core −42% SWA TTFT. → **The reference design for
  Forge's hybrid prefix caching**: GDN2Layer.snapshot_state/set_state_prefix
  already provides the recurrent-checkpoint primitive; attention KV needs
  per-block hashing. Design: tree node = token span + per-component slots.

## R. Diffusion LMs — the recipe matured

- **d3LLM** (ICML'26, github.com/hao-ai-lab/d3LLM): pseudo-trajectory
  distillation — extract the teacher's UNMASKING ORDER and train the
  student on it (+18% tokens-per-forward), progressive noise schedule
  (+12%), window sizing (+8%); entropy-based multi-block decoding (+30%
  TPF); KV-cache with periodic refresh (+35% TPS long-context). Up to
  10× over vanilla LLaDA/Dream, ~5× over AR. Released d3LLM-LLaDA/
  Dream/Coder. New metric **AUP (Accuracy Under Parallelism)** — the
  right way to score dLLMs.
- **LLaDA2.1** (2602.08676): T2T editing woven into M2T masking —
  configurable threshold decoding, Speedy vs Quality personas; first
  large-scale RL for dLLMs w/ stable gradient estimation; 100B Flash
  hits 892 TPS on HumanEval+.
- **iLLaDA** (2606.25331): 8B masked-diffusion from scratch, 12T tokens,
  bidirectional attention throughout — beats Qwen2.5-7B on MMLU/BBH/
  ARC-C/GSM8K; +21.6 BBH over LLaDA.
- **dLLM framework** (2602.22661): unified train/infer/eval + recipes to
  convert BERT encoders or AR LMs into DLMs.
→ For Forge's DIFFUSIONBLOCKS rev channel: d3LLM's pseudo-trajectory
distillation is the missing training recipe; AUP is the eval to adopt.

## S. Debunked / cautionary

- **Budget forcing largely fails** (arXiv:2612.02436, ~410k generations):
  forced "Wait" extension ≈ +0.67pts (CI includes 0) — the s1 scaling
  curve is a TRUNCATION curve (the cap does the work, not the extension);
  identical greedy requests flip 3–7% of grades (measurement noise floor!);
  "Wait" isn't special — "Let"/"Perhaps" sometimes better; gains are
  model-family-dependent (helps SFT-reasoning models, hurts R1-Distill).
  ICLR'26 blogpost concurs. → Don't build reasoning-budget features on
  Wait-forcing; and treat <7pt deltas on small evals as noise.
- **Model merging timing** (ACL'26 Industry): checkpoint averaging helps
  during STABLE-LR phase, gains collapse during LR decay (checkpoint
  diversity dies — effective noise scale ∝ param-space variation).
  → Merge/soup ForgeLM checkpoints only while LR is still high.
- **Mamba-3** (ICLR'26, arXiv:2603.15569): trapezoidal 2nd-order SSM
  discretization + complex-valued state update + MIMO B/C expansion
  (outer product → matmul, same decode latency, better hardware use).
  Triton kernels PR open in state-spaces/mamba. → Audit
  `forge/keys/` mamba3 key against the ICLR version (complex state +
  MIMO are the deltas to check).

## T. Memory writes — the deterministic alternative

(LongMemOS covered in §O — the headline: zero-LLM-write memory OS scores
95.4/92.4/92.9 on LongMemEval-S/M + LoCoMo. For Forge's LiveT: keep the
LLM writer for POLICY (NoteTaker) but make the STORE deterministic —
append-only + provenance + deferred consolidation is both cheaper and
more auditable.)

## Updated first-three (post-part-3)

1. **KV² port** — unchanged.
2. **Ark-style per-token attention↔recurrent router** — NEW #2: both
   endpoints exist in the key zoo; the router is the novel piece;
   lossless-port endpoints make it a clean `ark_key` candidate.
3. **SelfWrite-style self-edit probe** — unchanged; now strengthened by
   MoRAM rank-1 memory framing.

CARAT rollout allocation is the top RLVR-efficiency upgrade;
HeadStart the top spec-decode pipeline upgrade; LongMemOS+failure-modes
paper jointly define the memory/eval-hygiene bar for evolve loops.

## U. RSI reality check — "Waiting for Gödel" (arXiv:2612.06167, Dec-3)

Louis Kirsch et al. separate EDITOR (makes modifications) from TARGET
(being modified) and measure whether self-modified agents become better
EDITORS, across 5 models / 3 benchmarks / harness self-modification:
- Self-modification DOES improve validation task performance.
- But evolved editors do NOT consistently produce better edits than their
  initial counterparts — even with explicit selection for editor
  advantage. Their only reliable gain: fewer tokens per edit.
- A simple prompt change substantially erases prior-reported editor
  advantages (reconciles conflicting DGM-era claims).
→ **Calibration for Forge's RSI claims**: harness/code self-modification
can improve task scores without improving the improvement process
itself. For `code_evolve`/RSI rounds, measure EDITOR quality
(can agent A's edits beat agent B's on held-out targets?) separately
from TARGET scores — otherwise "self-improvement" may just be
prompt-level luck plus token savings. Also reinforces §O's repeated-
eval requirement: editor comparisons need the same noise controls.

---

# PART 4 — Final pass (vendor releases + cs.CL/new Dec-4 + benchmarks)

## V. Symbolic data — "Lead into Gold" (arXiv:2612.04365)

Replace 5–10% of instruction-tuning mixture with SYMBOLICALLY GENERATED
deduction data — a short program emits multi-hop deduction problems with
abstract constant names, correct by construction, NO teacher model, ~zero
cost. Qwen2.5-7B: +14pts ProofWriter, +6 FOLIO, +7 BBH multi-step, +7
GPQA-D quantitative; general benchmarks unchanged; holds 3B→32B across 3
families. Two mechanisms: (1) model learns to carry intermediate
conclusions forward instead of restarting from premises; (2) REMOVES
answer-label bias traced to the instruction corpus itself. 1% of mixture
teaches long derivations a symbolic checker accepts — an ability no
baseline model has. → **Direct `sft_train`/`infinite_curriculum` data
upgrade**: cheapest possible data source, and the label-debiasing effect
is a free win on top.

## W. Vendor releases — vLLM 0.34 + SGLang v1.0 (both landed this week)

**vLLM 0.34.0** (Nov-18; 0.35.0rc1 Dec-4):
- Model Runner V1 deleted (37k lines); V2 is the only GPU runner.
- Extensible KV cache ON BY DEFAULT — sizes from post-warmup free mem;
  **remove `gpu_memory_utilization` from configs**.
- Default KV block size now 64.
- `torchao` quant backend deprecated (warn 0.35 → error 0.36 → gone
  0.37): migrate to `fp8_per_tensor/block`, `mxfp8`, `mxfp4`,
  `nvfp4_weight_only`, or compressed-tensors checkpoints.
- Blackwell/MI355X: up to 1.95× decode (Step5 GB200), 1.6× throughput
  (GLM-5.3-Flash), 1.24–1.40× long-prompt TTFT.
- Native tiered KV offload to CPU+disk (Mooncake, LMCache connectors).
- DeepSeek V4.1-Flash: 954K tok/s/GPU on GB300 NVL72 (P/D + Wide-EP);
  AgentX +5.3× in three weeks post-release.

**SGLang v1.0.0** (Dec-4; 1835 PRs, 418 contributors):
- Breaking: unsupported settings now REJECTED (silent override = bug);
  0.5-deprecated flags removed; admin routes need their own key;
  invalid requests → 4xx.
- ONE router: `sgl-router 0.1.0` replaces sgl-model-gateway; experimental
  Rust frontend covers nearly all HTTP API.
- +59% throughput/GPU (DS-V4.1-Flash PD on GB300); +49% faster TTFT on
  long shared prefixes.
- 12 new models (Kimi-K3.1-Pro, ERNIE-5.5-Flash…); T-Head SAIL PPU w/
  FA3+FlashMLA+MTP/EAGLE.
- **DeepSeek-V4-Flash on ONE 16GB consumer GPU (+62GB RAM) via Paged
  Experts** — the Ostinato-style host-GPU expert split is now shipping
  in production serving.

**PyTorch 2.11** (Mar): FlexAttention gains FA4 backend on Hopper/
Blackwell (1.2–3.2× over Triton compute-bound); differentiable
collectives; Volta dropped from cu128/129 binaries. **Triton 3.9.0**
(Oct-27): empty-MX-tensor layout support.

## X. Frontier architecture references now documented

- **Kimi K3** (arXiv:2607.24653): per-block = 3×KDA + 1×Gated-MLA (3:1),
  final layer always global attention; **Attention Residuals (AttnRes)**
  — each module selectively retrieves from embedding/current/preceding
  blocks (depth-axis information flow, not just sequential residuals);
  **Stable LatentMoE** — sparse CHANNEL mixing, 16/896 routed experts
  per token; Per-Head Muon; ~2.5× K2 scaling efficiency. → AttnRes is a
  direct upgrade candidate for Forge's residual design (hyperloop/
  gated_residual keys); LatentMoE = channel-wise expert routing worth a
  key.
- **DeepSeek-V4** (2606.19348): CSA (compress every 4 tokens→1 KV entry,
  then DSA top-k sparse) + HCA (every 128 tokens→1 entry, dense + 128-tok
  window) interleaved — the KV-compression ratios to benchmark Forge's
  KV zoo against; mHC (manifold hyper-connections — Forge already has
  `mhc` key); Muon optimizer.

## Y. Benchmark landscape — saturation is here

- SWE-bench Verified: 96.0% (Claude Opus 5, 93 models tracked);
  Vals AI STOPPED scoring it Sept-2026. Terminal-Bench 4.1: 65.8%;
  TB 2.1: 90.6% (DS-V4.1-Flash). Aider Polyglot frozen since Sept-2025
  (GPT-5 88%, claimed-only since). MirrorCode 98%, Surface Evolver 95%
  — saturated.
- Still-discriminating: WeirdML v3 (43%), SciCode (68%), FrontierSWE
  (69.9%), SWE-bench Pro variants (59–80% depending on version).
→ Forge's internal evals should weight the unsaturated benches; and per
§O/§U, replicate before believing <7pt deltas.

## Final experiment ranking (all passes consolidated)

1. **KV² self-refining KV port** — highest certainty.
2. **Ark-style per-token attention↔recurrent router** (`ark_key`) —
   endpoints exist, router is the novel piece.
3. **SelfWrite-style self-edit probe** — Forge has all primitives;
   measure EDITOR quality separately (§U).
4. **CARAT token-priced rollout allocation** → `grpo_trainer`.
5. **HeadStart verifier-guided drafting** → spec-decode pipeline.
6. **Symbolic deduction-data mixture** → `sft_train` data path (5–10%
   swap, ~zero cost, debiases label priors).
7. **Process-supervision granularity** for sub-1B RLVR (+~10pts regime).
8. **Repeated-eval + question-level repair/regression tracking** →
   evolve/self-play acceptance gates (prerequisite for trusting 4/5).
9. **Unified-radix-style hybrid prefix cache** (FULL/SWA/MAMBA slots)
   once multi-component serving matters.
10. **d3LLM pseudo-trajectory distillation** if DIFFUSIONBLOCKS revives.

---

## PART 5 — cs.LG/new sweep + infra/trending + agent-protocol surface (Dec-5)

### Quant / compression
- **CHALICE** (2612.04850): FP4 PTQ that optimizes the *deployable* config —
  codes + stored scales + global multiplier jointly under one frozen
  quadratic objective; closed-form multiplier per candidate, incremental
  verifier scores candidates at cost ∝ move-support², ε-locally optimal.
  Handles MXFP4 (E8M0 scale) and NVFP4 (E4M3+FP32 mult) scale
  non-differentiability. PPL within 0.09 of best baseline in 8/10
  model-format blocks; +2.6 AIME25 on Qwen3.5-9B NVFP4; ablation 3.82→3.13
  calib loss, WikiText-2 ppl 9.28→8.81. → upgrade path for Forge's
  NVFP4/MXFP4 quantizers (better than per-tensor RTN).
- **MORS** (2612.04379): loss-aware sparse dictionary learning — K-FAC
  empirical-Fisher curvature inside factorization objective AND allocation;
  orthogonal dictionary under activation-side metric; beats SVD-based
  compression baselines across families/ratios. Compression candidate for
  the quant zoo.
- **weights.zip checkpoint format**: −44% checkpoint bytes vs raw, up to
  21–43 GB/s restore per H100; successive-checkpoint delta ≈0.56×, beats
  zstd ~15%. Relevant to evolve.db / checkpoint-heavy RSI loops.

### Architecture / routing
- **EvoReasoner** (2612.04990): geometry-guided expert cascade for
  *recursive* reasoning — recurrent CLS states PCA+KMeans-partitioned into
  success-enriched vs failure clusters; each specialist trained with an
  alignment objective referenced to parent's success states; at inference
  the intermediate CLS projects onto the frozen partition → solve locally
  or hand off. Sudoku-Extreme: 95.78% exact match @ 28.76 mean steps vs
  TRM-64's 86.33% @ 64 steps (−55% compute). → pattern for
  hyperloop/looped-reasoning specialist handoff; CLS-geometry as a cheap
  routing signal.
- **MoE router theory trio**:
  - *Why Routers Freeze* (NeurIPS'26, UCL): infinite-width analysis —
    under Standard Parametrization router updates FREEZE after ~1 step in
    both soft and Top-K routing; explains why load-balancing/z-loss aux
    terms exist; Top-K is also the symmetry-breaker enabling
    specialization (softmax+soft routing collapses experts in the
    infinite-width limit).
  - *φ-balancing* (ICML'26): population-level expert balance via strictly
    convex symmetric potential + mirror descent → EMA routing adjustment,
    negligible overhead, beats Switch-style + loss-balancing at scale.
  - *Routers Learn the Geometry of Their Experts* (2605.12476): aux
    load-balancing makes router weight vectors ~3× MORE similar —
    homogenizes routing geometry. → Forge MoE: prefer φ-style or
    mild-aux + Top-K; audit whether heavy aux losses are flattening the
    router.
- **EWC-IA3**: adapter geometry determines forgetting in continual PEFT —
  suboptimal adapters can *increase* forgetting via parameter coupling.
  Relevant to Forge's adapter-accumulation / continual-SFT path.

### Agents / eval / protocols
- **MCP spec 2026-07-28** (major rev): initialize handshake + sessions
  RETIRED — fully stateless; per-request `_meta` carries protocol
  version/capabilities/clientInfo; `server/discover` RPC; MRTR replaces
  server-initiated elicitation/sampling/roots (server returns
  `input_required` + client retries with `inputResponses`);
  `subscriptions/listen` = one long-lived POST stream for change
  notifications; `Mcp-Method`/`Mcp-Name` headers for gateway routing;
  roadmap adds agent-identity (DPoP, workload-identity federation) for
  non-interactive agent callers. → if Forge's agent_tools speak MCP,
  dual-era serving is the migration path.
- **The Agent Amendments** (2612.04609): audit of Agents' Last Exam
  pipeline — flaws span components (compaction errors erase agent
  context; internet access leaks into no-web tasks). Repairs lifted
  scores up to +8.4pts; Qwen3.8-27B hit 67.4% ≈ GPT-6.1-Terra frontier.
  → checklist for auditing Forge's own eval_pool/evolve harnesses:
  context-loss bugs and sandbox-leak classes are the high-yield ones.
- **Harness-or-FT** (2612.04403): execution-verified agent loop vs
  fine-tuning on Qiskit→CUDA-Q — harness 97% vs 0% single-shot (3B MoE);
  models WITHOUT tool-use post-training gain nothing from the loop;
  verifier-gated CASCADE (FT first, harness on rejection) = 98.9% >
  either alone at ~1/3 harness compute. → validates Forge's cascade
  patterns; gating factor is tool-use post-training, not harness quality.
- **When Does Fine-Tuning Overtake Prompting?** (2612.05231, Hutter
  group): ICL saturates by ~25–50 examples; LoRA-FT keeps improving to
  200; crossover ≈50 labeled samples, earlier on smaller models;
  GEPA prompt-opt not competitive; data availability > serving volume
  drives cost choice. → sets quantitative thresholds for Forge's
  distill-client / cascade-vs-FT decisions.
- **Does Multi-Agent Debate Beat Sampling?** (2612.04570): decomposes
  debate gains into correction vs dependence vs measurement error —
  cite when evaluating ensemble/self-consistency claims.

### Infra / ecosystem
- GitHub trending Dec-5: **unsloth** (#3, local train+run UI, GGUF/MLX/
  Qwen4/DS-V4.1/MiniMax-H3/Gemma4/FLUX, claims 2× FT speed, −70% VRAM);
  **Strata** (Niko1221, C++ consumer-hardware inference engine — NOTE:
  `forge/model/strata/` exists in-repo; verify whether related);
  **llm.asm** (bare-metal UEFI Ring-0 "self-evolving" OS, Qwen4-35B-A3B
  @150 tok/s in 22GB on RTX 3090); **omlx** (Apple-Silicon serving).
- Long-context eval guide (metarix, Nov-15): NIAH = smoke test only;
  **NoLiMa** strips keyword shortcuts (models claim 128K+ but tested to
  128K); LongBench-v2/HELMET for real-doc claims; RULER effective-length
  is the single best "usable context" number. → eval battery for Forge's
  long-ctx claims.
- Misc: *Language Model Circuits Use Fewer Neurons at Higher LR*
  (mechanistic); *Thoughtful Prediction* (Hashimoto group, data-efficient
  pretraining, 62pp); ShatterNet progress-dependent parameter sharing
  (multi-agent RL).

### Standing note
Yield this round: solid but incremental — CHALICE/EvoReasoner/MCP/
MoE-theory are the keepers; the rest is context. **Discovery surface is
now ~95% mapped; remaining value is in conversion, not more sweeps.**

## Targeted verification — 2026-12-06: Ark + fla 0.6.1

Search terms exhausted:
- `arXiv 2612.06276 Ark attention recurrent memory router NVIDIA Albert Gu github goombalab ark`
- `github goombalab ark per-token attention recurrent router`
- `fla flash-linear-attention 0.6.1 release PGDN PKDA OSDN GKA CAT YOCO dynamic short conv GSA2 MoBA`

Sites visited:
- https://arxiv.org/abs/2612.06276
- https://arxiv.org/html/2612.06276
- https://github.com/goombalab/ark
- https://github.com/goombalab
- https://github.com/fla-org/flash-linear-attention/releases
- https://pypi.org/project/flash-linear-attention/0.6.1/

Findings:
- Ark (`Not Every Token Deserves Softmax`, arXiv:2612.06276) routes each token independently per layer/KV-group into exact softmax KV memory or fixed-size linear recurrent state; every query reads both memories. The router is trained to preserve full decayed softmax attention under a per-sequence compression target. Claims: ~90% less memory than Transformer, 25-53% less than GLA/GDN hybrids, 1.8x faster than GLA hybrid and 3.8x faster than FlashAttention-4 at 64K for 2B.
- The paper says code is at https://github.com/goombalab/ark, but the repository currently exists and is empty. Treat the release claim as unverified.
- ForgeAI port implication: Ark is architectural write-time routing, not a drop-in KV eviction strategy. Port-first path should add a zero-init/attention-biased router, retain all tokens in KV initially, and use recurrent/GDN2 readout only after bit-exact checkpoint loading is proven. Training needs sampled-query distillation plus pooled compression pressure.
- fla 0.6.1 was released 2026-12-03. Relevant additions since installed 0.5.2 include GDN2 backend registration, dynamic short convolution, GSA2/Oja2, GKA, CAT, YOCO, PGDN/PKDA (0.6.0), and MoBA/FlashMoBA (0.5.0). PyPI declares `transformers >=5.6.2,<6`, so the existing transformers-4 blocker remains decisive.


## Targeted verification — 2026-12-08: copy-pointer prefetch vs. temporal KV recall

Search terms exhausted:
- `KV cache eviction induction head copy pointer protect next tokens successor prefetch decoding`

Sites visited:
- https://arxiv.org/html/2610.08811 (KVFetch, full method sections 3.2-3.6)

Seen in results, not opened: OasisKV (arXiv:2608.08097, lookahead sparse
prefetch for offloaded in-decode KV), SpeCache (arXiv:2503.16163,
speculative-token KV prefetch from CPU), Conf-KV (arXiv:2605.24786,
confidence-adaptive eviction budget).

Findings:
- KVFetch (`Temporal Prefetching for the Missing Half of KV Cache
  Compression`, arXiv:2610.08811) names the failure ForgeAI's LFM3 needle
  bench exposed: *sequential forgetting* — content-scored eviction keeps a
  span's head but drops its low-scoring successors, so verbatim copying
  breaks irreversibly mid-span (86% of the residual gap to full KV on
  RULER-16K in their analysis; better scoring/budgets/re-scoring do not
  fix it). Mechanism: 4-bit cold tier for low-frequency literal runs
  (capped 5% of L), a per-layer monotone read pointer from the attention
  peak (advance 0<d<=4, stall, jump/reset), copy-mode trigger (>=2 advances
  in 8 steps), and iso-budget prefetch-and-swap of k=8 positional
  successors. Reported: RULER-16K verbatim copy 0.8 -> 78.4, 13-task +8.4,
  LongBench neutral (channel dormant).
- ForgeAI's copy-pointer prefetch (2026-12-08) is the zero-memory hot-tier
  half of that idea, found independently by the needle probes: the newest
  decode query's strongest non-local attended position (head/layer max over
  full-attention layers) protects its forward run from eviction, ungated.
  LFM3-1.7B: 16-char passkey 27/36 -> 36/36 (snapkv) and 25/36 -> 36/36
  (kvsquared); 8-doc teacher-forced KL improves at 5%/10% budgets, so the
  ungated channel is not a natural-text tax on code/markdown.
- Port implication / next round: recall needs a cold tier. On this box a
  full-fidelity pinned-host tier is cheap (LFM3 attention KV is ~22.5 KB per
  token, ~46 MB for a 2K prompt), so the KVFetch admission filter and 4-bit
  quantization are unnecessary at these lengths; probe
  `.devin/recall_patch.py` measures iso-budget recall on top of the hot
  pointer.


## Follow-up measurement — 2026-12-08: cold-tier recall is a fidelity WIN, not a tax

Probe `.devin/probe_recall_fid.py` (snapkv, 8 docs x 128 tokens, la16,
score-from 16, full-fidelity pinned-CPU cold store, iso-budget recall):
- 2% budget: KL 3.61283 -> 3.41479, top1 0.28349 -> 0.28906
- 5% budget: KL 2.35413 -> 2.28556, top1 0.40515 -> 0.43191
- 10% budget: KL 1.59931 -> 1.51339, top1 0.54576 -> 0.56920
Recall fires on most decode steps of natural text (~72 events/doc —
natural language is locally copy-like), recalling 1.8k-7.8k tokens per
doc-set, and still improves every cell: the swapped-out low scorers are
genuinely less useful than the recalled successors. Combined with the
needle evidence (34/36, 2% floor broken) this supports default-on.

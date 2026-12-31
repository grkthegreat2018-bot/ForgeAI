# ForgeAI Documentation Index

**Start here:** `docs/CODEBASE_MAP.md` (task→file routing) ·
`scripts/README.md` (script index) · `.devin/rules/` (scoped edit
rules) · `.devin/config.json` (machine-readable env facts).

## Active Documents
- **AGENTS.md** — Agent operating directives (A-H), canonical layout, build/test commands
- **docs/CODEBASE_MAP.md** — Quick-find routing: task→file table, package map, data roots, freshness rules
- **scripts/README.md** — Categorized index of all scripts (regenerate: `scripts/build_script_index.py`)
- **docs/CHANGELOG.md** — Historical R&D round notes, refactor retrospectives (extracted from AGENTS.md)
- **docs/project_overview.md** — High-level project overview
- **docs/forge_engine_guide.md** — ForgeEngine inference engine guide
- **docs/ADAPTER_AUTHORING.md** — Recipe for adding a new HF model (preset + key map + forge_convert.json + bit-exact port test)
- **docs/RD_SUNSET_POLICY.md** — use_* flag sunset policy (beat the incumbent within 3 R&D rounds or the flag is deleted)
- **docs/EVOLVE_ROADMAP.md** — Evolve-loop roadmap: shipped/queued work + theory
- **docs/ENGINE_IMPROVEMENT_PLAN.md** — ForgeEngine improvement plan (research-complete, awaiting execution)
- **docs/ENGINE_CRITIQUE_DB.md** — Living catalogue of ForgeEngine weaknesses, dead code, and improvement opportunities
- **docs/FAILURE_CATALOG.md** — Hardware/environment failure log (SMR drive, zombie procs, VRAM traps)
- **docs/COMPETITIVE_AUDIT_2026-10-31.md** — External-model competitive audit driving directives + eval anchors
- **docs/evolve_research.md** — Evolve-loop web-research digest (referenced by `forge/evolution/research.py`)
- **docs/FLUX_IMPROVEMENT_ROADMAP.md** — FluxLM RSI-loop improvement roadmap (R54+)
- **docs/OPENSET_LLM_PORT.md** — portable openset-llm algorithms integrated into ForgeEngine + explicit non-ported/deferred pieces

## Design Documents (`docs/design/`)
- **V14_RSI_DESIGN.md** — ForgeLM V14-RSI ~2.5B RSI-loop coder design (preset `forgelm_v14_rsi`)
- **R71_STREAMED_INTELLIGENCE_DESIGN.md** — R71: StreamHead streaming, ECQ codec, FisherFold, LoRA-ES, LoopThink
- **LIVET_DESIGN.md** — LiveT live-training design (journaled GDN2/Titan/NGram live surfaces)
- **STRATA_M1_DESIGN.md** — STRATA M1 model-dynamics design (FluxLM successor)
- **STRATA_VS_FLUXLM.md** — STRATA vs FluxLM division-of-labor decision (audit A12) + consolidation trigger
- **FLUXLM_V2_DESIGN.md** — FluxLM V2 design notes

## Research Notes (`docs/research/`)
Long-form research notes (component atlas, technique survey, key-mapping/novelty audits, ideation docs). These double as the byte-corpus for `scripts/exp_flux*.py` experiments.
- **RSI_LOOP_BASE_LORA_RESEARCH.md** — Base-model decision (LFM3 vs Spark/Granite) + LoRA-family methods for the non-SFT RSI update path (2026-11-23)
- **RSI_LOOP_TRAINING_OBJECTIVES.md** — Training-objective layer: GRPO-variant gaps, preference objectives (DPO/KTO/oracle-weighted pairs), iterative-round failure modes (2026-11-23)
- **RSI_LOOP_MEMORY_TOPOLOGY.md** — Train/infer memory decoupling on 12GB: measured budgets, `_fq`/CUDA-graph caveats, merge-cycle canonical fix (2026-11-23)
- **RSI_LOOP_CAPACITY_EXPANSION.md** — Beating the 1.7B param ceiling: depth-graft surgery, post-hoc looping (UpLoop/Dory), MoE upcycle, param-free capability multipliers (2026-11-23)
- **RSI_LOOP_WHITESPACE_RECON.md** — Reconciled two external "white space" digests vs the codebase: what's already built, what confirms design, genuine gaps (harness-evolve genome, BES proposer, degeneracy guard) (2026-11-23)
- **RESEARCH_DIGEST_2026-12-05.md** — Unlimited web-research sweep, three passes (subagents unavailable): ~110 findings ranked by leverage×cost — KV² cache, LoopRes/DLA looped-LM stack, SENTINEL curriculum, NoteTaker memory policy, spec-decode calibration trio, eval-methodology cautions, ecosystem releases (pass 1) + PGDN/PKDA+OSDN preconditioned recurrences, DFlash/FastMTP drafting, weight-space self-improvement (SelfWrite), GSPO/OPD recipes, Ostinato MoE offload, sm_120 NVFP4 reality, MIRIX-2.0 memory, Qwen4-35B-A3B release (pass 2) + Ark per-token attention↔recurrent router, HeadStart verifier-guided drafting, CARAT token-priced GRPO rollouts, process-supervision granularity, LongMemOS deterministic memory + evolve-loop failure modes, continual-learning rank-1 experts, FA4/sm_120 kernel status, d3LLM pseudo-trajectory distillation, budget-forcing debunk (pass 3) + symbolic deduction-data mixture (Lead-into-Gold), vLLM 0.34/SGLang v1.0 release impacts, Kimi-K3 AttnRes+LatentMoE and DeepSeek-V4 CSA/HCA arch references, benchmark saturation map (pass 4) + CHALICE deployable-config FP4 PTQ, EvoReasoner CLS-geometry expert cascade, MoE router theory trio (freeze/φ-balance/router-geometry collapse), MCP 2026-07-28 stateless spec, Agent Amendments eval-harness audit, FT-vs-prompting crossover thresholds, weights.zip checkpoint compression, GitHub-trending drops (pass 5) (2026-12-05)
- **RESEARCH_DIGEST_2026-12-30.md** — Post-Dec-8 sweep (~60 screened, repeats dropped): the field converged on Forge's hybrid architecture class — ReSink hybrid-KV-eviction sink fix, ReBasis 4–6.2× recurrent-state compression, DSpine2 hybrid block drafter, Obligo hybrid serving admission, KV wave-2 (CacheSplice/Coda/PanoSpec/RAPID/KVBits-2KB/ATP/RankKV/MEMENTO), ReDAPT post-trained→looped (supersedes LoopRes) + three loop reality-checks, Attention-Spoils-Recurrence training diagnosis + M1 fix, Delta-Softmax erasure, Kwen/Gordian conversions, ReAscent/R³/MemDist/insight-distillation RSI stack, HindsightEdit/ForesightEdit WSP-at-4-9B + control-not-capability caution, TraceGym failure-contract envs, Nacra/SandWeaver infra, Agent Arena 10k-trace RCT + harness-tax/safety audits, continual-LR + sparse-attention + dLLM + MoE-offload + optimizer clusters, Dec model releases (Cascade-3, Muse Glimmer 1.5, Raon-1, Bienenelfe-Mini, Nanbeige4.3-3B looped) (2026-12-30)
- **RESEARCH_DIGEST_2026-12-30_EXHAUSTIVE.md** — Exhaustive full-corpus sweep of the same window: 9,539 arXiv records (10 categories, Dec-8→29 submissions) screened to 406 selected + ecosystem releases. ~75 detailed findings: KV wave-3 (PSA predictive prefetch, MEMENTO reread eviction, AuthorityKV, PRO-KV mean-offset bug class, KV-Kashin 2-bit, EmbedKV rate-scalable, Healing 27–47× cross-layer, SGF fixed-state+orbital, StrideKV/Sluice host-tier scheduling, Atrium zero-copy agent KV), spec-decode (JIT online drafter, FuseSpec unified verify+draft, DraftPort cross-model reuse, TurboDecode GDN ultra-wide verify, Spec-MK megakernel, HiDraft long-context drafter KV, quant-gap MoE spec fix), quant (TensorBridge NVFP4→FP8-TC, MacroFit MXFP4, FALQON-AMP, QScientist agentic recipe discovery, ConciseQuant think-length fix), arch (Flash-GDN2 Blackwell, Native Sparse DeltaNet paged state, SERESA/SURCO SSM-state pruning, selective-memory LoRA, ~25-paper looped-LM cluster incl. ROLM 3.3× decode), RSI subfield (~35 papers: RSI-Exam benchmark, Winner's-Curse double-checked acceptance, Recursive Self-Deterioration, Skill Lock-In/PAWL, verifier-spec-violation audit, FastRSI/FleetRSI/EvoServe engine-level RSI), RLVR/post-training cluster, MoE offload (H-OPT, MoE-Suika, joint expert×precision), serving (ORAS, KV-thrashing load control, AutoSE local-first agent, KEEL harness-capacity), safety (PAJ pruning-jailbreak, MASIF prompt-infection IFC, KV offload side-channel), IsoLM vocab-free heads, Rootstock-1B consumer-GPU recipe; updated 15-item experiment ranking + cautions (2026-12-30)
- **RESEARCH_DIGEST_2026-12-30_GAPFILL.md** — Full gap-fill sweep: non-arXiv primaries (143 verified Dec releases, ~25-engine landscape, release train); community scan (youxai-webgpu GDN spec-decode rollback, mdlARC 100M looped, MFlashKV SSD-KV analysis, vLLM b12x NVFP4 corruption bug, seven engine lessons, Inkling teardown); arXiv non-core Dec cats (1,374→33 findings); Aug19–Dec7 backfill (25,116 screened→98 findings); curation-missed sets (9,101 papers→~130 findings: looped-model serving/spec-decode cluster, hybrid prefix-cache cluster, IsoMoE/hybrid-MoE offload cluster, CarrierKV NVFP4 fix, TIM/RLVR determinism fixes); external Feb–Apr agent-findings reconciliation (HashAdam/Collins optimizer, HRM-Text 1B/$1.5K co-design, ELORA, Inverse Speculation — all verified); FTL compiler + Blood language assessments; indie-compute sweep §J (consumer pretrain cost ledger: Rootstock-1B/RTX-4050-6GB/GPUburnout/dpp-gpt; measured PEFT hierarchy 2612.11733; grpo-16gb; retrieval-spec-decode family; Speculating-Experts+code; ONNX 16GB offload tricks; MiniCPM5/LFM3/Qwen3.5-small/Ling landscape); 26-item ForgeAI action list incl. negative results (2026-12-30)

## Archive (`docs/archive/`)
- **CODEBASE_CRITIQUE_2026-09-16.md** — Retired critique retained as corpus data for `scripts/exp_flux*.py` (read as raw bytes; do not move into `docs/research/` or the glob double-counts it)

## Bug Tracking
- **BUG_LOG.md** — Resolved bug log (see `log-bug` in `~/.codeium/windsurf/skills/` for the workflow)

## Notes
- R&D round numbering has gaps: CHANGELOG.md only keeps recent rounds
  (R60+); rounds 1-48 were rotated out in commit `0ada4ee` — see
  `git show 0ada4ee^:docs/CHANGELOG.md` and the wiki's `tried/` pages
  (Rounds-32-48, Rounds-49-70). Per-file rd_round_* notes were pruned in
  the 2026-11-20 cleanup — recover from git history or the wiki.
- Retired audits (CODEBASE_CRITIQUE_2026-09-09/-10, rd_quant_* lists,
  FFN/DIFFUSIONBLOCKS/GROQ research, RND_PLAN_V8, WebScrappers, Gemini
  notes) were removed in the same cleanup — `git log` for recovery.

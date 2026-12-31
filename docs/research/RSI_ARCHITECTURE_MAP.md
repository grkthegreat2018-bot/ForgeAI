# RSI / Self-Improvement Architecture Map (2026-12-31)

Distilled from a full-repo exploration pass. Canonical reference for EXP9-class
protocol/harness work. Two distinct RSI loops plus a discovery loop exist.

## A. Code-evolution RSI (flagship loop)

- `forge/evolution/code_evolve.py` (~4,775 lines) — `CodeEvolve.run()` at ~4037.
  OpenEvolve-style program search per target.
- `scripts/rsi_evolve.py` — the campaign wrapper that makes it recursive.
  Round structure: CodeEvolve per target → `export_sft` (verified child>parent
  pairs) → `export_validity_pairs` (DPO from malformed outputs) →
  `finetune_proposer.py --mode lora` subprocess → `LLMProposer.release_engines()`
  hot-swaps adapters next round.
- Per-iteration: `_propose`/`_propose_burst` → cheap gates (syntax, dedup) →
  `EvalPool` subprocess (`target.test()` + `target.bench()`) → `_verified`
  replicated nonced re-measure → promote/demote → `_feedback` credit to
  proposer bandits.

## B. Self-play AZR loop

- `forge/self_play/infinite_loop.py` — `InfiniteSelfPlayLoop`, `run_epoch` at ~3829:
  generate → finetune → GRPO → evaluate → maybe-promote. Promoted checkpoints
  `ForgeLM_<TAG>_SP*.safetensors`; demotes archived with rotation.
- `scripts/rsi_supervisor.py` wraps it in epoch-chunked subprocesses
  (CUDA-assert blast-radius containment, resume from durable checkpoints).

## C. Discovery loop (goal-free)

- `forge/self_play/discovery/discovery_loop.py` — tool-calling exploration,
  anti-regression rollback.

## D. Older parametric evolution (config search, NOT code)

- `forge/evolution/engine.py` — `ForgeEvolve`: surrogate-scored frontier,
  islands, NSLC, emitters over `domains/`+`simulators/`. Different system than
  code_evolve despite overlapping names — biggest confusion source in redesigns.

## LLM call sites per iteration

| Role | Where | Notes |
|---|---|---|
| Proposer | `LLMProposer` code_evolve.py:518; `_build_prompt` at 2799 | highest-volume LLM cost |
| Proposer backends | `OvEngine` 433, `APIProposer` 1861, `Mutator`/`MixProposer` mutator.py | deterministic alternatives exist |
| Judge | `SharedCheckerModel` checker_model.py:210, `HeuristicChecker` fallback | judge is random-init — see note |
| Verifier | NOT an LLM — subprocess test+bench | correct design |
| Repair | `_drain_repairs` 4180 retry passes | LLM-costly, low value per EXP8b |
| Domain generation | `llm_domain_gen.py` (AST-gated) | LLM writes new targets |

## Persistence

- SQLite `forge_evolve.db`: `code_programs` (every candidate + prompt +
  adapter lineage), `code_insights` (verified-win summaries for cross-domain
  retrieval), `discoveries`.
- SFT exports `<db>.rsi_sft.jsonl`, DPO `.validity.jsonl`.
- LoRA adapters `forge/evolution/loras/` + manifest; decision-model router.
- Status `<status>.<target>.json` + events jsonl (GUI/evolve_watch).

## Fragile/half-finished inventory (measured + inspected)

1. **dup dominates volume**: 75% of candidates duplicate prior code — measured
   on 54,814 rows (see OVERNIGHT_2026-12-31 batch 2).
2. **Judge path was silently dead**: engine passed dict to check(q,a,r) —
   fixed 2026-12-31 (commit 1009b82). Judge is random-init regardless, so
   heuristic fallback is the de-facto scorer; exact-match fast path now
   handles ground-truth cases.
3. `_feedback` TypeError-sniffing fallback for old 3-arg `note()` (2919).
4. propose() return contract overloaded: "stop" / None / tuple (3506).
5. Prime-capture races in shared mutable state (3522-3568).
6. `_seen_ops.clear()` at 50k silently re-permits old pairs (3725).
7. Basin emitter dies permanently after 5 errors — degrades to mutator-only
   with only a verbose log (3626).
8. eval_pool trust boundary: pool results forgeable; only `_verified` nonced
   path is safe (documented in eval_pool docstring 39-44).
9. `--research` tool flow is regex-parsed on model output — brittle.
10. `rsi_evolve.py` catches all exceptions per target and continues — a
    broken target burns budget silently each round (307-310).
11. LFM3 output-format hack inside `_build_prompt` (2825-2833) — model-id
    branching in prompt text; will sprawl.
12. Prompt bloat: p50 ~1550 tok, p90 ~3135, 70-75% of long lines repeat across
    90%+ of same-target prompts; dup rate scales with prompt size (measured).
13. Naive AST repair of failed candidates: measured dead end (1.6% salvage).
    Prevention via xgrammar-constrained generation is the correct direction.
14. `database.py:553` generation tracking hard-coded 0 (TODO).

## Launch surface

- `python scripts/rsi_evolve.py` — canonical campaign (`--rounds`, `--proposer
  basin|mix|mut|llm|bes`, `--harness-evolve`, `--research`).
- `scripts/fn_evolve.py --target X` — single target.
- Tests: `tests/unit/test_code_evolve.py` (scripted proposer, no GPU — the
  redesign harness), `tests/evolution/test_forge_evolve.py`.

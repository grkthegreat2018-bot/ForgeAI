# Non-LLM handoff program status — 2027-01-01

Surveys: RSI loop + ForgeEngine (two parallel explore agents). Full
findings in docs/research/. Implementation status:

## IMPLEMENTED (all committed)
1. Response cache extended to /v1/messages + /v1/infill — both bypassed
   caching entirely; _cache_get now serves non-choices shapes for n=1.
   (forge_server.py, test_resp_cache_coverage.py 4/4)
2. Trivial-turn canned tier — single-turn pure greetings skip the model
   entirely; multi-turn excluded deliberately (often answers to assistant
   questions). FORGE_NO_CANNED=1 kill switch. (test_trivial_canned.py 7/7)
3. Checker LLM judge gated on FORGE_CHECKER_CKPT — random-init judge was
   booting to produce output that never parses; fast-path + heuristic
   were already the de-facto scorers. (test_checker_gate.py 5/5)
4. Mechanical judge critiques — AST-diff + error-class summaries replace
   per-promotion/reject LLM generations; denser retrieval signal at zero
   cost. cfg.judge_llm opt-in keeps LLM augmentation. (test_mech_judge.py + 79/79 regression)

## DEFERRED with reasoning
- Routing-forward KV reuse (chat_loop): halves gated-turn prefill but
  requires threading past_kv through core generation paths — production
  chat surgery, needs dedicated session + careful testing. High value,
  high risk.
- Research pre-injection: speculative design change — pre-guessing
  retrieval needs vs the model deciding mid-generation. Could pollute
  prompts. Not obviously a win.
- BES template subgoals: quality tradeoff (target-specific decomposition
  is the point of BES) + usage frequency unverified + no measurement
  infra to validate. Poor quick win.
- Embeddings/rerank small-model handoff: correct but requires model
  selection + eval harness. Medium value.
- n>1 through generate_batch: NOT easy on inspection — the serial path supports logprobs/DRY/json_schema/LoRA-swap/penalty-processors per item, generate_batch does not. A narrow fast path (only when none of those are active) adds branching complexity to a security-sensitive endpoint for a rare request shape. Defer until n>1 usage is measured.
- SystemOne state-KV caching: real but narrow endpoint.

## NEXT-SESSION CANDIDATES (ranked)
1. KV-reuse in chat_loop (dedicated careful session)
2. n>1 generate_batch routing (easy)
3. embeddings batching (easy)
4. Repair-regen error-class dispatch (needs the error-class stats now
   produced by the mechanical judge — synergy)

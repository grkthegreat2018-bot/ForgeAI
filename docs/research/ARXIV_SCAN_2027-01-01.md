# arXiv scan digest — 2027-01-01 (Dec-31 listing, arXiv silent on Jan 1)

## Papers intersecting active ForgeAI threads

### Robust-RSI (2612.50976) — DIRECT hit on our RSI harness work
Benchmark: 116 executable training environments, agents take over pipelines
with hidden faults. Finding: **self-improvement does not reliably lead to
self-correction** — raising trial budget 0->10 improved held-out score +14.9
but LOWERED repair rate 89.5%->75.3%. "Over half of faults left unrepaired
at submission were already fixed in earlier trials, only to be lost later."
-> Validates our quarantine/repair direction (overnight RSI rounds) and
   warns: optimization pressure OVERWRITES repairs. Our mutation pipeline
   must never let a fitness win revert a validated fix without re-gating.
   The contamination-circulation bug we fixed (5a47761) is exactly this
   failure mode observed in the wild.

### Bicameral / Latent Tensor Rematerialization (2612.12167) — memory
Weights generated on-demand from compressed latent codes with small learned
generators — stored params -50%, training memory -48%, perplexity MATCHES
uncompressed baseline at 2B/40B tokens. Orthogonal to quantization.
-> Potential answer to our 12GB wall: if generator overhead is small at
   our scale, the output-head memory floor (vocab 65536) could shrink
   substantially. Worth a probe at d384 scale: replace head weight with
   latent-generated weight, measure memory + throughput + loss delta.

### LAGD data selection (2612.45975) — forward-only data selection
Top-10% selected data BEATS full-data training, selection uses only
forward-pass representation trajectories (no gradients) — cheap.
-> Directly relevant to the data-composition iteration loop (EXP17 line):
   a forward-only pass over candidate data could rank/select mixes before
   committing GPU time. Instruction-tuning context; needs adaptation for
   pretraining but the cost structure is attractive.

### Sapience (2612.51130) — context management
Versioned fact store + 700-token retrieval beats 959K raw window
(34.4%->66.7% 3-hop); fact-replacement tracking beats naive relevance
retrieval +40.4pp on real Wikipedia revision histories.
-> Feeds the ForgeEngine context-management goal: retrieval over
   versioned facts >> long-context brute force. Our library/lorebook
   injection is the insertion point for something like this.

### Fighting Goodhart (2612.51058) — eval integrity
"Generalization surprise" metric penalizes inflated non-generalizing
performance (reward hacking, test overfitting).
-> Relevant to evolution-harness metric gaming — we have reverted
   promotions from exactly this (AGENTS.md). Their SurpriseBench concept
   maps to our fresh-seeded bench inputs defense.

### Variable-loop token squeezing (2612.51096) — idea file
GRPO on looped-layer transformer: hidden loops substitute for CoT tokens,
30-37% fewer tokens at equal accuracy; test-time loop scaling extrapolates.
-> File as architecture idea — recurrent depth is adjacent to our
   depth-growth work.

## Verdict
No immediate direction change. Two actionable probes: (1) LTR-style
head memory probe at our scale, (2) forward-only data ranking for the
data-iteration loop. Robust-RSI reinforces current harness discipline.

# ForgeAI Model Competition — 2026-12-08

**Candidates:** LFM3 1.7B, Spark x26 1.7B, Granite 4.1 3B, and Qwen2.5-0.5B (reference).
**Raw data:** `.devin/model_competition.jsonl` — 1,198 competition measurement rows, zero recorded measurement errors. (A separate post-competition `compete_prod_*` process later appended `prod_*` rows to the same JSONL; those rows have `config: "production"`, no competition `case_id`, and are excluded from every table here.)
**Status artifact:** `.devin/model_competition_status.md`.
**Harness:** `.devin/model_competition.py`; analysis helpers in `.devin/analyze_competition.py` and `.devin/normalize_ppl.py`.

> The filename uses the requested 2026-12-08 date. The benchmark process crossed midnight locally, so row timestamps are 2026-12-09.

## Executive recommendation

**Use LFM3 as the default production model** on this RTX 5070/12 GB box.

Rationale:

- fastest production-candidate decode in the apples-to-apples eager baseline: **81.86 tok/s** at ctx2048;
- low resident cost: **3.94 GiB allocated** after prefill/decode at ctx2048;
- perfect retrieval fidelity: **36/36 uncompressed needle hits**;
- best compressed-KV result: **12/12 at 10% budget for both SnapKV and KV²**;
- compressed paths execute end-to-end on its tri-hybrid architecture.

**Spark is the quality challenger** if compressed KV is not needed: it has better byte-normalized corpus loss than LFM3 and the same approximate resident VRAM, but it is slower and its 10%-budget compressed needle result is only 6/12.
**Granite has the best byte-normalized corpus loss by a small margin**, but its system cost is not appropriate as the default: about 7.30 GiB resident VRAM and only 37.31 tok/s decode.
**Qwen2.5-0.5B remains a useful tiny reference**, not a production-quality replacement: it is fast and compression-robust but has the worst byte-normalized corpus loss.

## Measurement protocol

All GPU work was serialized in single-purpose child processes. Measurement rows were appended immediately after each case, so a crash would leave all completed rows usable.

Common inference protocol:

- `ForgeEngine.from_checkpoint` on CUDA;
- dense/nonquantized load: `load_quantize="none"`, `quantize=None`;
- no `torch.compile`, CUDA graphs, block fusion, learned/chunked prefix cache, adaptive/suffix speculation, FASER, lookahead gate, hotprefix, pod attention, hybrid prefill, fused qk-norm rope cache, or sequence split;
- standard greedy decode, batch 1 for speed measurements;
- median of three measured runs after warmup;
- decode speed means 128 post-prefill greedy model forwards at ctx2048, EOS ignored, no detokenization;
- TTFT means one prefill plus final-logit argmax for the first token, with no host detokenization;
- process RSS and torch CUDA memory are reported in GiB.

This is a controlled baseline, not the maximum production-optimized configuration.

## System cost

`alloc` is current torch CUDA allocation after the operation; `(peak)` is the peak during that operation and includes resident weights/KV.

| model | checkpoint | disk GiB | VRAM after load alloc (peak) | VRAM after 2048 prefill alloc (peak) | VRAM during/after 128-token decode alloc (peak) | process RSS GiB load / prefill / decode |
|---|---|---:|---:|---:|---:|---:|
| qwen | `.devin/qwen25-05b` | 0.931 | 1.303 (1.510) | 1.335 (1.437) | 1.335 (1.386) | 1.834 / 2.167 / 2.276 |
| lfm3 | `research/checkpoints/lfm3_1p7b_cc` | 3.237 | 3.880 (4.455) | 3.941 (4.105) | 3.941 (4.033) | 2.053 / 2.608 / 2.608 |
| spark | `research/checkpoints/spark_x26_1p7b` | 3.195 | 3.549 (3.905) | 3.940 (4.089) | 3.940 (4.179) | 2.006 / 2.548 / 2.548 |
| granite | `research/checkpoints/parable_granite41_3b` | 6.347 | 7.137 (7.765) | 7.302 (7.486) | 7.302 (7.636) | 1.928 / 2.307 / 2.395 |

Interpretation:

- LFM3 and dense Spark occupy nearly the same memory at ctx2048 despite different architectures.
- Granite leaves only about 4.9 GiB of the 12 GB card for overhead, larger batches, longer contexts, or other processes in this eager configuration.
- Qwen is in a different weight class and should not be interpreted as a like-for-like 1.7B/3B competitor.
- Process RSS is benchmark-process RSS, not unique physical memory; it includes the tokenizer, torch runtime, and shared/mapped-file effects.

## Speed and latency

Median of three measured runs.

| model | prefill ctx512 tok/s | prefill ctx2048 tok/s | greedy decode ctx2048 tok/s | TTFT ctx512 ms | TTFT ctx2048 ms |
|---|---:|---:|---:|---:|---:|
| qwen | **39,147.6** | **50,572.9** | 79.47 | **13.079** | **40.496** |
| lfm3 | 15,394.1 | 17,073.3 | **81.86** | 33.259 | 119.954 |
| spark | 13,053.0 | 13,599.1 | 63.47 | 39.225 | 150.598 |
| granite | 7,700.7 | 7,894.0 | 37.31 | 66.488 | 259.438 |

Interpretation:

- Qwen wins prefill and TTFT because it is a 0.5B reference model.
- Among the production candidates, **LFM3 is the clear speed winner**: about 29% higher decode throughput than Spark and 119% higher than Granite.
- The decode rates are eager Python/model-forward baseline numbers. They are useful for relative comparison but are not production ceiling numbers with compilation/graphs/speculation enabled.

## Teacher-forced corpus loss

Corpus: `.devin/fid_docs/doc0..7` concatenated in order; scoring used 1024-token prompts plus 128-token continuations. Granite used PPL batch size 2; the others used batch size 4. All windows had equal length, so batching is execution detail rather than a different mathematical target.

| model | corpus tokens | windows | mean NLL/token | raw token PPL | decoded-byte-normalized bits/byte | byte-level PPL estimate |
|---|---:|---:|---:|---:|---:|---:|
| qwen | 221,809 | 192 | 2.6038 | 13.515 | 0.9586 | 1.943 |
| lfm3 | 226,850 | 196 | 2.4690 | 11.811 | 0.9258 | 1.900 |
| spark | 246,703 | 214 | 2.1398 | 8.498 | 0.8661 | 1.823 |
| granite | 213,825 | 185 | 2.4127 | 11.164 | **0.8561** | **1.810** |

Important comparability caveat: raw per-token PPL is **not directly comparable across tokenizers**. Spark emits substantially more tokens for the same text, which mechanically lowers its per-token loss. The decoded-byte-normalized bits/byte column is therefore the better cross-tokenizer indicator, though it is still an estimate because tokenizer decode at window boundaries is not guaranteed to be byte-identical to the original text.

Under that normalization, Granite and Spark are close quality leaders, LFM3 is behind but competitive, and Qwen is clearly worse.

## Needle fidelity

Uncompressed needle grid:

- ctx1024 and ctx2048;
- seeds 23 and 31;
- depths 0.1, 0.5, and 0.9;
- three budget fractions used only to vary the passkey/case identity in the uncompressed grid;
- passkeys lengthened by 16 random characters;
- 40 generated tokens maximum;
- exact case-insensitive passkey substring hit.

Compressed grid used the same ctx/seed/depth combinations at **10% budget**, 12 cases per strategy.

| model | uncompressed standard needle | SnapKV runs end-to-end? | SnapKV hits at 10% | KV² runs end-to-end? | KV² hits at 10% |
|---|---:|---|---:|---|---:|
| qwen | 36/36 | yes | 11/12 | yes | 11/12 |
| lfm3 | 36/36 | yes | **12/12** | yes | **12/12** |
| spark | 36/36 | yes | 6/12 | yes | 6/12 |
| granite | 36/36 | yes | 8/12 | yes | 8/12 |

### Needle observations

- No candidate missed any uncompressed case.
- Every compressed miss occurred at ctx1024; all ctx2048 compressed cases hit for every candidate.
- Qwen missed one ctx1024/seed23/depth0.5 case for each compressed strategy.
- Spark missed all six ctx1024 cases for each compressed strategy while hitting all six ctx2048 cases.
- Granite missed four of six ctx1024 cases for each compressed strategy.
- LFM3 had no compressed misses.

### Production-assist caveat for compressed needle rows

The compressed rows used current production KV assistance defaults:

- KV lookahead: 16 decode steps;
- copy-pointer prefetch run: 32;
- cold KV tier: enabled by default (`FORGE_KV_COLD` unset, default 1).

Thus these are realistic production-configuration results, **not pure compression-only ablations**. Uncompressed standard rows had zero stage-2 compactions/evictions; compressed rows did compact. A compression-only ablation should explicitly set `FORGE_KV_LOOKAHEAD=0`, `FORGE_KV_POINTER=0`, and `FORGE_KV_COLD=0` and rerun the needle grid.

### Architecture-specific interpretation

All four architectures executed the live-compaction seam without structural errors. For LFM3, SnapKV/KV² compress attention-layer K/V entries; gated short-conv state is not KV and passes outside that compression mechanism. So “12/12” means the production hybrid path survived the benchmark end-to-end, not that convolutional state itself was compressed.

## Spark dense vs `_fq` loadcheck

Both Spark variants loaded and completed a 32-token prefill probe:

| variant | checkpoint | success | initial load time s | VRAM allocated GiB |
|---|---|---:|---:|---:|
| dense base | `research/checkpoints/spark_x26_1p7b` | yes | 39.435 | 3.549 |
| `_fq` | `research/checkpoints/spark_x26_1p7b_fq` | yes | 21.081 | 1.722 |

Decision used in the competition matrix: **dense base**, because it loads successfully and the requested comparison protocol used dense/nonquantized loading for cross-model comparability. `_fq` is the smaller/faster-loading quantized production alternative, but using it here would confound architecture comparison with quantization quality.

The initial load times are cold/warm-cache-sensitive and should not be treated as a controlled storage benchmark. In particular, Granite's first full core-worker load took 75.166 s on the SMR/USB-backed D: layout, while repeated loads of smaller checkpoints benefited from OS cache. Load time was recorded as evidence but was not used to select the winner.

## Failures, anomalies, and environmental notes

- **No measurement errors, crashes, or OOMs** were recorded in the 1,198-row competition JSONL.
- The user-level HF cache snapshot for Qwen was incomplete on this machine; the benchmark used the local offline copy `.devin/qwen25-05b`.
- Direct `AutoTokenizer` loading of the LFM3 checkpoint hits a transformers `TokenizersBackend` class issue on this environment. The harness used the repo tokenizer path (`research.tokenizer_cache.get_tokenizer`), which successfully loaded all four tokenizers.
- Spark dense load reports missing per-block `qkv_proj` keys before fused GEMM repacking; this is expected loader noise, not a failed load.
- The tokenizer-only normalization pass warns that the corpus exceeds Spark's maximum model sequence length. That warning applies to encoding the whole corpus for analysis, not to any model forward; individual benchmark windows were 1,152 tokens.
- LFM3's compaction result is architecture-compatible but attention-scoped, as described above.
- After all competition phases were complete, a separate `.devin/compete_prod_driver.py` / `compete_prod_one.py` process began a production-configuration LFM3 probe and began appending `prod_*` rows to the same JSONL. It was treated as a foreign process and was not killed or included in the competition analysis.

## Per-dimension winners

| dimension | winner | notes |
|---|---|---|
| smallest checkpoint | qwen | 0.931 GiB, but only a 0.5B reference |
| lowest resident VRAM | qwen | among production candidates, LFM3/Spark tie approximately |
| fastest prefill/TTFT | qwen | size advantage; LFM3 is the production-candidate winner |
| fastest decode | LFM3 | 81.86 tok/s, slightly above tiny Qwen and well above Spark/Granite |
| best raw token PPL | Spark | tokenizer-granularity caveat |
| best byte-normalized loss | Granite | 0.8561 bits/byte, narrowly ahead of Spark's 0.8661 |
| uncompressed needle | four-way tie | 36/36 everywhere |
| compressed needle at 10% | LFM3 | 12/12 for both SnapKV and KV² |
| compressed compatibility | four-way tie | no structural failures |
| overall production default | **LFM3** | best systems/fidelity balance on RTX 5070 12 GB |

## Reproduction and artifacts

- Raw rows: `.devin/model_competition.jsonl`
- Human status: `.devin/model_competition_status.md`
- Main harness: `.devin/model_competition.py`
- Summary table data: `.devin/competition_summary.json` and `.devin/competition_summary.txt`
- Byte-normalized PPL data: `.devin/competition_ppl_normalized.json`
- Analysis scripts: `.devin/analyze_competition.py`, `.devin/normalize_ppl.py`

Representative resume command:

```powershell
$env:PYTHONPATH='D:\windsurf\ForgeAI'
.\venv\Scripts\python.exe .devin\model_competition.py orchestrate --timeout 1200
```

Individual worker form:

```powershell
.\venv\Scripts\python.exe .devin\model_competition.py worker --model <model> --phase <core|needle>
```

Rows are authoritative. `notes.case_id` is used to avoid duplicate measurement rows on resume.

## Addendum 2026-12-09 — batched decode throughput (LFM3, production ForgeEngine)

Measured after the competition: aggregate throughput scaling of
`generate_batch` on the production engine. LFM3's hybrid architecture is
decode-memory-bound at batch 1, so batching amortizes weight reads — the
dominant cost — across sequences.

### Critical caveat: quantization must be batch-aware

The auto-selected `forge_quant` int4 weight quantization was the
batched-throughput bottleneck before the kernel fix: the batched kernel
used an fp32-ieee `tl.dot` (no tensor cores) costing 253us/call GPU time
— making batch>=2 decode 5-10x SLOWER than bf16. After the tensor-core
fix (commit 6a39562):

| batch | int4 before fix | int4 after fix | bf16 (no quant) |
|---|---|---|---|
| 2 | 62 tok/s | 432 tok/s | (unmeasured) |
| 4 | 97 | 784 | — |
| 8 | 194 | 1518 | 1114 |
| 16 | 382 | **2696** | 2088 |

(per-sequence rates: int4 fixed 216/196/190/168 tok/s at batch 2/4/8/16;
single-stream batch-1 production is 228 tok/s.)

**Answer to "can LFM3 beat 1k tok/s": yes — 2696 tok/s aggregate at
batch 16, 1518 at batch 8**, with per-sequence rates nearly matching
single-stream speed. bf16 batch-16 decode is already at the memory
roofline (7.7ms/step vs 7.3ms floor); int4 reads 4x fewer weight bytes
and now realizes that advantage.

Operational notes:
- batch-width CUDA graph capture is lazy and costs 76-98s per width at
  first use (torch.compile recompile). Production batch serving should
  pre-capture the widths it expects at activation time.
- bf16 needs no quantization for LFM3 on 12GB (4.78GB total) — but int4
  is now faster at every batch width AND uses less weight memory.


## Addendum 2026-12-30: single-stream interactive decode, feature-stack A/B

Same checkpoint, greedy, RTX 5070 (T12-T14 probes, digest K.5):

| Config | Load | Peak VRAM | Short-ctx tok/s | ~2k-ctx tok/s |
|---|---|---|---|---|
| bare (all engine features off) | 2.6s | 4.45 GB | 83.1 | 78.8 |
| full stack / auto_activate | 150-235s | 9.0 GB | 199.8 (2.40x) | 129.2 (1.64x) |

Correctness note: compile-only and spec-only each reproduce bare greedy output
bit-for-bit; the full stack diverges from token 1 (coherent, different
continuation). Culprit is a prefill-path feature (hotprefix/pod_attention/
hybrid_prefill/faser/lookahead) or compile+spec interaction - unresolved.
Treat full stack as fast-lossy until a quality A/B is run; do not use it for
exact-reproduction evals.

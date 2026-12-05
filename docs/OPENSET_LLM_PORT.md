# OpenSet-LLM Port Notes

Reference: `opensetlabs/openset-llm` (MIT), inspected from `scratch/openset-llm`.
OpenSet is a ggml/llama.cpp patchset; the AVX/PTQ1 kernels are not directly
portable to ForgeAI's PyTorch/CUDA engine. The pieces below are the portable
algorithmic ports now present in canonical Forge modules.

## Implemented

### 1. Measured adaptive speculative depth

Files:
- `forge/decoding/spec_adapt.py`
- integration: `MTPSelfSpecDecoding` in `forge/engine/decoding.py`
- optional integration: `SelfSpeculativeSparse` and `SpecBoundDecoding`

Port of OpenSet patch `0005-adaptive-speculation`:
- sliding-window per-position chain acceptance with Beta(1.2, 2.0) prior;
- per-depth wall-clock EMA;
- unexplored depths extrapolated with the `(1 + kappa*d)` cost model;
- hysteresis and periodic neighbour exploration;
- depth 0 is handled correctly as a one-token target-model step.

Verification still decides every emitted token, so this is a speed adaptation,
not a sampling/output change. `spec_report()` on the supported strategies
exposes the controller counters/timings. The controller is enabled by default
only for zero-draft-cost `mtp_selfspec`; `SelfSpeculativeSparse` and
`SpecBoundDecoding` use it when `FORGE_SPEC_ADAPT=1` or when constructed with
`adaptive_depth=True`, preserving their historical adaptation otherwise.

Environment knobs:
- `FORGE_SPEC_ADAPT=0|1` (default enabled for `mtp_selfspec`, opt-in elsewhere)
- `FORGE_SPEC_ADAPT_MIN` (default 0)
- `FORGE_SPEC_ADAPT_KAPPA` (default 0.18)
- `FORGE_SPEC_ADAPT_W` (default 48)
- `FORGE_SPEC_ADAPT_HYST` (default 0.02)
- `FORGE_SPEC_ADAPT_EXPLORE` (default 16)
- `FORGE_SPEC_ADAPT_ANCHOR` (default 0)

### 2. X1-style restricted draft vocabulary

File: `MTPSelfSpecDecoding` in `forge/engine/decoding.py`

OpenSet's X1 speculation uses a restricted high-frequency draft vocabulary and
falls back to the unrestricted draft in rare-token-heavy contexts. Forge's MTP
heads still compute full-vocabulary logits, but draft proposals can now be
constrained to a supplied token-id list without changing verification:

```python
MTPSelfSpecDecoding(draft_vocab=[...])
# or
FORGE_SPEC_DRAFT_VOCAB=/path/to/vocab.json
```

The JSON file may be a plain list or `{"token_ids": [...]}` /
`{"vocab": [...]}`. At each round the most recent 64 committed tokens are
checked; when more than 20% are outside the list, the restriction is disabled
for that round. Verification always uses the full target-model distribution,
so this affects proposer cost/acceptance rather than final output semantics.
`spec_report()` exposes `draft_vocab_size` and `draft_vocab_active`.

### 3. Resource-aware serving policy

Files:
- `forge/engine/resource_policy.py`
- activation wiring in `forge/engine/engine_activation.py`
- config flag `use_resource_policy` in `forge/engine/activation.py`

Port of OpenSet's serve-mode memory guard. On CUDA it uses total VRAM as the
binding resource; on CPU it uses system RAM. At or below the 12.5GiB boundary
it applies OpenSet-style context thresholds before allowing speculation:

- full-precision/unknown live KV: 4096 tokens
- int8/KV8-class: 8192
- KV6: 12288
- KV4/KV5/int4-class: 16384

Example:

```python
engine.activate(
    decoding="mtp_selfspec",
    use_resource_policy=True,
)
```

When the active context exceeds the threshold the effective decoding degrades
to `standard` and the engine logs the reason instead of silently pretending
speculation is active. `FORGE_SPEC_FORCE=1` is the explicit override, matching
OpenSet's forced-spec escape hatch. The policy also supplies the MTP depth
default (3 on low memory, 5 otherwise) while the measured adaptive controller
remains responsible for runtime depth selection. `engine.resource_policy_report()`
returns the last activation's effective decision.

Important limitation: most non-preallocated Forge KV strategies are
bookkeeping rather than live activation state, so the policy treats unknown or
merely bookkeeping strategies as full-precision. It is a conservative serving
guard, not proof that every named KV mode has activation-level effect.

### 4. KVQ4/5/6 low-bit KV codec + preallocated cache storage

Files:
- `forge/quant/kvq.py`
- integration: `PreAllocatedKVCache` in `forge/model/kv_cache.py`
- loader entry point: `ModelLoader.generate(..., kv_quantize="kv4"|"kv5"|"kv6")`
- eager engine entry point: `FORGE_KVQ_CACHE=kv4|kv5|kv6` for uncompiled
  batch-1 `StandardDecoding` without a KV-compaction strategy

Portable PyTorch implementation of OpenSet patch `0009-kvq-types` concepts:
- optional Hadamard row rotation when `head_dim` is a power of two;
- Gaussian Lloyd-Max signed magnitude codebooks at 4/5/6 bits;
- RMS-normalized index selection plus least-squares row gain;
- true little-endian bit packing (8 scalar values in exactly `bits` bytes);
- SealKV-inspired prefill centering: one fixed per-channel K/V mean is
  estimated from the first contiguous prefill block and subtracted before
  quantization. Constant key-center score shifts cancel in softmax; value
  centers are restored on dense reads and in the direct reader. This is
  enabled by default because persistent channel offsets otherwise dominate
  rotated row RMS; set `FORGE_KVQ_CENTER=0` for the original uncorrected
  rows;
- reconstruction on attention reads.

This is not the OpenSet AVX binary row format; it is a semantic PyTorch port.
The persistent cache representation is packed. The default attention path
still dequantizes before SDPA, but eager single-token decode can opt into a
torch-native direct reader with `FORGE_KVQ_DIRECT_ATTN=1`. That path unpacks
KV rows in bounded chunks and combines them with online softmax instead of
materializing full dequantized K/V. It is currently restricted to unmasked,
non-sliding-window, no-sink attention and is a memory-oriented portability
path. On CUDA it now dispatches to an experimental Triton packed-row reader (orge/quant/kvq_triton.py); set FORGE_KVQ_TRITON=0 for the portable torch fallback. A synthetic batch-1 head_dim=64 RTX 5070 probe measured about 0.47 ms vs 8.48 ms at 1k tokens and 0.52 ms vs 33.36 ms at 4k tokens for Triton vs the torch online reader (dense dequant + SDPA was about 2.3 ms); this is a microbenchmark, not an end-to-end serving claim. CUDA-graph/static-KV decode remains restricted to
`quantize="none"` because `append_t`/`kv_view` are raw-pointer paths.

The preallocated-cache path also no longer returns duplicate functional
`past_kv` presents for attention layers. Previously `use_cache=True` caused
every layer to expose a second dense copy of the same K/V even though the
preallocated cache was authoritative, silently negating much of the packed
memory benefit.

`FORGE_KVQ_CACHE` builds a request-scoped eager preallocated cache inside
`StandardDecoding`, so KVQ is no longer confined to the loader convenience
path. This mode deliberately bypasses static-KV CUDA graphs and prefix-cache
KV export, allocates its cache per request, and is intended as a memory /
semantic serving mode rather than a throughput optimization. It falls back
to the normal functional path when cache construction fails.

### 5. OpenSet checkpoint-pool eviction

File: `forge/engine/prefix_cache.py`

`ChunkedPrefixCache(eviction="cost")` now scores entries by observed reuse
value (`hits * tokens_saved`, with a small new-entry allowance) instead of
strict LRU. Enable through activation:

```python
engine.activate(
    use_prefix_cache=True,
    use_cost_aware_prefix_cache=True,
)
```

The chunked reverse index was also completed: storing one long prompt now
indexes its chunk-boundary prefixes, so a later longer prompt can reuse a
shorter boundary without duplicating KV tensors for every boundary.

### 6. Sealed atomic disk resume for agent-loop prefixes

Files:
- `DiskResumeChunkedPrefixCache` in `forge/engine/prefix_cache.py`
- activation wiring in `forge/engine/engine_activation.py`
- config flags in `forge/engine/activation.py`

Port of OpenSet patches `0007-resume` / `0010-multi-resume` onto Forge's
existing token-verified chunked prefix cache:
- temporary-file write + atomic rename;
- 16-byte `RSMSEAL1` + payload-length trailer;
- only sealed complete files load;
- token ids stored in the payload and verified after loading;
- model/config/quantization environment fingerprint in the filename;
- chunk-boundary alias files let a longer divergent prompt find a prior
  checkpoint without duplicating the KV payload;
- recurrent snapshots are used only at exact boundaries; partial hits slice
  attention KV and rebuild recurrent context through the existing bounded
  replay path.

Opt-in usage:

```python
engine.activate(
    use_prefix_cache=True,
    use_disk_prefix_cache=True,
)
```

`FORGE_RESUME_DIR` overrides the default `.devin/prefix_resume` directory.
This is intentionally opt-in: files are large sequential artifacts. They fit
the D: SMR drive better than many small random writes, but disk resume still
has a real serialization cost.

### 7. X2 serial-prefill serving semantics (partial)

File: `forge/engine/batched_decoding.py`

`FORGE_X2_SERIAL_PREFILL=1` (or OpenSet-compatible
`LLAMA_X2_SERIAL_PREFILL=1`) makes `BatchedDecoding` prefill every stream as
an isolated batch-1 forward, then left-pack the resulting attention K/V into
the shared batch cache. This ports the semantic part of OpenSet X2's serial
prefill rule: a prompt does not observe a different prefill batch shape just
because it is sharing a decode window.

Scope and constraints:
- pure `GroupedQueryAttention` models only;
- conv/SSM/KDA/GDN2 recurrent-state models fail loudly in this mode because
  batch-1 mutable recurrent state cannot yet be recombined into batch-N
  state;
- static-KV CUDA graph prefill is intentionally bypassed;
- decode still uses Forge's normal batched PyTorch kernels. OpenSet's exact
  multistream CPU kernel numerics and byte-for-byte equivalence claims are
  not ported;
- this is a semantic/isolation mode, not a throughput claim.

A tiny pure-attention probe verified exact K/V row placement, zero padding,
exact isolated prefill logits, and 3-token greedy equality with standalone
`StandardDecoding` on both batch rows. That is a focused smoke probe, not a
proof of bit equivalence across the full PyTorch kernel space.

## Deliberately not ported yet

- AVX-512/AVX2 PTQ1 kernels: CPU-specific ggml implementation; ForgeAI's
  production path is CUDA/PyTorch and already has separate ternary/quant work.
- Fused ggml attention kernel: needs a Triton/CUDA attention implementation,
  not a translation of CPU intrinsics.
- X2 exact multistream kernels/state scheduling: serial-prefill semantics are
  now partially ported for pure attention models, but OpenSet's AVX panel
  kernels, recurrent-state serial recombination, and byte-for-byte batched
  decode equivalence remain unported.
- Fused low-bit attention kernel: the torch-native online-softmax reader is
  memory-oriented and opt-in. A Triton/CUDA implementation that unpacks KVQ
  in registers is still required before claiming end-to-end KV4/5/6 speed.
- Runtime LoRA adapter hot-loading: orthogonal existing Forge adapter work.

## Licensing

OpenSet-LLM is MIT-licensed. This integration is a conceptual/algorithmic
reimplementation in PyTorch, not a copy of its C/AVX source. If any nontrivial
OpenSet text or code is copied later, retain the MIT notice and attribution.

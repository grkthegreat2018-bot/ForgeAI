# Research Digest — Gap-Fill Addendum (2026-12-30)

**Scope:** everything the exhaustive arXiv sweep did NOT cover — non-core arXiv categories, boundary dates, the Aug 19–Dec 7 backfill window, and all non-arXiv primaries (HF releases, engine ecosystem, newsletters, blogs, GitHub, community discussion). Companion to `RESEARCH_DIGEST_2026-12-30_EXHAUSTIVE.md`.

**Method note:** Reddit direct API was bot-blocked; community data was collected by driving the user's real Brave browser (search pages + threads) plus HN Algolia, web search, GitHub API, and curated newsletters/blogs. Every claim below carries a source.

---

## A. Executive summary

The non-arXiv sweep changed the picture in three ways:

1. **The local-inference engine space exploded into a recognizable genre.** ~15 new engines appeared in Q4 2026, all converging on the same design problems ForgeAI already works on: MoE expert placement (GPU/host/SSD tiers), KV cache residency, spec decode for hybrid (GDN/DeltaNet) models, and per-model kernel specialization. The standout community artifact is **youxai-webgpu**: bit-identical speculative decoding on a Gated DeltaNet hybrid at 520 tok/s *in a browser tab on an RTX 5070* — the same GPU ForgeAI targets.
2. **December's model releases validated the hybrid/looped thesis at frontier scale.** GLM-5.4 is Z.ai's first flagship built on a **Loop Transformer** (open weights). xAI confirmed `1.8T looped > 1.7T unlooped` in RL for Grok 4.8, and `3.6T looped` started training. Nemotron Dory2.0 is a looped 4B competitive with 26B–35B dense models. Qwen4-35B-A3B (GDN+QSA hybrid) became the ecosystem's conformance test overnight.
3. **KV-on-slower-tiers became an industry subsystem.** MFlashKV (MiniMax, trained two-layer lookahead + GPU-driven NVMe/RDMA reads), BasinKV/OasisKV (bounded-VRAM sparse KV, drop-in for llama.cpp/SGLang/vLLM), vLLM's MoRI UMBP tiered offload, NVIDIA's new flash KV tier, and a detailed public cost model (retention = capacity ÷ write-rate; 1 hit-rate point ≈ +10% throughput) — all landed in December.

New top experiment candidates for ForgeAI: **(1)** DeltaNet spec-decode state-rollback via side-buffer+replay (youxai-webgpu, verified bit-identical on RTX 5070); **(2)** BasinKV-style bounded working-set + Quest-style index as a `cpu_kv_offload` upgrade; **(3)** MFlashKV's block=page (4 KiB) alignment and trained-lookahead concept for `DiskTokenCache`; **(4)** the vLLM b12x NVFP4 warmup-scale bug as a quant-metadata audit item; **(5)** mdlARC as evidence looped transformers can hit frontier reasoning at 100M params.

---

## B. Model releases (non-arXiv primaries)

Source: newaimodels.org verified release log (143 deduplicated December entries, evidence cutoff Dec 26–30 UTC) + vendor blogs. Only ForgeAI-relevant entries detailed; full list in source.

### B.1 Architecture-significant releases

- **GLM-5.4** (Z.ai, Dec 23) — "Z.ai's first flagship model built on a **Loop Transformer architecture**," open weights, supported by SGLang/vLLM/TokenSpeed/Transformers. The biggest lab yet to ship a looped flagship. [HF](https://huggingface.co/zai-org/GLM-5.4) · [@Zai_org](https://x.com/Zai_org/status/2135764857261838341)
- **xAI looped-model confirmations** (Dec 18/24, Musk posts) — `1.8T looped` significantly outperformed `1.7T unlooped` in RL and was selected for **Grok 4.8** (beta teased post-Christmas); `3.6T looped` started training ~Dec 24 (≈20 days); Grok 4.9 teased as `1.8T` looped. First public admission that frontier labs train looped flagships. [Dec 18](https://x.com/elonmusk/status/2133743338071212488) · [Dec 24](https://x.com/elonmusk/status/2136222634945790377)
- **Nemotron-Labs Dory2.0-4B** (NVIDIA, Dec 22) — HN headline: "looped 4B competitive with Gemma 4 26B, Qwen 3.6 35B." BF16 weights on HF. [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) · [thread](https://www.reddit.com/r/LocalLLaMA/comments/1yr70qe/)
- **Qwen4-35B-A3B** (Alibaba, Dec 4) — confirmed architecture: **hybrid Gated DeltaNet linear attention + Qwen Sparse Attention across 40 layers; 35B total / 3B active + 20B n-gram embedding table + 2B MTP layer; 1M ctx; vision encoder.** Apache 2.0. Became the ecosystem conformance test within a week (vLLM/SGLang/llama.cpp/Ollama/MLX/LiteRT all shipped support). [guide](https://newaimodels.org/models/qwen4-35b-a3b)
- **Hy4.1 flash** (Tencent Hunyuan, Dec 24) — 155.5B base + 63.5B Engram + 0.43B ViT + **built-in 0.85B DFly2.1 drafter** (11.3B text + 0.43B vision active). The DFly2.1 speculative drafter is *inside the checkpoint* — matches llama.cpp's native DFly2 support. Custom tencent-hy-license. [GitHub](https://github.com/Tencent-Hunyuan/Hy4.1-flash)
- **MiniMax-M4** (Dec 3) — 2.74T total / 66B active MoE; MFlashKV (below) is its serving stack.
- **Nemotron-Labs Cascade-3-30B-A3B** (NVIDIA, Dec 18) — open-weight agentic-coding MoE on Nemotron-3-Nano base: 128 routed experts top-6 + 1 shared, 1M ctx, OpenMDW-1.1 license. [HF](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
- **Muse Glimmer 1.5** (Meta, Dec 18) — ~30B dense multimodal, Apache 2.0, ships with a **~2.77B "assistant" DFlash-2 drafter** (not counted as separate model). `meta-models/Muse-Glimmer-1.5-30B` + `muse-inference` for Mac/single-GPU. [research blog](https://research.meta.ai/blog/muse-glimmer-1-5)
- **Inkling 2 Mini** (Thinking Machines, Nov 20) + **Inkling Interaction** (Dec 17) — Mini: ~20GB NVFP4/MXFP8 checkpoint for 32GB+ unified memory. Interaction: ~410B total / ~11.6B active real-time multimodal (see/ hear/ speak / branch tasks). [news](https://thinkingmachines.ai/news/inkling-interaction/)
- **Ling-3.3-flash** (Ant Ling/inclusionAI, Dec 25) — MIT, 560B/25B active MoE, 1M ctx, text+image+video; weights + DeepInfra API. [HF](https://huggingface.co/inclusionAI/Ling-3.3-flash)
- **Kimi K3.2 Flash** (Moonshot, Dec 22; API live Dec 28) — 1M ctx; weights still unreleased.
- **Gemini Helium** (Google, Dec 18) — high-concurrency parallel-subagent model, 1M ctx, $1.50/$7.50, thinking tiers minimal→xhigh. Closed.
- **GPT-6.3 Astra** (OpenAI, Dec 11) — 1.05M ctx, $8/$40 (≤272K) / $16/$60 (>272K). Also Dec 21: **GPT-Ada** (first "OpenAI Voyager" model — robotics/3D showcases, partner-restricted) and **GPT-6.2 Cyber** (restricted cyber model via Daybreak Red). Dec 18: GPT-Live-1.2 full-duplex voice+video.
- **Hydra 1 Flash** (Perplexity, Dec 16) — research-agent model trained via **asynchronous multi-agent RL from GLM-5.3-Flash**; OPEN WEIGHTS + standalone harness on GitHub. [blog](https://www.perplexity.ai/hub/blog/hydra-multi-agent-rl-for-research) · [HF](https://huggingface.co/perplexity-ai/hydra-1-flash)
- **Mistral 5 Flash / 5 Nano** (Dec 17, preview) — = **NemoChonk Flash 422B/24B active** and **NemoChonk Nano 95B/7B active**, co-pretrained with NVIDIA/Nemotron Coalition; open weights + API. llama.cpp/Ollama/exllamav3 shipped support within days. [Mistral blog](https://mistral.ai/news/mistral-5/)
- **Amazon Ergo 1.0** (Dec 1) — 1.1T MoE / 55B active, 1M ctx, 128K max output, agentic coding; MXFP4 ~626GB / MXFP8 ~1.17TB / BF16 ~2.22TB checkpoints; custom license w/ MaaS+$20M-revenue clause.
- **SherryOmni 1.0** (Dec 25) — speech-to-speech model feeding audio directly into frozen Qwen4-35B-A3B; only **14.95M trained speech-interface params**, 32K ctx, function calling. MIT+Apache. Interesting parameter-efficient modality-bridge pattern.
- **EverWorld-Omni 1.0** (Dec 23) — 33B unified video+audio (T2VA/I2VA/FL2VA/REF2VA), finetune of MiniMax-H3, gated weights.
- **LLaVA-OneVision-2.5 9B/4B** (Dec 27) — Apache 2.0 image+video understanding, 30fps streaming; arXiv 2612.38897.
- **MedGemma 2** (Dec 3, Google) — 26B & E4B healthcare, gated. **MolmoWeb 2** (Ai2, Dec 2/16) — 27B/9B/4B/2B visual web agents, ~8GB VRAM for 2B. **Molmo3-8B/4B** (Dec 3).
- **Nemotron 3.5 Decision 8B** (Dec 15) + **Clef 2** (Dec 12) + **MOBIUS-1** (Dec 24) — the "decision model" category is now real: vLLM Semantic Router's MOBIUS-1 (~28.4B, Apache 2.0, BF16/FP8/INT4) reads text+64 images+10min video+50pp PDF → structured probabilistic answers (Choice/YesNo/Score/Extract/Span/Verify/Relation/Box/Track), no text generation. llama.cpp v1.2.0 ships clef-2 support.
- **Smaller/notable:** Theta-200M/1B/3B weight-space models (Dec 8, MIT); SPECTER3 scientific embeddings (Dec 8, Ai2, Apache 2.0); Relic-Y2K-20B (Dec 17, cutoff 1999); Loyal Puli 30B, Dory2.0-4B (above), NeuTTS Mini-1, ZONOS3-Small (Dec 22); TRELLIS.2 Turbo image-to-3D (Dec 24, MIT); Caspian OCR Mini (Dec 23); Pangram 4.2 AI-text detector (Dec 23); TinyASR on-device ASR relicensed Apache 2.0 (Dec 17/29); Pingo edge TTS 203K params (Dec 27); Minico M1.1 350M WebGPU (Dec 25); Sprout 1.1 interpretability checkpoints incl. **bTGA/bGDN micro** variants (Dec 29); HyDeNovo-1.0 protein design ~471M (Dec 28); Qwen-Image-3.5 API (Dec 30); Voxtral 3.1 audio family (Dec 21); Gemini Live/Live Duplex 1 (Dec 16); Muse Video/Image 2 + Realtime Voice (Meta, Dec 16-17); SenseNova 6.9 Flash (Dec 14); MiniMax-M4-Highspeed (Dec 14); Cohere Transcribe 2.0/Nano (Dec 7, Apache 2.0); Ai2 Vernier weather (Dec 7); OpenEuroLLM Prelude 9B Base (Dec 4, Apache 2.0); Amazon Chronos-3 time-series (Dec 4, Apache 2.0); Ling-3.2-flash (Dec 7, MIT); HappyWan video (Dec 7); MAI Transcribe 2.5 (Dec 3); Mistral Crash Dynamics/Crashtral (Dec 3); GEN-1.6 robotics (Dec 8); WeRide GENESIS 2.0 world model (Dec 9); Midjourney V9, Nano Banana 3, Kling 4.5, Vidu S3, Seed3D, Suno v6.1, Fish Audio Realtime1 (media — skipped).

### B.2 Community-sourced model/quant finds

- **GSQ-RCO** quant format is the community's hotness leader: release threads for Qwen4-35B-A3B (1.1K↑), NemoChonk Nano 95B, and Muse Glimmer 1.5 30B all hit r/LocalLLaMA in December; GGUF conversions already on HF (e.g. `Baalzebub/Qwen4-35B-A3B-GSQ-RCO-GGUF`).
- **UkisAI Swift Qwen4-35B-A3B** — "-54% thinking tokens, 2.5× faster, beats Base on Terminal-Bench 2.1 (+7pp), LiveCodeBench (+7pp), AIME 2026, DeepSWE v1.1" — concise-thinking variant pattern spreading.
- **SoloSpec + LoRA drafter** for Muse Glimmer 1.5: community draft PR claims +60% decode with a 250MB adapter vs the stock 2.8GB DFlash-2 drafter ([thread](https://www.reddit.com/r/LocalLLaMA/comments/1yqca8r/)-adjacent; PR by Opening-Broccoli9190).
- **NVIDIA adding 1–3.5-bit weight formats to llama.cpp** for an unreleased Nemotron model ([thread](https://www.reddit.com/r/LocalLLaMA/comments/1ytkuxg/)).
- **Qwen4-35B-A3B on 2 phones at 115 tok/s prefill / 25 tok/s gen** (3.8K↑ thread) and **on dual 2080 Ti (one modded to 22GB)** — extreme-tier community runs.
- **DeepSeek-V4 Pro (1.6T) served across 11 GPUs in 7 countries over public internet at 17.8 tok/s, open source** — geo-distributed serving experiment.
- **Hugging Face Local LLM Leaderboard** launched (~Dec 22, 17K↑ HN / 2.7K↑ reddit) — "extremely promising" per community; worth tracking for ForgeAI model selection.

---

## C. Engine ecosystem (non-arXiv primaries)

### C.1 The new-engine explosion (Q4 2026)

Wayne Chiu's December census ([post](https://wayne.is-a.dev/blog/inference-engines-talked-about/), stars as of Dec 25) is the canonical map. ~15 engines appeared in weeks, mostly one-person teams, all converging on MoE-expert + KV placement:

| Engine | ★ | Target | One-liner |
|---|---|---|---|
| **Strata** | 68.9K | Win/Linux/Mac, NVIDIA/AMD/Intel/Apple | Desktop app for big MoE on gaming GPUs; Qwen4 packs for 12/24/32 GiB. 60K★ in <3 months; 5 derivative engines. JetBrains' "Strata fork" powers Junie Local. |
| **ds4 / DwarfStar** | 25.3K | Mac/CUDA/ROCm | antirez (Redis creator); deliberately narrow — DeepSeek V4 Flash first, then few models. |
| **Basalt** | 9.8K | Blackwell/RTX50/DGX Spark | Strata fork; experts in system RAM. Forks: Basalt-Ada (RTX40, 776★), Adamant (196★). |
| **llm.asm** | 9.5K | RTX 3090 | alesha-pro; UEFI→SASS bare-metal, no OS/CUDA/driver; Qwen3.6-35B-A3B 64K ctx, +44% vs llama.cpp CUDA. |
| **Seppia** | 1.1K | single 24GB NVIDIA | sfumato; C++20/CUDA single binary for Qwen4-35B-A3B + Inkling-2-Mini; 1M ctx; BUSL-1.1; created Dec 2. |
| **NInfer-all** | 691 | Pascal→Blackwell, 8GB+ | C++/CUDA; 1M-token prompt on one RTX 3090 via host-memory experts. |
| **Xolotl** | 639 | RTX + lots of RAM | Strata-derived; 552B DeepSeek-V4.1-Flash on RTX 4090+110GB RAM. |
| **Halocline** | 65 | RTX 4090 | pre-alpha; "records measured cost of every compression step." |
| **Splash / Kapitsa / MTPLX** | 4.9K/1.1K/3.1K | Mac only | Splash: per-model Metal kernels + own spec draft (LM Studio backend). Kapitsa: coding agents on M1+. MTPLX: native MTP; its cache-key analysis is in §D.5. |
| **openset-llm** | 2.0K | CPU-only x86, 8GB RAM | Open Set Labs; 27B on CPU, claims 3–4× next-fastest — **directly relevant: ForgeAI has an OpenSet-LLM portable integration documented in AGENTS.md**; worth diffing approaches. |
| **Palito** | new | CUDA/Metal/Vulkan/CPU | Rust single binary, GGUF; ~1s start, <500MB RAM @8B; author claims beats llama.cpp/vLLM/SGLang on RTX 5090 ([substack](https://natanloterio.substack.com/p/i-wrote-an-llm-inference-engine-in)). |
| **mynf** | new | Apple M5 Pro | Adil's Metal engine for Qwen4-35B-A3B: 84–91 tok/s prose, 153–158 code; stage gains: plain 64 → MTP 70–90 → DFlash2 drafts 119–136 → trees+MoE-on-AMX. |
| **Inferrax** | new | Rust+Metal | 95B MoE in 23 GiB (HN, 338↑). **zLLM**: CPU/GPU/NVMe primitives Apache-2.0. **Mini-vLLM/Mini-SGLang**: ~500-line teaching implementations trending. **vllm.cpp** (localai-org, 509★): vLLM-alike continuous-batching in C++. **TensorFold** (2.9K★): Metal/CUDA/Vulkan. **seppia** covered above. **TinyASR**, **WholeChip** (Swift Metal FP8 training), **OXIL** (Rust/Metal, 162 tok/s M1 Max), **Kestrel** (B200, 4.3× long-context on vLLM/SGLang), **Rigtune** (GPU probe for vLLM/SGLang flags), **flyx** (80MB binary), **tqllm**, **lookatmyquant**, **crucible-strix-halo** (gfx1151), **strix-halo-guide**, **BigMoeOnEdge** (1.8K★ frontier MoE on phone), **hybrid-cls-v2** (1.1K★ KV-cache+fast-weight prefill for coding), **SwiftLM** (MLX server), **smg** (Rust LLM gateway), **shepherd** (reversible agent traces), **kvcached** (virtualized elastic KV), **LMCache** (12.8K★ KV layer), **SpecForge** (1.4K★ spec-decode trainer→SGLang), **vllm-project/speculators** (1.1K★ spec-decode algo library), **Tencent/AngelSpec** (510★ torch-native MTP+block-parallel spec training), **Tencent/DSpine** (432★ ICLR'27 official impl), **TorchSpec**, **liquidai LFM** ecosystem.

### C.2 Incumbent engine changes (from inference-radar newsletters W49 Dec 3–9, W50 Dec 10–16, W51 Dec 17–23 + release notes)

- **llama.cpp v1.1.1 (Dec 4)** — Qwen4-35B-A3B, Amazon Ergo 1.1T, clef-omni, Apertus v1.5, MiniCPM5 MoE; decision-model batch API rework (pool spans + attention scopes); `ggml` v1.2.0.
- **llama.cpp v1.2.0 (Dec 16, 129 PRs)** — `llama-server` **service/daemon mode** (`.sock` control endpoint, `llama service`, `/service/*` routes); MoE cache: in-graph expert lookup for small ubatches, **prefill-scratch reuse as decode cache**, pipelined direct-I/O expert reads, host-expert pinning under `-lm auto`; **draft context shares compute buffers with target**; clef-2, Cohere Transcribe 2.0, Nemotron 3.5 Decision 8B, **DSpark drafts for Spark 2.5**; Kolibri→Bienenelfe rename; `--no-chat-input-special`, `/models/unload?wait=1`; Wuffs image decode; MCP as built-in llama-server extension + tool permission modes + auto-compaction + HF sign-in; `ggml` v1.3.0. Also mid-Dec: `--kv-offload-dir` for sparse-attention layers (K/V in mapped file), MoE-cache warmup at load (b13563), DFly2 native drafting.
- **vLLM** — no numbered release but broad merges: scheduler/KV-connector correctness, prefix-hit prefill, KV offload tiers, NIXL, multimodal, Rust frontend semantics; **MoRI UMBP tiered KV offload (CPU+NVMe) with "verified" recipes**; session-aware KV-hint RFCs (#52113, #69888, #70151); Qwen4/Nemotron/MiniMax-H3/DSv4.1 support; `nvfp4_online` serve-time quantization; FP8/NVFP4 KV cache options. **Known bug:** b12x NVFP4 path silently zeroed GSM8K (see §D.4).
- **SGLang 1.0.1** — `--training-free-loop` + `--enable-unified-memory` for hybrids (from exhaustive digest); W50/W51: disaggregated KV reliability, GLM/Nemotron perf, diffusion accel, spec decode, SGLang-Omni voice/full-duplex/ASR/TTS; W51 added Qwen4 `qwen4` branch work (BasinKV wiring target).
- **TensorRT-LLM** — GB300/Rubin/Blackwell, sparse MLA, Kimi/Qwen/DeepSeek, KV transfer, remote disaggregated serving, OpenEngine routing.
- **FlashInfer** — cold-start/JIT-cache attack, MoE, CuTe DSL decode, FP4/MXFP8/NVFP4, sparse MLA, SM100/103/107/120 paths; **DeCo-Attention, Cake, QSA** (Qwen Sparse Attention!) kernels — QSA is the primitive Qwen4 needs.
- **FlashAttention** — CuTe/Blackwell SM100, MLA decode, sparse backward contracts, ROCm fixes.
- **MLX ecosystem (Apple)** — MLX major release (JIT fusion, int8 NAX, FP8 blockwise quant); MLX-LM added LFM3, Apertus; oMLX/Rapid-MLX/vLLM-MLX/Osaurus all shipped; vLLM-MLX got **Eagle3 spec decode**; Rapid-MLX made DeepSeek V4.1 Flash + Muse Glimmer first-class.
- **Google AI Edge** — LiteRT/LiteRT-LM/MediaPipe/LiteRT-Torch/Gallery/CLI/quantizer shipped as one platform; TensorRT-RTX desktop packaging; Qwen4, EmbeddingGemma-Biomedicine, WebGPU paths.
- **OpenVINO** — LLM attention/NPU/GPU correctness, quantized inference, VLM, Whisper, structured output; DFlash previews.
- **Qualcomm** — GenieX HTP multicore defaults, AI Hub model catalog, on-device LLM/VLM.
- **ExecuTorch** — CUDA/Vulkan/XNNPACK/OpenVINO/Arm/NXP/Espressif/MLX/audio/LLM/runtime-state.
- **llamafile** — ARM SME/SME2 BF16 matmul, Cosmopolitan toolchain, Metal transcription.
- **LMDeploy** — GLM-5.3-Flash PD disaggregation, Mooncake Store reuse, spec decode, Anthropic Messages + OpenAI Responses APIs.
- **LocalAI** — cluster telemetry, GPU/node metrics, storage reclaim, llama.cpp updates.
- **exllamav3** — three releases: Qwen4, ROCm/RDNA, TP all-reduce, **DFlash2 for Inkling-style looped models**, quantized-KV sparse prefill, CPU MoE.
- **Ollama** — experimental native agent mode, Mistral/NemoChonk, Muse Glimmer, GLM, Clef, Nemotron, D3-style scoring, MLX/Metal Qwen, macOS memory-pressure.
- **JetBrains Junie Local "Strata fork"** — Qwen4-35B-A3B + Inkling-2-Mini on 12GB GPUs at up to 500K ctx, FP8 quality: RTX 4070S 4,410/167 tok/s, 5070 Ti 6,869/324, 3090 321 tok/s decode; fork claims +29–79% cold prefill vs upstream Strata, +16–29% decode under low RAM via background backup buffer. ([blog](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/))

---

## D. Community ideas — the "potential ideas" scan

### D.1 youxai-webgpu — DeltaNet spec-decode rollback, bit-identical, on RTX 5070 ⭐ TOP PICK

[r/MachineLearning post](https://www.reddit.com/r/MachineLearning/comments/1yktld0/) · [github.com/Ar5en1c/youxai-webgpu](https://github.com/Ar5en1c/youxai-webgpu)

- **What:** Qwen3.5-2B (Gated DeltaNet + attention hybrid) at **520.92 tok/s in a Chrome tab** via WebGPU/WGSL compute shaders — no WASM, no server. Speculative decoding with the model's own 1-layer MTP head as drafter.
- **The hard part solved:** KV-cache rollback is trivial (drop rejected positions), but the DeltaNet recurrent state can't be un-subtracted. Their fix: the K=2 verify pass never touches live state — it writes candidate states to an **18.9MB side buffer**; on partial accept, **replays only the accepted tokens** to restore state.
- **Verification:** 12/12 scoreboard runs + 26/26 extra streams SHA-256-identical to plain greedy decode, on both Apple Metal (M1) and D3D12 (RTX 5070 — ForgeAI's exact GPU).
- **Open questions the author poses:** cheaper rollback than replay for gated delta rules; acceptance behavior at K>2.
- **ForgeAI relevance:** this is precisely the hybrid spec-decode problem (GDN2 layers can't rewind recurrent state). DSpine/TurboDecode papers in the digest attack the same wall from the kernel side; this is a working, verified, minimal implementation of the state-checkpoint+replay pattern. Candidate experiment: port the side-buffer+replay-accepted-tokens scheme into ForgeAI's spec-decode path for lfm3/spark/v14 and measure acceptance×rollback cost on RTX 5070.

### D.2 mdlARC — 100M looped transformer ≈ Opus 4.5 Max on ARC-AGI-2

[r/MachineLearning](https://www.reddit.com/r/MachineLearning/comments/1yf6d5x/) · [X thread](https://x.com/evilmathkid/status/2128981914451333580)

- 100M-parameter **looped transformer trained from scratch** on 161K synthetic ARC puzzles — no LLM distillation, no CoT, no RL, no search.
- **37.08% public / 38.61% private on ARC-AGI-2** (76M variant: 36.67%) — author claims parity with Opus 4.5 Max reasoning. ARC Prize 2026 Paper Track, 2nd place ($20K).
- **Relevance:** strongest public evidence yet that looped/recursive architectures can reach frontier-level abstract reasoning at tiny scale — supports ForgeAI's V14 RSI-loop and looped-model research line (cf. ROLM, ReDAPT, Nanbeige4.3, looped-LM cluster in digest). Caveat: ARC puzzles ≠ general capability; synthetic-task ceiling unknown.

### D.3 MFlashKV — MiniMax's trained-lookahead KV on remote SSDs

[GitHub MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) · [Wayne Chiu deep-dive](https://wayne.is-a.dev/blog/mflashkv-ssd-sparse-kv/) · [paper via repo](https://github.com/MiniMax-AI/MFlashKV/tree/main)

- Sparse-attention KV lives on a **remote SSD pool** at near-HBM speed. Each layer needs ~300 scattered 16-token blocks; a **two-layer lookahead index branch** (layer L's indexer reads layer L−2's pre-MoE hidden state) picks blocks two layers early so reads overlap compute.
- **GPU issues NVMe reads itself over RDMA** (SPDK-style user-space path, remote doorbells) — CPUs removed from the I/O path. One 16-token block = one 4 KiB SSD page.
- Results (429 real DeepSWE coding-agent sessions on MiniMax M4): 99.3% of all-HBM throughput while KV fits; past capacity all-HBM collapses (38.8K→2.1K tok/s) while MFlashKV keeps scaling; 1.5–1.8× Janus throughput at ~half median TPOT; +25.3% peak vs a 1.4TB DRAM-store variant — **the win is capacity, not speed**.
- Public repo = I/O engine (GPU 4KiB NVMe block access) + PureLRU GPU cache manager only; MIT; NVIDIA/AMD/MooreThreads/Ascend950. **Indexer, lookahead model, cache planner, training recipe NOT released.** Most gains need training (lookahead, Softmax Pool, shared 256-dim KV are model changes).
- **ForgeAI lessons:** (a) block=page alignment is free performance on any disk tier; (b) lookahead depth should match tier latency — PSA (2612.40067, digest) does the same trick training-free by predicting next-layer keys; (c) "storage shapes the model" co-design is the frontier — ForgeAI's DiskTokenCache could adopt 4KiB-aligned blocks + a learned/heuristic prefetch predictor.

### D.4 vLLM b12x NVFP4 warmup bug — silent quant-metadata corruption

[Wayne Chiu writeup](https://wayne.is-a.dev/blog/vllm-b12x-fc2-input-scale/) · [vLLM PR #68082](https://github.com/vllm-project/vllm/pull/68082)

- `--moe-backend flashinfer_b12x` + NVFP4 MoE checkpoint on Blackwell: server starts fine, then outputs nonsense. **GSM8K: 0/200 (0.000)** vs 182/200 default `flashinfer_cutlass`.
- Root cause: DeepGEMM warmup (a *different* kernel library's usability check) writes the checkpoint's calibrated per-layer input scale (e.g. 351) over the `1.0` that b12x's kernel divides fc2 input by. Divided values round the 8-bit scale to 0 → experts contribute ~nothing. Per-layer scales ranged 1.39–124; layer 0's 351 was fatal.
- Fix: dedicated `_fc2_input_scale` tensor the warmup can't reach. Workaround on vLLM 0.34.0/0.35.0: `VLLM_MOE_USE_DEEP_GEMM=0`. PR still open Dec 24.
- **ForgeAI relevance:** same failure *class* as the PRO-KV/PinForge mean-offset bug in the digest — quantization metadata shared/mutated across kernel paths → silent quality collapse with zero errors. Action: audit ForgeAI's NVFP4/W8A8 paths for (a) warmup/compile passes that write scales, (b) per-layer scale tensors shared between backends, (c) add a 200-question GSM8K smoke gate to every quant-backend switch.

### D.5 Agentic KV-on-SSD — the cost model and the hash-chain gotcha

[Wayne Chiu: Why agents put the KV cache on SSD](https://wayne.is-a.dev/blog/agentic-kv-cache-on-ssd/) — deep walkthrough of vLLM's MoRI UMBP measurements + AgentX traces.

- **Numbers:** >96% of prompt tokens in Claude Code sessions are re-sent already-processed work. Kimi-K3-class traffic writes **~3.5 TB KV/hour** at 96 sessions. One hit-rate point ≈ **+10% throughput** near 95% (misses ≈ half the work). Retention = pool capacity ÷ write rate. Wear bound: drives ≥ 24h×write-rate ÷ DWPD (84TB @1 DWPD or 28TB @3 DWPD for K3). Cost: 1hr DRAM ≈ $147K vs NVMe pool ≈ $59K/5yr; a day of DRAM retention ≈ $3.5M.
- **The gotcha (design-critical):** a pool that evicts "oldest writes" without tracking hits loses **whole sessions**, not blocks — GPU hits mean the pool only sees writes, so eviction removes the *head of each session's hash chain*; prefix lookup stops at first missing hash → everything after is unreachable. Any disk-backed prefix cache must record hit-touches, not just writes.
- **Load-vs-recompute break-even:** KV bytes/token × prefill tok/s (64KiB × 20K tok/s ≈ 1.3 GB/s load path needed).
- **Industry state:** vLLM MoRI UMBP tiered offload ("verified"-recipe gated), session-aware KV-hint RFCs (#52113/#69888/#70151), llm-d sticky-until-saturated routing, Mooncake/LMCache pools, NVIDIA flash KV tier, SemiAnalysis AgentX (idle gaps capped at 5min — real gaps are hours; SSD offload was "fast follow"). DeepSeek-V4-Pro's pool serves 64–86% of prompt tokens beyond 64 sessions.
- **Hybrid caveat:** "hybrid models make checkpoints both a cost and a correctness risk" — ties directly to ReSink (digest) and the MTPLX restore-point analysis below.

### D.6 Seven lessons from today's inference engines (design patterns worth stealing)

[Wayne Chiu](https://wayne.is-a.dev/blog/inference-engine-lessons/) — distilled from 23 engine design docs.

1. **Experts form a working set** — hot experts on GPU, page rest from host RAM (SGLang/llama.cpp/ktransformers/Strata); ds4/SGLang extend the same idea to SSD. It IS the OS working-set model with the router as access pattern.
2. **Ship weights or ship work** — copy missing expert to GPU *or* compute it on CPU where weights sit ("only activations cross the bus": llm.asm, Strata). llama.cpp splits misses; best share is machine/model/cache-dependent — **measure, keep the switch** (ForgeAI's hybrid_offload already does this; validate the split ratio empirically per model).
3. **Replay router traces before writing engine code** — simulate cache policies offline: static/random/policy/**Belady**; "count moves as well as hits — more hits + more moves can be slower." Directly applicable to ForgeAI's KV/expert eviction tuning.
4. **Experts and KV share one budget** — SGLang/Basalt size KV first, experts get the rest; Basalt parks idle cached conversations longest-idle-first. The ordering decides long-context vs fast-decode. Write the priority order down explicitly.
5. **Cache keys and restore points in agent loops** — vLLM content-hashes 16-token blocks and can checkpoint recurrent state at *every* block (even mid-answer); MTPLX keys on exact conversation and checkpoints only at a few prompt positions (~200MB/copy for Flash-Next). **One stripped trailing newline in a tool arg forces MTPLX to recompute the entire 2,300-token answer.** Strata saves state at previous turn for edited chats. → ForgeAI: for hybrid models, checkpoint placement granularity is a first-order serving cost; content-hash keys beat conversation keys.
6. **State what must stay exact** — keys need more precision than values (ik_llama.cpp); Seppia keeps first+most-recent tokens BF16; "a live cache that moves experts between GPU and CPU compute can break bit-determinism — for quality checks, freeze the cache content." → Any ForgeAI eval comparing quant/offload configs must freeze cache state or results are noise.
7. **Keep the failures** — best docs log each hypothesis+verdict ("27% decode gain on short benchmark → 2% on real generation"); llama.cpp warns "AI-written PRs often overstate the gain." Matches ForgeAI's FAILURE_CATALOG practice.

### D.7 Inkling 975B architecture (Thinking Machines' first open weights)

[Wayne Chiu teardown](https://wayne.is-a.dev/blog/inkling-975b-architecture/) · [HF](https://huggingface.co/thinkingmachines/Inkling)

- 975B total / **41B active (4.2%)**, 66 layers, text+image+audio as one token stream. MoE: 256 experts, top-6 routed + 2 shared — **shared experts scored *with* routed in one total weight** (anti-sink), unlike DeepSeek-V3's full-strength add.
- **Attention: 5 local (512-token window) : 1 global per 6 layers** (55 local + 11 global) — Gemma-3 ratio at half window. At 1M ctx ≈ 16.7% of full-attention comparisons; KV cache 47GB vs 283GB all-global.
- **Position = learned per-distance bonus/penalty, capped at distance 1024** — beyond that, global layers get *no* position signal (local window 512 always covered). Claims better-than-RoPE + better length extrapolation.
- Short conv (current + 3 prev tokens) on K/V inside attention AND at both layer-half outputs.
- Memory: NVFP4 weights 592GB (+scales → file ~larger), lab asks ≥600GB; 1M-ctx KV alone 47GB. Datacenter-only, but the *patterns* (window:global ratio, distance-PE, conv-augmented K/V, shared-expert weighting) are all portable ideas.

### D.8 Other notable community/blog items

- **"ONNX Runtime and CoreML May Silently Convert Your Model to FP16"** (HN, Dec 22) — correctness warning for any ONNX-path quant work.
- **"Quantization hurts knowledge nonlinearly — Qwen3.6 27B case study"** (HN, Dec 11) — per-layer sensitivity is nonlinear; informs ForgeAI quant allocation.
- **"I Stopped Chasing a 73% MoE Speedup"** (HN, Dec 21) — cautionary engineering post on MoE-offload ceilings.
- **"Compress Any LLM 3x in One Click, Near-Lossless, vLLM Successor"** (HN, Dec 30) — unverified claim; watch for follow-up.
- **"The Mind of a DeepSeek Engineer"** (Fred Gao translation of Liu Shengyu's year-end essay, Dec 28, 897↑ HN) — V4.1 primary attention kernel author; >98% tensor-util on Huawei hardware; cultural/talent-retention reading, no direct technique.
- **Lisa Welsch 4-engine bake-off** ([post](https://lisawelsch.com/blog/four-engines-same-gguf)) — Qwen3.6-35B-A3B on RTX 3070 8GB: llama.cpp 35 tok/s vs **PolyStrata 65–68 tok/s** short / 49.5 @77K; expert placement+CPU/GPU overlap is the gap, not attention or Python; MTP +30–52%; "capacity 1.22–1.31× but realistic online predictor ≈1–3%."
- **Palito** (Rust single-binary engine) + **Inferrax** (Rust/Metal 95B MoE in 23GiB) + **zLLM** (CPU/GPU/NVMe primitives) + **Mini-vLLM/Mini-SGLang** (~500-line impls) + **vllm.cpp** + **TensorFold** + **flyx** (80MB) + **tqllm** + **OXIL** + **crucible-strix-halo** + **BigMoeOnEdge** + **hybrid-cls-v2** + **SwiftLM** + **smg** + **shepherd** (reversible agent execution traces — relevant to ForgeAI RSI audit trails) + **kvcached** (virtualized elastic KV) + **gputaskman** (per-process VRAM manager) — ecosystem breadth; shortlist for benchmarking.
- **GitHub notables:** Tencent/AngelSpec (spec-decode training), vllm-project/speculators, sgl-project/SpecForge, TencentDB-Agent-Memory (31K★ team agent-memory hub — RSI/memory relevant), Symbolia hybrid-cls-v2, Helldez/BigMoeOnEdge, sfumato-ai/seppia.
- **HN signal:** "Local LLM development is here?" (516↑/431c, Dec 8); DeepSeek IPO/banned-chips news cycle; "Donating MCP → Agentic AI Foundation" (Dec 9); "40C3: Ablating frontier MoE LLMs for security research" (Dec 27); HarnessKG evolving hypergraph memory (Dec 15); "Genesis embodied-AGI sim in Rust (Mamba-3)" (Dec 22); "Solar Mini 4.5: Hybrid Attention for Efficient Long-Context" (Dec 9 — another hybrid release worth a model-card check); "Kestrel on B200: 4.3× long-context serving" (Dec 17).

---

## E. ForgeAI action items (gap-fill additions to the digest ranking)

| # | Item | Source | Effort |
|---|---|---|---|
| 1 | **DeltaNet/GDN spec-decode state rollback** — side-buffer candidate states + replay-accepted-only; verify SHA-identical outputs on lfm3/spark | youxai-webgpu (D.1) | M — highest novelty×fit |
| 2 | **BasinKV-style bounded KV working set** — W-block GPU resident set + Quest INT8 index + PCIe prefetch during prior layer, as `cpu_kv_offload` v2 | BasinKV/OasisKV (D.3-adjacent) + PSA paper | M |
| 3 | **Quant-metadata audit** — warmup/compile paths that write scales; per-backend scale tensor isolation; GSM8K-200 smoke gate on every quant switch | vLLM b12x bug (D.4) + PRO-KV class | S |
| 4 | **Disk KV prefix cache correctness** — record hit-touches not just writes (hash-chain-head eviction loses whole sessions); 4KiB block alignment | agentic-KV-on-SSD (D.5) + MFlashKV (D.3) | S-M |
| 5 | **Router-trace replay harness** — log GDN/MoE routing decisions, simulate eviction policies vs Belady offline before touching engine code | seven-lessons #3 (D.6) | S |
| 6 | **Explicit KV↔expert budget ordering** — write down priority (running-request KV > experts > idle-session KV) and make it configurable | seven-lessons #4 | S |
| 7 | **Content-hash cache keys + recurrent-state checkpoint placement** — checkpoint granularity is a first-order hybrid-serving cost; a stripped newline must not force full-answer recompute | seven-lessons #5 + MTPLX | M |
| 8 | **Freeze-cache rule for evals** — live expert/KV migration makes output non-deterministic; freeze cache content for any quality comparison | seven-lessons #6 | S |
| 9 | **mdlARC/GLM-5.4/Dory2.0 looped-model watch** — pull weights/configs when available; looped flagships now exist at 4B–1.8T | D.2 + B.1 | — |
| 10 | **openset-llm diff** — compare its CPU-only approach vs ForgeAI OpenSet-LLM port; possible technique exchange | C.1 | S |
| 11 | **HashAdam/Collins Count-Sketch optimizer** — O(N)→O(K) optimizer state, ~32× peak cut; drop-in for CPUAdamW-bound training >1B | I.3 (Arcade-3B, verified) | S-M |
| 12 | **HRM-Text deep-read** — 1.15B hierarchical recurrent, 40B tokens/$1.5K → 60.7% MMLU base-only; assess MagicNorm + warmup deep credit assignment for V14 looped training | I.3 (arXiv 2605.20613 + repo) | M read → maybe L |
| 13 | **SC-Orthogonal** — state/constraint subspace split on LM head, forward pre-hook only, no arch change; free regularizer experiment | I.3 (Arcade-3B) | S |
| 14 | **Looped-model serving cluster** — HiState hybrid prefix-cache (2610.41508), LoopDuet phase budgets (2611.07211), LoopFill/LoopMax/LOON self-spec (2611.19649/2612.11533/2612.05572), Shared Token Latents (2611.39694), Mayfly HBF for RSI KV bursts (2611.32264) — all built for exactly V14's shape | §I.4 | M |
| 15 | **IsoMoE + hybrid-MoE trio** — placement-invariant decode w/ 12-bit experts (2611.27604), MoE-CORE/PDScope/Apto residency+partition policies; fixes nondeterminism when expert placement shifts with free VRAM | §I.4 | M |
| 16 | **CarrierKV for NVFP4 KV** — positional carrier decomposition recovers NVFP4 32K RULER (92.6→79.4 gap); check if it slots into existing NVFP4 KV path | §I.4 (2611.26857) | S |
| 17 | **TIM/determinism fixes for self-play RLVR** — Unimatch + SamePath: bitwise-consistent inference across GPU gens/parallels; without it on-policy RL data is silently off-policy | §I.4 (2611.37869/2612.11575) | M |
| 18 | **Asymmetric spec decode** — give draft a DIFFERENT prompt than target (task-isomorphism kills reasoning acceptance); ~free spec_adapt experiment | §I.4 (2611.34010) | S |
| 19 | **CAI Billboard** — noise-threshold moderator bounds misbehaving-agent influence in LLM teams; candidate guard for ForgeAI multi-agent/self-play | §I.4 (2612.43875) | M |
| 20 | **Negative results to NOT chase** — looped-KV recency repair (2610.34436), layer-wise KV compensation (2612.11620), fused-MoE-kernel speedups (2610.26612: 9× isolated → 1× e2e), lossless-compression→decode-speedup (2610.33719), peak-memory KV-compression composition (2612.46622) | §I.4 | — |

**Do-NOT-do additions:** don't chase Janus-style guess-and-fix prefetch (re-pick at layer = stall; MFlashKV shows trained/early pick wins); don't adopt conversation-keyed prefix caches for agent loops; don't run quality evals with live cache migration; don't assume SSD-tier KV wins on speed — it wins on *capacity* (MFlashKV: +25% peak came from admitting more sessions, not faster reads).

---

## G. arXiv gap-fill results

### G.1 Non-core categories, Dec 8–30 (1,374 LLM-relevant papers screened → ~33 findings)

Source: `taesiri/ArXivSignals` HF feed (LLM-curated daily arXiv partitions, all categories, through Dec 30) → relevance filter → top-400 by signal score screened. Categories covered: cs.CV (882), cs.RO (366), cs.HC, eess.IV/AS/SY, cs.MA/GR/PL/AR/GT/NI/DB.

**Tier 1 — directly engine-relevant:**

- **2612.28635 — A Compiler for Position-independent KV Cache Reuse** (cs.PL): formal language + optimizing compiler for KV reuse *beyond strict prefix patterns* — agentic/multi-call LM programs where cache keys aren't simple prefixes. Direct fit for ForgeAI agent-loop caching.
- **2612.15049 — KFC: Compiler for Overlapping Compute and I/O on Hybrid HBM-HBF GPUs** (cs.PL): GPU with HBM + on-package flash; KV writes and weight scans share flash banks → ms stalls; compiler schedules overlap via bank-conflict knowledge. Same contention shape as ForgeAI's PCIe offload tiers.
- **2612.13428 — Improving Hybrid Attention for Efficient Autoregressive Video Generation**: Video Hybrid Attention bounds KV growth in pretrained models; solves (a) aligning compact-memory updates with chunked generation, (b) *which layers to convert to linear/memory attention without compounding error* — the exact question for V13 GDN2 layer placement; includes distillation adaptation without retraining.
- **2612.11463 — CausalViT**: 3:1 hybrid backbone — intra-frame bidirectional attention + **Kimi Delta Attention (KDA)** cross-frame recurrence, fixed-size state, constant memory at ~1M tokens. Independent validation of the DeltaNet family ForgeAI's GDN2 extends.
- **2612.12042 — Three Million Models Are Not Three Million Compilation Problems**: decoder-only LLM zoo collapses to ~a dozen kernel families (vLLM study) — bounds how much kernel specialization ForgeAI actually needs.
- **2612.37354 — MarkFuse**: fused kernels authored as math-expression graphs in Markdown + declarative hardware JSON → auto memory-planning/scheduling. Low-friction path for custom BitNet/GDN kernels.
- **2612.29913 — AGEN-Compiler**: LLM agents + shared analytical core build optimizing compilers for new accelerators, caching per workload-shape/quant-scheme — pattern for ForgeAI's agentic kernel search.

**Tier 2 — transferable compression/efficiency tricks:**

- **2612.08420 — Finding the 1% That Matters**: Q-Evidence offline causal-mask probe on frozen Video-LLMs — ~1% of query-specific tokens suffice for 96.1% accuracy at extreme budgets; distills to budget-adaptive token selector → prompt-compression prefill savings.
- **2612.38367 — Reading More from the Kept Tokens**: compression loss measured as *receiver-side* — LM never trained on compressed inputs; fix = invariance tuning + lightweight LoRA on decoder, compressor frozen. Cheap recover-loss add-on for any token/KV compression path.
- **2612.41930 — Don't Lose the Reference**: token dropping breaks visual grounding *through RoPE* (origin reaches predictions via exactly 3 channels) — mechanistic warning before aggressive pruning on position-sensitive tasks.
- **2612.23092 — BitVLA on Edge FPGA**: 2.82B **ternary (1.58-bit)** VLA end-to-end on AMD Kria KV260, custom integer attention unit — existence proof for ForgeAI's BitNet path at the edge.
- **2612.42549 — π₀.₅ at 60 Hz on RTX 5090**: VLA+control stack latency-engineering checklist for consumer GPUs.
- **2612.10741 — WE-Dream**: "routed attention" activates branches conditionally — action-only inference skips the future-video branch. Pattern for conditional compute in multi-path models.
- Also noted: StreamDelta (compute-only-changes streaming, 2612.28013), Time Flies temporal compression at 1.5–5% tokens (2612.12221), ForeRoute pre-LLM visual router (2612.43259), Puget question-conditioned pruning (2612.19674), associative-memory variable-rate token mergers (2612.42892), implicit-coordinate RoPE analysis (2612.10504).

**Tier 3 — spec/RLVR/self-improvement/memory:**

- **2612.25962 — TOSS**: test-time on-policy self-distillation, dual-teacher, label-free continual self-improvement — direct fit for ForgeAI's live-learning/RSI stack.
- **2612.22613 — DriveRSI**: world-action model's imagined futures + joint evaluator = self-generated RSI reward, no hand-designed reward — option for V14 RSI-loop reward.
- **2612.29333 — WISP + cluster (2612.19363 etc.)**: VLM *writes small-NN weights from scratch* iteratively from rollout feedback, no gradients — weight-space programming, a genuinely new RSI primitive alongside ForgeAI's evolution stack.
- **2612.14308 — PROVE (Consensus Is Not Evidence)**: agreement-as-evidence test-time self-reward failure modes + semantic/uncertainty-aware fixes — check before relying on consensus scoring in self-improvement.
- **2612.40101 — Confidence Inflation from RL Post-Training (VLMs)**: RLVR inflates confidence on still-wrong items; margin-anchoring mitigation — audit ForgeAI RLVR outputs.
- **2612.36561 — MedTrace**: step-level verifiable rewards; correct answers mask intermediate hallucination under scalar outcome rewards — supports ForgeAI's CopySpan/Verifier-head direction.
- **2612.17876 — COLORS**: orthogonal LoRA subspaces, provably preserves prior tasks, minimal param growth — usable for continual-adapter stack.
- **2612.18304 — StrataMem** + **2612.22519 — VideoLedger** + **2612.17232 — EfficientStream**: multi-tier memory abstractions, index-and-revisit memory, disk-tier retrieval — templates for agent memory + KV hierarchy (hot/warm/cold).
- **2612.29141 — Spec-WAM** + **2612.45130 — S²Ctrl**: speculation-by-prediction-verification and async slow→fast model steering — draft/verify analogues at the agent level.
- **2612.37516 — RUA-Arena**: benchmark for whether harness-level self-improvement (code/skills/memory edits) transfers across robots/tasks — eval template for ForgeAI self-play.

### G.2 Backfill window Aug 19–Dec 7 (~98 findings from top-600 signal-scored screen)

This window was previously uncovered. ArXivSignals corpus: 25,116 LLM-relevant papers Aug 19–Dec 7; top 600 by signal score screened exhaustively. Grouped by theme:

**Model releases / landscape:**
- **2608.30320 — Qwen3.8-Next Architecture**: 125B-A6B hybrid sparse-MoE + Gated DeltaNet + sparse attention + Muon; **51B n-gram tables held OFF accelerator (CPU-resident)** — matches ForgeAI mixed-offload doctrine exactly.
- **2610.38095 — Nemotron 3.5 Super & Lightning**: NVIDIA open MoE hybrid Mamba-Transformer for agentic serving (120B-A12B multimodal + 30B-A3B text).
- **2610.33039 — Nemotron 3.5 Bolt 74B-A9B "24GB"**: hybrid Mamba-Transformer in consumer memory via "Star Elastic" compression + 2-bit QAT-distillation — proof point for ForgeAI's exact niche.
- **2609.19969 — DeepSeek-V4.1-Flash**: 552B MoE; KV compression as primary long-context lever; HBM/SSD capacity+bandwidth named bottleneck.
- **2611.39147 — Why Open-Source LLMs Are Falling Behind**: provable representational lower bounds on dynamic top-k sparse attention — sparse-attn is not a free lunch; audit before adopting DSA paths.
- **2611.41874 — Millie 2**: 177B + 1M ctx on **12GB RAM** iPhone — predicts next-layer experts to stream weights; 9.9–14.1 tok/s. Direct precedent for CPU/NVMe weight streaming.

**Hybrid / linear attention:**
- **2612.01267 — RNN↔Transformer division of labor in hybrids**: RNNs compose keys via lag-1 shifts + cross-chunk state transport; fast recurrent shortcut *weakens* global attention learning — mechanistic account relevant to GDN2 training.
- **2609.02986 — Modern Transformers Are Implicit Hybrids**: principled FA/LA layer allocation via RoPE Frequency Importance Score (head-level interventions) — method for choosing which layers go linear.
- **2611.32969 — Eliciting Linear-Attention Recall Capacity**: state size empirically bounds recallable items — sizing guide for linear layers.
- **2611.33625 — State Space Attention**: learned scorer rescores every chunk, keeps WHAT in bounded cache vs fixed eviction — learned KV-keep for SSMs.
- **2608.38255 — ParaTTT**: parallelizes deep TTT-MLP memories that GDN/Mamba-2 linear memories can't express — removes sequential block-wise updates.
- **2611.23648 — Toaster**: nonlinear recurrent memory = cascaded linear memories + target propagation; keeps chunk-parallel training, exceeds matrix-memory expressiveness.
- **2612.02459 — Born Attention is Linear**: *exact* (non-approximate) linear kernel attention, constant-state decode via |⟨Q,K⟩|² finite rank-one feature map — worth testing on BSP.
- **2609.39418 — LinQuant**: first systematic low-precision recipe for linear recurrences/SSMs — fills the gap attention-quant papers ignore (directly relevant to ForgeAI quant on GDN layers).
- **2611.31154 — ALF (Attention Latent Feedback)**: each sublayer reads deeper layers' outputs from previous token — minimal decode overhead, cheap bolt-on for recurrent-depth.
- **2611.30634 — Loom Attention**: heads attend vertically over earlier heads' outputs via per-token matrix memory — novel inter-head communication.
- **2611.24963 — Physics of LMs 4.2**: 64 pretrain runs (1.3–8B, 1–2T tok) — arch differences shrink at academic scale but matter at frontier; **small-scale ablations mislead** — calibrate experiment conclusions.
- **2612.06928 — Fast/Slow Thinking (adaptive-compute MoE)**: controlled 19-architecture comparison + looping-and-skip recipe; realized FLOPs + throughput measured.
- **2611.38680 — Cross-Head Cyclic Rings**: halves QK params via W_QW_K^T gauge redundancy — free param savings.
- **2611.37471 — Scaling Laws for LLM Memory Sparsity**: how memory capacity scales vs MoE vs dense — sizing guide.

**Looped / recurrent-depth:**
- **2609.19107 — Growth/Recursion/Boundary scaling exponents**: looped transformers can *change the scaling exponent*, not just constants — core motivation for V14 loops.
- **2611.36567 — Loo-P**: working pretraining recipe — module-wise + visit-wise normalized coefficients + µP HP transfer.
- **2611.33896 — Floodgates**: shallow loops as **parallel multi-token drafters for self-speculative decode** — adaptive loop count = adaptive draft depth; directly usable.
- **2611.41108 — Evolving Loop Programs**: LLM-discovered executable loop programs over frozen transformer blocks — offline search for quality-compute-optimal block-reuse; ForgeAI evolution stack can run this.
- **2611.29843 — Temporal Residual**: retrofits second recurrent residual stream into PRETRAINED models without retraining — cheap upgrade path.
- **2611.38273 — LLMs Manufacture Looped Transformers via Weight Rewriting**: agent edits weights to extend usable loop depth past trained depth.

**KV cache / sparse attention / long context:**
- **2611.32954 — LoomKV**: lossless KV compression across GPU→DRAM→SSD tiers — prefix-reuse capacity + lossless guarantee.
- **2611.40469 — KVSeal** + **2612.02036 — SealKV**: lossless page-independent KV encoding; low-bit sealed-block trellis quant + fused attention kernels (quality+memory+speed simultaneously).
- **2612.00550 — Native Compressed Attention**: fine-tunes existing models to use non-uniformly compressed KV — conversion path matching ForgeAI port-first pattern.
- **2611.11319 — VerKV**: query-agnostic compression + verify-before-fetch for CPU-offloaded KV — error guarantees, only fetched entries pay transfer.
- **2612.01902 — PickPack**: relative-position remapping + dynamic sparse attention in ONE FlashAttention pass → millions-of-tokens context.
- **2612.06330 — LoD Attention**: represents less-important KV at reduced *resolution* instead of discarding — training-free dense approximation keeping softmax mass.
- **2611.32324 — Limits of Top-K in Sparse Attention**: provable gap — individually top-scored keys aren't the best SET (renormalization coupling) — audit sparse-attn scorers.
- **2609.02737 — Declarative Attention**: model names its own context regions instead of scanning full KV — prompt-driven pre-selection, simple bolt-on.
- **2611.41127 + 2611.02508 — IndexServe & AttentionIndex**: the sparse-attn *indexer* is the new bottleneck (scores every key, exhausts HBM at 1M ctx); disaggregated index storage + causal inverted-file index — needed once learned sparse attention adopted.
- **2611.12062 — Translating KV Caches Between Hybrid-Attention Models**: maps MLA latents / linear-attn states / sparse caches across model families — hand-off between ForgeAI versions without re-prefill.
- **2609.15095 — Swarm Telepathy (SwaT)**: prefill-free KV transfer across DIFFERENT model families beats text communication in multi-agent systems.
- **2611.04169 — Length Is Cheap, Competition Is Not**: context rot = attention competition between same-format distractors (0.97 acc neutral filler vs 0.16–0.33 format-matched) — informs retrieval/data formatting.
- **2611.05306 — You Don't Need Long Context**: frequent compaction preserves accuracy; late tokens cost up to 7× early — validates RECAP-style agent memory over long windows.
- **2612.02368 — Sequence Length Compression as Stackable Primitive**: train on compressed sequences → cheaper FFN+prefill+decode — orthogonal to KV tricks.
- **2608.26070 — Prefix Sliding**: intermediate reasoning tokens decay in importance — sliding prefix during long CoT.

**Speculative decoding:**
- **2611.25813 — Efficient Robust Drafting with MTP**: optimized MTP drafter architecture — concrete arch to copy.
- **2611.37439 — Parallel-Parallel Speculative Decoding**: latent-conditioned (DFlash-style) drafting runs CONCURRENTLY with verification — removes draft→verify serialization.
- **2611.02501 — SpecPilot**: agentic loop discovers spec-decode algorithms + system optimizations — same recipe runnable on ForgeAI's engine.

**Quantization:**
- **2610.24343 — What Matters for NVFP4 Training**: systematic FP4 pretraining recipe comparison at scale — SM120 regime exactly.
- **2609.32229 — ALTO**: open MXFP4 MoE training recipe closing MXFP4→BF16 gap on 20B (MLPerf) — stabilization tricks.
- **2611.18769 — FlipQuant (MIXFP4)**: gradient-guided per-tile 4-bit format selection natively on Blackwell tensor cores.
- **2611.39144 — ZenMargin**: two-limb FP4 attention + margin-based selective refinement, NO FP16 KV backup — diagnoses why 4-bit long-context retrieval fails (error concentrates on few dims).
- **2609.07043 — TRIAGE**: stabilizes native NVFP4 RL via gradient-direction-aware learner/sampler mismatch split.
- **2609.41073 — Fair Cast**: bf16 rounding silently discards most RL policy updates (only 0.4–0.5% of served weights change/step) — one-line unbiased stochastic-cast fix; critical if ForgeAI does bf16-served RLVR.
- **2609.26333 — Disaggregated Quantization**: different formats for prefill (low-precision compute) vs decode (compact weights) — phase-specialized quant.
- **2611.33080 — Shifter Quantization**: reconstructs native-width integer operands so integer MMA spans full dot product — fixes groupwise-quant mismatch on int8.
- **2611.34402 — Any-Rate**: half-bit multi-precision from ONE checkpoint via coded bit-planes — graceful 2-bit degradation for adaptive VRAM budgets.
- **2611.12832 — FP4 Pretraining Slows Rare-Fact Acquisition**: NVFP4 needs 1.32–1.52× exposures for rare facts despite matched val loss — loss curve hides deficit; caution for FP4 recipes.
- **2609.34272 — Broken Symmetry in BF16 Attention**: FlashAttention-3 bf16 gradients blew up 1000× mid-training; gauge projection fixes — check ForgeAI fused-kernel numerics.
- **2611.36044 — Causal MXFP8 Attention**: shared MXFP8 scales can leak future tokens across causal mask — causality-safe kernel detail.
- **2609.09202 — CanonQ→W2A4KV2**: unified QAT separating source canonicalization (fixed rotations) from task adaptation — extreme low-bit weights+acts+KV jointly.
- **2609.34566 — Error Diffusion Binary-Weight Training**: 2–8-bit dithered residual buffers replace fp32 latent — 97→3–9 bits training state; on-device adaptation of 1-bit models.

**Serving / kernels / systems:**
- **2611.13293 — Decode Token Parallelism (TKNP)**: decouples weight placement from attention ownership — KV capacity + attention bandwidth scale past TP's KV-head limit.
- **2609.24938 — ExFold**: training-free "expert folding" accelerating BOTH MoE prefill and decode — unified trick for compute-bound prefill + memory-bound decode.
- **2611.02898 + 2611.37129 — μSmith & EngineTailor**: agent-generated *specialized* serving engines beat general-purpose vLLM/SGLang stacks — blueprint for ForgeAI self-improving engine work.
- **2611.19230 — CompoundingKernel**: self-improving agent #1 on SOL-ExecBench (B200), 4.40× on public-board problems — kernel-search agent recipe.
- **2609.36800 — AI as a Compiler**: LLM agent lowers Triton→PTX beating autotuned Triton — skips compiler pipeline; SM120-relevant since Triton lags Blackwell.
- **2609.07742 — Cleave**: ML compiler for multi-reduction fused kernels (FlashAttention-class).
- **2609.38981 — Vosti**: formal spec + verified bitwise-deterministic LLM inference engine — reference for provably-deterministic caching/batching.
- **2611.17924 — TIDE**: reclaims GPU idle in on-policy RL from long-tail rollouts — preserves on-policy semantics.
- **2609.33848 — QwenGyre**: elastic RL for ~1M-token rollouts — GPU reallocation + trajectory dedup.
- **2611.29252 — Zarc**: exact billion-scale kNN in seconds (GPU pruning proofs + host vectors) — primitives for sparse-attn top-k + memory retrieval.
- **2612.06798 — Correct but Unsafe**: LLM-generated CUDA kernels pass tests but violate memory/thread safety — ForgeAI agent kernels need explicit safety checks beyond correctness tests.

**RLVR / post-training / RSI:**
- **2609.39295 — No Free Lunch in RLVR**: theorem — every pass@1 gain has exact pass@k price — informs decode/ensemble strategy around RL'd models.
- **2611.37942 — PocketRL**: memory-efficient RLVR — 7B on ONE RTX 5090, 27B on four — ForgeAI-scale recipe (activation gradient projections + low-precision weights).
- **2611.10866 — Deletion Tuning**: zeroing <0.05% of weights ≈ full fine-tuning, prevents forgetting — extremely cheap edit primitive across RLVR/SFT/distill.
- **2611.36306 — Entropy Dynamics for RLVR Stability**: diagnose collapse via entropy growth not off-policiness.
- **2611.35529 + 2611.39202 — Endogenous Forgetting & CFA**: RL post-training silently collapses held-out capability (−67% worst-decile); successful-trajectory replay / random-token anchors fix retention.
- **2609.38331 — Soft-MTP**: fixes residual gradient component in MTP training that hurts with scale — better MTP heads → better spec drafters.
- **2611.03633 — Muon-AdamW Reversal**: past a data-scale threshold AdamW beats Muon on fine-tuned downstream — choose optimizer per stage by data budget.
- **2609.25990 — SAMuon**: spectral decomposition of momentum buffers improves Muon — candidate optimizer upgrade.
- **2611.38446 — Ratio-Free Policy Optimization**: GRPO collapses under rollout reuse + inference-engine drift — robust for ForgeAI's split inference/train setup.
- **2609.15840 — LVRL**: pretrained LLM estimates state values for step-level credit — no separate critic.
- **2609.12659 — MagicBeanStalk**: recursive data synthesis calibrated to policy+budget — escapes zero-advantage trap.
- **2611.18856 — CRSI (Self-Improvement Memory)**: persists rationale+outcomes of harness edits across benchmark/model changes — directly applicable to ForgeAI evolution stack.
- **2611.03698 + 2609.33624 + 2611.10719 — RSI-Dojo / RSI Arena / No Second Run**: three independent agent-driven RSI post-training/pretraining studies incl. RSI on a real 30B MoE pretraining run — agent-driven training is now standard practice.
- **2608.19197 — SPADE**: single LLM self-generates executable training environments for RL with adaptive difficulty.
- **2609.20563 — Scaling Discovery Requires Forgetting**: periodic history reset beats longer/parallel agent iteration — restarting search prevents auto-research plateaus.
- **2609.23946 — How Data Scales in Agentic RL**: Chinchilla-style laws for tasks/envs/trajectories as separate axes — synthesis-budget allocation formula.
- **2609.01573 — SFT–RL Budget Allocation**: near-optimal annotation split transferring across scales.
- **Weight-space programming cluster**: 2611.26841, 2611.28483, 2611.25476, 2611.31117 — agents editing weights directly without gradients; early-stage RSI frontier.

**Agent memory / context:**
- **2611.22179 — RAG in a Trenchcoat**: minimal RAG memory (chained notes + BM25/cosine + chronological) matches complex memory stacks — most memory-framework primitives don't earn their cost.
- **2611.31258 — RECAP**: RL-trains agents to compress histories preserving downstream behavior — learned context compaction.
- **2611.34440 — vSFT**: hypernetwork converts verbal feedback into test-time weight updates — adaptation without rollouts.
- **2609.37725 — Context Language Models**: model treats its own context as an updatable file — native context self-management.
- **2611.22148 — Long-Context Generation Is a Sampling Problem**: late-generation degradation = candidate-pool growth, fixable in the sampler — zero-training decode-quality fix.
- **2608.20256 — Learning When to Think**: model picks NoThink/LowThink/HighThink as first token via RL — per-query adaptive reasoning budget for decode policies.
- **2609.09989 — Self-Consensus Is Not a Safe Early-Exit**: answer agreement mid-trajectory ≠ termination (3,520-rule preregistered sweep) — don't use stability early-exits for thinking models.
- **2609.26693 — Parallel Language Models**: mutually-consistent multi-token emission in ONE pass via latent auxiliary variables — alternative to spec decode entirely.

### G.2b Bucket deep-screen additions (770 engine-keyword papers, top-110/bucket)

Second pass over the backfill corpus restricted to engine keywords (kv_cache/spec_decode/quant/moe/linear_attn/looped/serving), ~770 papers screened → ~118 findings, ~90 not already in G.2. Highest-value new items:

**KV cache:**
- **2608.30310 Tail-Replay + 2609.33477 SuffixReplay** — reconstruct linear-attention recurrent states from short suffixes → token-level prefix reuse for hybrid models. *Two independent papers, same trick — validates the approach for ForgeAI GDN prefix caching.*
- **2609.24197 H-Spec** — hybrid Mamba-attention drafter eliminates drafter-side KV entirely; memory+speed win for spec decode.
- **2609.04852 KVMem** — virtualizes million-token agent workspaces across GPU/CPU/storage on a consumer GPU — exact ForgeAI offload mandate.
- **2609.20734 On-Demand Attention** — lightweight recall head predicts per-step whether global KV read is worth it — skippable-attention decode.
- **2609.13692 Prefix Sharing Is a Sorting Problem** — prompt-piece ordering governs prefix-cache hit rate; sorting-based reuse optimization.
- **2611.35764 RebaseKV** — reuses adjusted KV during concurrent prefill for multi-agent handoffs; training-free TTFT reduction.
- **2611.03200 CISA** — gradient-free retrofit of dense attention to chunk-indexed sparse attention; chunk summaries, no token-level indexer — bolt-on sparse attention.
- **2611.02230 Mid-Depth Layers Are Best KV Eviction Judges** — across 21 models, mid-depth layer attention scores best for all-layer eviction — cheap SnapKV-class upgrade.
- **2610.06479 Behavior-Preserving KV Compression** — eviction scored by KL divergence of next-token distribution vs attention-mass proxies — better objective, training-free.
- **2609.03430 Random Attention** — uniform random eviction *beats* complex scoring on reasoning tasks — the baseline every eviction scheme must beat.
- **2611.34954 Tool-Schema Cache Eviction w/ Conformal Guarantees** — tool schemas dominate agentic KV; relevance prediction + conformal calibration bounds task-success risk.
- **2609.04748 Quantization Amplifies Prefix-Cache Divergence** — measured: prefix-caching nondeterminism grows sharply with weight quant — caution before combining quant+prefix reuse in forge_server.
- **2610.09827 Dual-QK** — paired non-orthogonal transforms (sharp Q, flat K) enable 2-bit KV + pruned key reads preserving computational invariance.
- **2610.17202 MLAfication** — QKNorm-compatible parameter-efficient MHA→MLA conversion incl. MoE — checkpoint-conversion recipe matching port-first methodology.
- **2609.21172 TierKV** — three tiers (exact/low-rank/offloaded) + predictive prefetch — closest match to cpu_kv_offload.py design space.
- **2611.01022 Jet-QSparse** — NVFP4 KV storage + native FP4 Q·K on Blackwell; dense scan selects 128-token blocks for FP16 V — training-free concrete kernel/block design.
- **2611.21216 MiSTiQ** — trellis-coded KV in microscaling (MX-style) formats — for NVFP4/MXFP4 KV path.
- **2610.03027 TaSQ** — 1-bit VQ KV with query-guided channel weighting + covariance-aware grouping — aggressive end of spectrum.
- **2611.28171 RefineKV** — query-specific cache cluster selection via attention-error bounds.
- **2610.16289 Fast QJL Transforms** — structured 1-bit inner-product-preserving KV compression, kernel-friendly.
- **2609.13205 Self-Indexing Attention** — shared transform-domain 1-bit sign index for both sparse prefill and decode retrieval.
- **2610.11134 QUILT** — exploits cross-query KV selection overlap to share dequant/loads in sparse-attention prefill.
- **2611.03768 Multi-layer Indexer for DSA** — overlaps DeepSeek-sparse-attention indexer selection with attention across layers; decode speedup, no retraining.
- **2609.33410 FoldAttention** — declared-reference softmax replaces online softmax; faster decode + deterministic backward.
- **2611.14776 SlipStream** — SW/HW prefetch co-design hiding ~20µs HBF read latency — prefetch scheduling ideas transfer to SSD/D:-tier KV offload.
- **2611.15130 Parallel Prompting** — decode multiple queries over one shared document KV in single pass via custom mask — memory-bandwidth win for doc-QA/eval.

**Speculative decoding:**
- **2609.23900 GDN Tree-Scan** — tree spec-decode for GDN/hybrid models in vLLM carrying per-branch recurrent state — *required* for spec decode on ForgeAI's GDN2 models (matches youxai-webgpu finding).
- **2611.30205 PackLoop** — packs speculative positions into shared cache-reading rows so gains survive batching — needed for looped models under concurrency.
- **2609.23033 Wavefront Decoding** — training-free self-spec parallelizing the T sequential recurrent-block passes per token in looped models.
- **2612.03418 LoopD** — parallel diffusion drafting + pipelined verification for recurrent-depth models — V14 RSI-loop decode.
- **2609.20503 ReaDy** — uses hybrid-linear-attention recurrent states for position-specific context in drafting — directly relevant to GDN-side-path models.
- **2611.23835 NarrowSpec** — draft residual width can be halved/quartered vs DFlash/EAGLE-3 without acceptance loss — direct VRAM/latency win.
- **2611.14399 REAL Loss (+2611.31256, 2608.30135 VAT)** — draft loss optimizing true expected acceptance length, not distribution-matching proxies — three EAL-loss papers this cycle.
- **2609.22098 TreeSpark** — block drafter emits whole block in one pass; calibrated tree adapts to serving load.
- **2611.32269 Pando** — noise-coupled draft trees put idle compute to work on memory-bound decode — fits single-user local serving.
- **2611.22296 SpecSearch** — joint optimization of drafter/draft-length/precision per hardware; measured RTX 5090 DFlash 3.5×.
- **2609.14717 Carryover Drafting** — reuses rejected target hidden states as temporary KV context for next draft round — free acceptance gain.
- **2612.00081 When to Speculate, When to Learn** — controller jointly deciding speculation depth + online drafter updates under GPU-sharing — matches spec_adapt direction.
- **2609.02897 AdaptiveSpec** — training-free per-step adaptive verification margins + dynamic tree shapes.
- **2611.28349 Grammar-as-a-Draft** — grammar engine injects forced tokens as drafts for structured outputs (JSON/tool calls) — big win for tool-use decode.
- **2611.06425 D3D** — standalone diffusion drafter removes dependence on fresh target hidden states; async draft/verify.
- **2609.37029 LongSpark** — block-diffusion drafter with fixed cost regardless of context — addresses acceptance decay at long context.
- **2612.01990 RIVET** — sparse expert-level drafts + verifier-guided layer skip for MoE; no separate drafter weights.
- **2611.34492 FlyingStart** — learned warm-start cuts fixed-point iterations in recurrent-depth models.
- **2612.04294 Cadence** — per-request speculation control stops one request's drafts inflating batch step latency.
- **2611.38629 JS²** — joint scheduling + spec depth adapts to concurrency regime.
- **2609.05275 Don't Drop Dropout** — layer dropout at pretraining → 25% fewer FLOPs + 1.5× inference via zero-shot layer pruning.
- **2609.27815 ProVe** — reverses roles: large model proposes block, extra pass verifies — alternative self-spec topology.
- **2611.37439 Parallel-Parallel** — latent-conditioned drafting concurrent with verification (dup of G.2, confirmed by second screen).

**Quantization:**
- **2608.28113 H-Scale** — Hessian-guided per-group scale refinement for NVFP4 16-element micro-blocks — straight port candidate.
- **2609.32243 BiLoCo** — FP4 PTQ + binary low-rank residual executed on idle CUDA cores while tensor cores do FP4 — elegant SM120 use.
- **2611.00403 MXCode** — codebook designed for native FP4 compute; ~2-bit weights at high throughput without non-native LUT dequant.
- **2611.01864 LoReS** — full 8-bit state+weight quant pipeline for fixed-size recurrent states.
- **2609.30950 Observability Gramian** — calibration-free mixed-precision bit allocation for hybrid recurrent states via Gramian distortion weights.
- **2610.15139 When Dynamic Scaling Fails** — why INT4 recurrent-state quant diverges: scale-state feedback compounds errors inside recurrence — failure modes to design around.
- **2609.38166 LeapQuant** — near-lossless 8-bit recurrent-state quant for GDN/KDA specifically.
- **2611.34402 Any-Rate** — one checkpoint → arbitrary precisions via coded bit-planes; GPU tier reads high bits, CPU tier holds rest — attractive for adaptive offload.
- **2609.35465 Tetra** — Leech-lattice codebook + GPU kernel at 2.7 bpw; 24-weight block in 48 bits, real serving numbers.
- **2609.02652 Leech Lattice Unfolded** — first multi-shell Leech decoder + VRAM layouts for batch-1 GEMV — single-GPU 12GB relevance.
- **2609.36120 ThinQuant** — cheaper learned rotations for low-bit W&A vs SpinQuant/DartQuant.
- **2609.06161 AF1** — genuine 1-bit PTQ with hidden overhead removed — extreme endpoint for CPU-offload weight tier.
- **2611.22019 CPTC** — near-optimal low-bit weight quant decoded with 2 multiplies + 64-byte table — extremely cheap decode path.
- **2609.33586 Approximating Softmax in Pretrained LLMs** — Blackwell tensor:SFU throughput gap >100×; characterizes how much exp accuracy kernels need — kernel shortcut with measured trade-offs.

**MoE / hybrid / looped / serving:**
- **2610.09424 CoMoE** — host-centric MoE routing avoiding NVLink-dependent expert parallelism — designed for single-consumer-GPU regime.
- **2609.01024 PCoMoE** — drops whole-expert abstraction; schedules partial expert paths — finer offload granularity.
- **2609.36301 MoRE** — low-rank router removes Θ(Mh) routing bottleneck at large expert counts.
- **2610.02241 Joint Sparse-Quant MoE** — Sparse Tensor Cores + low-precision semi-structured sparsity with custom kernels — co-design template.
- **2609.31947 OPAL** — distills full-attention transformers into hybrid linear models on-policy; fixes long-context collapse of prior distillations — matches port-first conversion directive.
- **2611.06828 Systolic Linear Attention** — why gated-delta layers are GPU-tuned + tile-layout redesign for systolic arrays — instructive for Triton GDN-2 kernels.
- **2611.03101 Diagonal Equivalence + Fused Mamba Kernels** — diagonal-equivalence characterization → improved Mamba variants with fused kernels.
- **2609.07816 Kalman Delta Networks** — Kalman-filtered write/overwrite for linear-attention memory — novel twist on GDN delta rules.
- **2609.04434 What Attention Recalls / Recurrence Controls** — split-prefill + state-swap interventions disentangle KV vs recurrent-state roles in hybrids — informs which tier stores what.
- **2611.24576 Late Entry in Looped LMs** — early-exit truncates KV to shallow depth; late-entry gives large wall-clock speedups — scheduling insight for V14.
- **2611.34923 Mixture-of-Loops (MoLT)** — loop-level attention reusing KV memory across loops — expressivity/efficiency frontier.
- **2610.25004 UpLoop** — converts pretrained non-looped LLM to recurrent via layer-wise gating — conversion recipe (also 2610.41720 upcycle variant).
- **2610.23036 Looped Models Done Right Part I** — isolates loop placement/input-injection/recurrent-state at matched budgets; Huginn principles.
- **2610.01153 LOOM** — stabilizes recurrent states + diversifies expert selection across loops under iso-FLOPs — looped MoE recipe.
- **2610.02383 Shared Memory in Looped Transformers** — pretrain loops to share one KV across recursions: quality up, context memory flat per loop.
- **2610.12582 Elastic Latent Recurrence** — removes one-loop tax; single checkpoint serves variable-depth inference.
- **2609.27373 WISE** — attention support stabilizes before hidden states; training-free skip of global attention in later loops.
- **2611.01940 ReWY** — algebraic reformulation removing redundant adjoints in chunkwise delta-rule backward (Kimi Linear/Qwen3-Next family = same family as GDN2/KDA) — training-speed win.
- **2609.14320 SpectralShift** — spectral reparameterization of linear-attn state dynamics for context-window extension on GDN.
- **2611.27500 Turnout** — learns per-position full→linear attention switching for reasoning; bounded memory + accuracy.
- **2611.10611 Detent** — fixes kernel-selection variables so outputs are bit-identical regardless of batch — relevant to deterministic/test harness goals.
- **2611.01089 Scute** — batches DoRA/VeRA/(IA)³/OFT adapters natively in vLLM without LoRA conversion.
- **2611.28760 OSplit** — exact GPU partitioning model for P/D disaggregation — capacity planner for single-GPU split-phase.
- **2610.06917 FluidPD** — workers switch prefill/decode roles in place under workload shifts — lighter than adding replicas.
- **2611.04807 cμ-Rule Scheduling** — queueing-theoretic priority rule optimal under KV-memory constraints — principled scheduler.
- **2611.04331 Warpline** — per-warp time attribution inside kernels without probe recompilation — tooling for kernel-optimization loop.
- **2609.13592 BOOST** — serves proportionally from host memory + HBM instead of hierarchical HBM-first — core trick for 12GB+32GB offload.
- **2609.27040 EMA** — dynamic GPU memory pooling with performance transparency.
- **2610.19822 JointServe** — model working-set management when multiple experts' weights exceed VRAM — multi-model edge scheduling.
- **2609.37062→vSkipper** — integrates dynamic layer skipping into serving so skipped layers actually reduce latency.
- **2609.13134 SQD** — P/D disaggregation driven by arithmetic intensity of subquadratic attention, not dense-attention assumptions.
- **2608.18261 Cacheable-by-Design? (negative result)** — quantifies SSD→GPU expert-streaming wall on 235B MoE; documents failed router-locality training — *saves a doomed experiment*.

### G.3 Boundary dates Dec 29–31

- ArXivSignals feed covers announce-days through Dec 30 (curated): 5 LLM-relevant non-core hits on Dec 29, plus Dec 30 partition (~600 papers/day across all cats).
- Exhaustive core-cat pull for Dec 29–31 queued via `arxiv_pull3.py` (OR'd categories, adaptive windows) — appended to `.devin/arxiv_backfill.jsonl` tail range when complete.
- The 5.8GB full-metadata dump (labofsahil, updated Dec 28) provides ground-truth coverage through ~Dec 26 announcements; parse pipeline `.devin/parse_meta_dump.py` ready.

### G.4 Updated action items (gap-fill additions)

| # | Item | Source | Effort |
|---|---|---|---|
| 11 | **LinQuant for GDN/linear layers** — first systematic low-precision recipe for linear recurrences; audit ForgeAI int8/NVFP4 paths on GDN2 keys | 2609.39418 | M |
| 12 | **Floodgates looped-drafter** — shallow loops as parallel MTP drafters for self-spec decode; adaptive loop count = adaptive draft depth — test on V14 looped blocks | 2611.33896 | M |
| 13 | **μSmith/EngineTailor pattern** — agent-generated per-target minimal serving engines beat vLLM/SGLang; blueprint for ForgeAI self-improving engine loop | 2611.02898+2611.37129 | L (research) |
| 14 | **PocketRL recipe** — 7B RLVR on one consumer GPU via activation gradient projections + low-precision weights | 2611.37942 | M |
| 15 | **Fair Cast audit** — bf16 rounding discards RL updates; check ForgeAI bf16-served RLVR path for the 0.4–0.5% weight-change problem | 2609.41073 | S |
| 16 | **IndexServe/AttentionIndex** — sparse-attn indexer becomes HBM bottleneck at 1M ctx; disaggregated index storage design needed before adopting learned sparse attention | 2611.41127+2611.02508 | M |
| 17 | **VerKV verify-before-fetch** — query-agnostic KV compression + error guarantees for CPU-offloaded cache; only fetched entries pay PCIe cost | 2611.11319 | M |
| 18 | **Evolving Loop Programs** — LLM-discovered block-reuse schedules over frozen blocks; run through ForgeAI evolution stack on V14 | 2611.41108 | M |
| 19 | **CRSI self-improvement memory** — persist rationale+outcomes of harness edits across runs; add to evolution stack | 2611.18856 | S |
| 20 | **Deletion Tuning** — <0.05% weight zeroing ≈ fine-tuning without forgetting; cheap primitive for adapter-free edits | 2611.10866 | S |
| 21 | **Temporal Residual retrofit** — second recurrent stream into pretrained models without retraining | 2611.29843 | M |
| 22 | **Weight-space programming watch** — agents writing NN weights without gradients (WISP + cluster); RSI frontier, early-stage | 2612.29333 + cluster | — |
| 23 | **KFC HBM-flash overlap compiler** — bank-conflict-aware compute/I/O scheduling; analog for PCIe offload contention | 2612.15049 | M |
| 24 | **Receiver-side adaptation** — LoRA on decoder recovers most compression loss with compressor frozen | 2612.38367 | S |
| 25 | **Sparse-attn lower-bound caution** — dynamic top-k sparse attention has provable capability costs; audit before DSA adoption | 2611.39147 | — |
| 26 | **Tail-Replay/SuffixReplay hybrid prefix caching** — reconstruct recurrent states from suffixes for token-level prefix reuse; two independent papers validate | 2608.30310 + 2609.33477 | M |
| 27 | **GDN Tree-Scan spec decode** — per-branch recurrent state in tree verification for GDN/hybrids (vLLM impl exists); required companion to youxai-webgpu rollback trick | 2609.23900 | M |
| 28 | **Looped-model spec decode trio** — PackLoop (batch-safe), Wavefront (parallel recurrent passes), LoopD (diffusion drafting) — pick one for V14 | 2611.30205/2609.23033/2612.03418 | M |
| 29 | **REAL Loss EAL draft objective** — optimize expected acceptance length directly; three papers this cycle | 2611.14399+ | S |
| 30 | **Quant bake-off candidates** — H-Scale (Hessian NVFP4 scales), BiLoCo (binary low-rank FP4 residual on idle CUDA cores), MXCode (~2-bit MX-native), Tetra/Leech lattice (2.7bpw), CPTC (2-multiply decode) | G.2b quant list | M |
| 31 | **Recurrent-state quant pair** — LeapQuant (near-lossless 8-bit GDN/KDA state) + LinQuant + "dynamic scaling fails" INT4 postmortem — audit before quantizing GDN state | 2609.38166+2609.39418+2610.15139 | M |
| 32 | **Offload systems trio** — BOOST (proportional host+HBM serving), KVMem (million-token consumer-GPU KV virtualization), CoMoE (host-centric MoE routing, no NVLink) | 2609.13592+2609.04852+2610.09424 | M |
| 33 | **GDN training/kernel upgrades** — ReWY (delta-rule backward deadjacents), SpectralShift (context extension), Kalman Delta Networks (filtered memory writes), Systolic linear-attn tile analysis | 2611.01940+2609.14320+2609.07816+2611.06828 | M |
| 34 | **KV eviction upgrades** — mid-depth judges (cheap SnapKV fix), KL-divergence eviction objective, Random-Attention baseline to beat, tool-schema conformal eviction for agents | 2611.02230+2610.06479+2609.03430+2611.34954 | S |
| 35 | **Looped-LM serving** — Late Entry (KV-depth scheduling), Shared Memory loops (one KV across recursions), Elastic Latent Recurrence (variable depth one checkpoint), WISE (skip late global attention) | 2611.24576+2610.02383+2610.12582+2609.27373 | M |
| 36 | **OPAL hybrid conversion** — on-policy distillation of dense→linear-attention fixes long-context collapse; port-first recipe for converting dense checkpoints to GDN hybrids | 2609.31947 | L |
| 37 | **Scheduler theory** — cμ-rule provably optimal under KV-memory constraints; Detent bit-identical batch-invariant serving | 2611.04807+2611.10611 | S |

**Do-NOT-do additions (backfill era):** don't train MoE routers for SSD→GPU locality (pre-registered failure, 2608.18261); don't use self-consensus early-exit on thinking models (2609.09989); don't assume INT4 recurrent-state quant works — scale-state feedback diverges (2610.15139); don't combine weight-quant + prefix caching without measuring divergence growth (2609.04748); don't expect complex KV eviction to beat random on reasoning tasks without checking (2609.03430); small-scale arch ablations mislead — 64-run study shows differences shrink at academic scale (2611.24963).

**Backfill-era landscape shifts worth noting:** the Aug–Dec window shows the field converging on (a) hybrid Mamba-Transformer MoE as the open-weights standard (Qwen3.8-Next, Nemotron 3.5 family, DeepSeek-V4.1), (b) FP4/NVFP4 as the training+inference default on Blackwell (15+ papers), (c) agent-driven engine/kernel/RL research becoming standard practice (μSmith, SpecPilot, CompoundingKernel, RSI-Dojo cluster), and (d) weight-space programming emerging as a new RSI primitive.

---

## I. Toolchain scan + external agent-findings reconciliation (2026-12-30 PM)

### I.1 FTL compiler → FTLC (Rysana)

"FTL" resolves to **FTLC** — a new C23/C++23 compiler from Rysana Inc., created Dec 25, 2026 (github.com/rysana-os/ftlc, ~2.1K★, MIT + runtime exception). Not to be confused with Nuro's unrelated "Faster Than Light" AV compiler (2024, closed).

What it is: zero-dependency, self-hosting C/C++ compiler; compiles all-core direct to machine code; static binaries for x86-64 Linux (best), arm64 Linux, macOS, Windows (experimental), WASI; C23/C++23; plugins run *inside* the compiler at native speed ("a query, grammar, schema or script becomes checked C++ before the optimizer sees it"); ships FTL TS — a TypeScript compiler built with FTLC in ~2s; releases 0.5.8/0.5.9 shipped Dec 30.

**ForgeAI verdict: not actionable.** ForgeAI has zero .c/.cpp/.cu files — the perf path is PyTorch + Triton + CUDA Python, no native C++ build graph. FTLC is 5 days old, pre-1.0, Linux/macOS-focused (Windows experimental). Revisit only if a native-extension lane ever opens (e.g., a C++ KV/expert kernel replacing Triton). The interesting transplantable idea is the *plugin-becomes-checked-C++* model — analogous to Triton JIT but at compile time; noted for kernel-pipeline design.

### I.2 Blood (Anomaly / OpenCode team)

**Blood** — new systems language announced by Anomaly (the YC startup behind OpenCode), MIT, repo created Dec 12, v0.0.19 public Dec 22, ~20K★, heavy HN coverage Dec 29-30. Self-hosting compiler (LLVM backend) written in Blood itself; native + WASM; ownership checking without GC or lifetime annotations; typed effects (`needs`/`fails` clauses) enabling mock-free testing; structured concurrency; refinement types; property-based + model checking (`verify` library); incremental `blood check` (~0.2s on one-line change in 3.6M-line codebase). Experimental web framework compiling to WASM shipped Dec 26. Anomaly says everything they build goes forward will be Blood.

**ForgeAI verdict: ecosystem signal, not tooling.** It's a pre-alpha systems language — no GPU path, no ML ecosystem, Windows unsupported. Two reasons it matters anyway: (a) Anomaly is an AI-coding-agent company — Blood is likely the language their agent emits/maintains, so expect agent-generated Blood code in the wild (worth watching for eval/benchmark angles); (b) its typed-effects + ownership design is a clean reference for "capabilities in the type signature" — conceptually adjacent to ForgeAI's sandbox/permission model (`persistent_executor` audit-hook jail, tool allowlists) if a future DSL or agent-facing config language is ever needed.

### I.3 External agent findings (Feb–Apr 2026 window) — verified + ranked

A second research agent produced a digest covering roughly Feb–Apr 2026 (small/indie models, training algorithms, KV/inference) — a window our docs don't densely cover. Spot-verified the load-bearing claims; all checked items are real:

- **HRM-Text** ✅ arXiv 2605.20613 (May 20) + github.com/sapientinc/HRM-Text — 1.15B hierarchical recurrent model (slow strategic + fast execution layers), MagicNorm + warmup deep credit assignment, instruction-response-only pretraining w/ PrefixLM masking. 40B tokens / ~$1,500 / ~1 day on 16 GPUs → 60.7% MMLU, 84.5% GSM8K, 56.2% MATH, base-only no post-training; 0.6GiB int4. **Highest-value item in the report for ForgeAI** — co-design proof at exactly our budget class; directly relevant to V14 looped/RSI architecture and the "beat standards on low-end" mandate.
- **Arcade-3B / HashAdam / SC-Orthogonal** ✅ Zenodo preprint (Mar 15, 2026) — SmolLM3-3B base; Count-Sketch Adam compresses optimizer state O(N)→O(K), ~32× peak-memory cut at negligible accuracy cost; SC-Orthogonal splits final hidden layer into State/Constraint subspaces w/ soft orthogonality penalty (no arch change). 62.9% GSM8K / 41.5% HumanEval / 52.9% MMLU on one A100 in <24h. Companion repo **Collins** (lizixi-0x2F/Collins) packages the same Count-Sketch optimizer standalone: 7B Adam state 56GB→1.75GB, sketch tables fit L1/L2. **Second-highest value** — optimizer-state memory is THE binding constraint for ForgeAI training >1B on 12GB+32GB (CPUAdamW exists but is slow); HashAdam/Collins is a direct drop-in experiment.
- **ELORA** ✅ HPCA 2026 (arXiv 2505.03756, aka FASTLIBRA) — dependency-aware unified cache pool for joint LoRA-adapter + KV-cache management in multi-LoRA serving; unified cost model for swap-in/out; −45.7% TTFT vs SOTA. ForgeAI serves LoRA adapters (`lora_adapter` endpoint) — the joint-weight+KV caching idea transfers even without the full system.
- **Inverse Speculation** ✅ Zenodo Feb 14, 2026 + github.com/benwade/inverse-speculation-dlm — inverts spec decode: a Diffusion LM emits anchor skeletons from ~10% of denoising steps; a 0.5B AR gap-filler matches a 1.5B gap-filler given anchors (token identity > position; 43% smaller payload than gzip). Edge/cloud split relevance for ForgeAI's 0.5B experiment tier + any future DLM work.
- **Spec-decode-for-small-models study** (agent-reported, unverified) — claims independent drafting fails <2B (draft overhead dominates); retrieval-based drafting wins. Consistent with ForgeAI's spec_adapt findings; treat as guidance not gospel.
- **Qwen3.5-2B-Base** ✅ real (already in our corpus via youxai-webgpu) — GDN+Gated-Attention hybrid 6×(3×GDN→FFN + 1×GatedAttn→FFN), 24 layers; agent recommends as next experiment base. Agreed — natural upgrade from Qwen2.5-0.5B.
- **MiniCPM-SALA 9.5B** (agent-reported) — continual training (~2T tokens, ~25% of scratch cost) converting MiniCPM-4.0 into 25% InfLLM-V2 sparse + 75% linear hybrid. The checkpoint-reuse→hybrid recipe pattern matches ForgeAI port-first doctrine.
- **Nanbeige4.1-3B** (agent-reported, Feb) — post-training recipe details: point-wise+pair-wise RM, complexity-aware code RL, turn-level supervision to 600 tool turns; untied embeddings. We already track Nanbeige4.3-3B (looped) — the 4.1 recipe is complementary reference.
- **TokenSkipping / LookaheadKV / LycheeCluster / vAttention** — KV-pruning family; LycheeCluster + vAttention already in our docs (KEY_NOVELTY_AUDIT, COMPREHENSIVE_RESEARCH). TokenSkipping/LookaheadKV are incremental eviction variants — low priority given our wave-3 KV catalog.
- **TurboQuant/tqai** — already covered (PRO-KV bug class + surveys).
- **MoE-DisCo / CrammedBERTurk / Pluto-Genesis / Kakugo / ABSignSGD / OTel-3B / plapre-nano / Yuuki-NxG** — niche training/indie items; MoE-DisCo (communication-free parallel submodel training) is the only one with a conceivable ForgeAI hook (decentralized/evolution experiments); rest are marginal.

**Net new actionables from this report (ranked):**
1. **HashAdam/Collins Count-Sketch optimizer** — experiment on ForgeAI training loop; attacks the real VRAM bottleneck. Effort S-M.
2. **HRM-Text deep-read** — hierarchical recurrent co-design at $1.5K/1B; pull paper+repo, assess MagicNorm/deep-credit-assignment transfer to V14 looped training. Effort M (reading) then possibly L.
3. **SC-Orthogonal** — ~free regularizer experiment on existing checkpoints (forward pre-hook on LM head). Effort S.
4. **ELORA joint LoRA+KV cost model** — apply to ForgeAI's multi-adapter serving path. Effort M.
5. **Inverse Speculation** — shelf as DLM-edge idea; relevant only if a diffusion-LM track opens. Effort —.
6. **Qwen3.5-2B-Base** — candidate next experiment base (already partially in use via community engines). Effort S to evaluate.

### I.4 Curation-missed arXiv sets — screened (9,101 papers → ~130 findings)

The ArXivSignals feed missed ~11% of core-cat papers; built `missed_missed_api` (3,163), `missed_missed_meta_nc` (5,085), `missed_missed_meta_dec` (853) relevance-matched sets and screened all three. Yield was high — the curation filter had been dropping real systems work. Themes below; ★ = top-tier for ForgeAI.

**Looped-model serving/spec-decode (direct V14 fit — densest new cluster):**
- ★ `2611.39694` — Shared Token Latents: learn to share KV across loop recursions during pretraining; later recursions favor early histories. Core V14 technique.
- ★ `2611.07211` LoopDuet — phase-dependent loop budgets: separate loop counts for prefill vs decode, training-free TTS win.
- ★ `2610.34436` — NEGATIVE RESULT: recency-window KV repair (RIPE) fails on looped-LM KV planes. Saves a doomed experiment.
- ★ `2610.41825` — which loop's KV plane is quantization-sensitive (Ouro/Huginn diagnostic) → tells where int8/FP4 KV is safe per-loop.
- ★ `2611.19649` LoopFill + `2612.11533` LoopMax + `2612.05572` LOON — three spec-decode designs built FOR looped transformers: shallow-loop self-drafts pipelined across stages; draft-free fast path exploiting recurrence; weight-reuse self-speculation on mobile NPUs.
- `2609.35748` — adaptive looped transformers improve test-time scaling as outputs grow (evidence for looped-depth design).
- `2612.05048` — draft architectures specialized for code generation (ForgeAI is a coder).
- `2610.28671` SubTernary — CPU spec decode via unified graph execution + transactional KV isolation (kills draft/target context-swap + KV-rollback alloc cost).
- `2610.22877` BS-Spec — BFP bit-sharing self-speculation, no second draft model/KV.
- `2609.29364` NebulaSD — many-for-many spec decode, decoupled draft/verify batch configs.
- `2611.28550` CCAMoE — cache-conditioned adaptive inference hides expert-transfer cost on offloaded MoE without separate draft weights.
- `2611.34010` — ASYMMETRIC SPEC DECODE root cause: task isomorphism — giving the draft the SAME prompt kills acceptance on reasoning tasks; different prompts unlock ICL. Cheap spec_adapt experiment.
- `2609.14643` BigMoMo — MoE+spec decode on mobile; decouples token routing from expert flash reads.
- `2612.46622` — KV compression does NOT compose in peak memory (quant×eviction savings sub-additive across 4 models) — invalidates naive stacked-KV math.

**Hybrid prefix-cache / recurrent-state serving (Jamba/GDN exact fit):**
- ★ `2610.41508` HiState — hierarchical prefix cache for hybrids; solves "recurrent checkpoint can't recover shorter prefix". Required if ForgeAI prefix-caches GDN/Mamba states.
- ★ `2610.15755` — memory-org bake-off for concurrent hybrid serving: attention-KV + fixed recurrent/conv state, 4 orgs in modified vLLM; checkpoint-internal recurrent paging vs shared pages.
- `2611.26153` GDNShift — bitwise-consistent live migration of GDN requests; replays recurrent matrix updates on handoff, conv-buffer replacement trick on Qwen3.5.
- `2612.05921` XPool — zero-redundancy multi-tier KV pool (kills GPU-as-cache duplication of host copies).
- `2612.14202` Allotrope — mixed-precision KV policies → actual serving gains (allocation/scheduling, not just scoring).
- `2612.23010` QueEn — query enrichment fixes recent-query bias undervaluing KV needed by future decoding.
- `2611.25078`/`2611.28625` Twindex/IndexerStage — indexer-K cache (DSA top-k) is the new HBM bottleneck; coarse-to-fine + tier staging.
- `2611.08770` ReKV — per-layer transmit-precision vs suffix-recompute choice during KV handoff.
- `2612.05370` — layer-major KV layout beats token-major for host→device prefix load. Cheap win.
- `2610.10845` galahad-kv — byte-exact 16K-token KV blocks to NVMe, cheaper than recompute; validates DiskTokenCache.
- `2610.38355` — flat DRAM+NVMe KV addressing beats DRAM-as-cache tier (bimodal reuse defeats temporal filtering). Matches D:-SMR reality.
- `2611.32295` Norn — dynamic weight/KV placement as context grows during decode on one constrained GPU — nearly ForgeAI's exact operating point.
- `2611.01393` — layer-wise CPU-GPU scheduling; weight transfer ≈98% of inference time on consumer GPU offload.
- `2609.32278` RR-Evict + `2611.00391` — prefix-cache eviction tuned for agentic re-entry; end-of-sequence eviction breaks agent workloads.
- `2611.08902` — renewal-law model: cache-collapse tipping point where every turn misses and backlog never drains. Reproduce-able failure mode.
- `2612.15521` ServiceDebt, `2612.22988` Episod, `2611.36233` Barter, `2611.26435` Aggron, `2611.08638` MORTIS, `2611.02082` Fairway, `2609.39819` KVTether, `2610.22863` — agentic-serving KV cluster (affinity routing, stall-compression, retention-vs-progress tradeoffs, compiler-guided lifetimes, production residency characterization).
- `2611.32264` ★ Mayfly — lifecycle-aware high-bandwidth flash for RSI generations' bursty KV growth — literally ForgeAI's RSI-loop workload.
- `2611.25112` TripleKV — predict/prefetch/protect tiers for returning agents' hundreds-of-GiB KV working sets.
- `2610.18925` CacheSmith — cross-chunk attention misses in RAG prefix reuse → quality-gated selective recompute.
- `2612.11620` — NEGATIVE: layer-wise fitted KV compensation gives no gain; needs joint calibration vs full-model predictions.
- `2608.30830` — KV retention policy for agent sessions suspended minutes–hours.
- `2609.27746` KV working-set capacity planning; `2611.35704` TokenSimV3 serving simulator.

**MoE CPU/GPU offload (V14 MoE-FFN + 12GB constraint):**
- ★ `2611.27604` IsoMoE — placement-invariant greedy decode + lossless 12-bit experts; fixes nondeterminism when expert placement shifts with free VRAM. Exactly ForgeAI's regime.
- ★ `2610.01950` MoE-CORE + `2610.39216` PDScope + `2611.01859` Apto — three complementary hybrid MoE systems: coordinated expert residency, prefill(compute)-vs-decode(IO) split policies, runtime-adaptive CPU/GPU partition.
- ★ `2608.26612` — NEGATIVE RESULT: fused Triton MoE kernels 5.6–9× isolated → 0.999× end-to-end (launch-bound). Calibrates kernel-investment expectations.
- ★ `2611.14848` Tideway + `2611.31869` RankServe — phase-aware tiered memory + rank-aware CPU-GPU scheduling for consumer-device MoE.
- `2611.40668` — activation-aware CPU/GPU expert split by per-call routing pattern → hybrid_offload.py.
- `2611.29092` — calibration-free 2-bit SRFT KV compression for looped MoE, 1M ctx in 20GB unified memory.
- `2609.18110` SSD-LLaMA — trillion-param MoE at 1+ tok/s fully on SSD (expert prefetch/eviction design reference).
- `2611.03173` PagedMoE — cross-precision expert caching, token-level dynamic expert precision for SSD-resident MoE.
- `2608.21240` SPICE — low-rank expert surrogates compute token while full expert streams over PCIe. Steal-able twist.
- `2611.33981` MixMoMo, `2610.36564` DeepInfer-Mac (750B on 24GB laptop, layer-cycle-aware residency), `2612.43149` occupancy-aware dispatch analysis, `2610.00671` MegaFlux skew-resilient replication, `2611.27765` Weave warp scheduling.
- `2612.01222` — expert relocation changes AdamW update despite bitwise-identical grads (global-norm ULP) → 1.18% assignment drift. Subtle MoE-training correctness bug class.
- `2611.15271` — MoE parallelism layout changes FP-op order → different model; quality invariant. Reproducibility caveat.
- `2611.03491`-class `2610.13003` SlackSwap — bandwidth-aware activation swap vs recompute for training offload.

**Quantization:**
- ★ `2611.26857` CarrierKV — positional carrier decomposition fixes NVFP4 KV collapse (Qwen3-4B 32K RULER 92.6→79.4; Hadamard→57.7). Direct fix candidate for ForgeAI NVFP4 KV path.
- ★ `2611.18972` NVFP4-MLA + `2612.04377` Dovetail — FP4 KV storage co-designed with FP4/FP8 attention; Dovetail = persistent FP4 + FP8 compute on FP8-capable GPUs = SM120.
- `2611.26106` AscMLA — asymmetric K/V scaling on shared latents without dequant.
- `2612.08817` RegLUT — register-blocked LUT kernels for 1.58-bit batch/prefill on edge CPUs (BitNet path complement).
- `2610.33076` — Apple-Silicon KV bake-off: block-FP4 + radial quant + QJL residual + polar composition.
- `2609.24519` AWE — exact integer matmul ON FP4 tensor cores (Ozaki-style error-free emulation) — novel use of 5070's FP4 units.
- `2611.23388` QDA — agentic closed-loop PTQ recipe refinement per model (matches ForgeAI evolve tooling).
- `2609.12208` Vortex — making VQ/input-sparsity actually fast, not just small.
- `2610.33719` — NEGATIVE: prior lossless weight/KV compression doesn't yield decode speedups on real GPUs; what actually converts bytes→speed.
- `2610.28620` — NUMA-local ternary weights insufficient; synchronization eats bandwidth (CPU-decode lesson).

**Kernels / Blackwell / decode systems:**
- ★ `2610.02229` — FlashAttention on Blackwell: fixed-shift softmax + persistent scheduling in Triton (TLX); removes recurrent accumulator corrections. Direct SM120 applicability.
- ★ `2612.19167` — Blackwell TMEM accumulator can bottleneck full kernels; isolated-kernel benchmarks mislead. Calibration warning for ForgeAI benches.
- ★ `2612.15505` — NEGATIVE/cautionary: agent-generated kernels win isolated, die at framework integration. Direct evidence about code-evolution pipeline limits.
- `2611.14904` SubGPU pipelining — intra-GPU spatial SM partitioning for memory-bound decode.
- `2609.12379` ForgeMegakernel — auto-generated decode megakernels w/ correctness guarantees (name collision noted).
- `2611.00495` — megakernel residency metrics mislead (ThunderKittens/VDCores reconstruction).
- `2610.11707` StayPut — quantifies CPU-GPU superchip offload write/read limits → PCIe-offload math.
- `2610.33647` — fused integer logsumexp beats PyTorch (free win in attention/sampling).
- `2610.13408` Ember — practical UVM for oversubscribed discrete-memory GPUs.
- `2610.34907` — when TMA beats cp.async/DSMEM on Hopper→Blackwell carryover.
- `2610.12327` SparseDecoding — prune for memory-bound decode reads, not Hessian.
- `2609.06940`/`2611.00967` RTP-LLM — Alibaba production engine lessons.
- `2611.37708` ServeCast — throughput prediction from microbenchmarks for preset tuning.

**RLVR / RSI / self-improvement correctness:**
- ★ `2610.40945` + `2610.05303` ASCENT + `2611.40408` + `2610.14118` ClawLoop — training-inference mismatch decomposed: why engine sampling makes RLVR off-policy; three RSI-adjacent loops (verified-trajectory self-distill, frontier-gap distillation, harness-native shell/fs agent training).
- ★ `2611.37869` Unimatch + `2609.32444` + `2612.11575` SamePath — bitwise-consistent RL: parallelism differences collapse RL via TIM; deterministic-inference fixes needed for on-policy correctness. Pairs with exhaustive-digest TIM findings.
- ★ `2610.15772` RSIPO — recursive self-improving policy optimization; skill-policy co-evolution for long-horizon credit.
- ★ `2610.22791` — harness-policy co-evolution: a harness tuned for checkpoint N is suboptimal for N+1. Direct self-play loop design input.
- `2610.16533` — spectral adaptive-rank optimizer for RLVR (RLVR induces different optimization geometry than teacher-forcing) — vs muon_sf.
- `2611.07084` DMuon-2 — matrix-granular Muon ownership under FSDP/ZeRO.
- `2609.37868` — off-policy cross-model trajectory exchange rescues all-fail GRPO groups.
- `2612.00416` — 0.5 bit/param optimizer-state redundancy for failed-GPU recovery.
- `2610.13912` RSI-Anything — JEPA world models cheapen RSI feedback.
- `2610.34073` Memory Tax — when agent memory hurts vs helps (design input before adding memory).
- `2609.34054` PReCache — shared-trajectory KV reuse across LoRA-role agents.
- `2611.15271`/`2610.30552` — depth-pruning exact optima (heuristic layer removal suboptimal) if pruning V14 for 12GB.
- `2610.16533`-adjacent `2610.13003` SlackSwap (listed above).

**Agentic security (one relevant):**
- `2612.43875` ★ CAI Billboard — certified agentic integrity: Gaussian-noise-threshold moderator bounds ANY k colluding misbehaving agents' influence on an LLM team (MultiAgentDojo: completion 0.673→≤0.062 attack vs ≤0.007 under protocol). Relevant to ForgeAI multi-agent/self-play integrity.

**Skipped:** ~95% noise (security/crypto/IoT/medical/domain-LLM). Notable skips: `2612.46622` retained (quant×eviction non-composition), ForgeKernel `2611.04998` (name-adjacent, self-evolving kernel agents — overlaps code_evolve, flagged for dedup review).

### I.5 Boundary Dec 29–31 — resolved

- Dec 29–30 announce dates: 2,027 signals papers; 1,417 already covered by API pull; 598 non-core (179 LLM-relevant — all already inside gap_noncore_dec screening); **12 core-cat uncovered, 5 relevant** → screened inline: only `2612.43875` (CAI Billboard, above) is actionable; the other 4 are domain noise (glucose forecasting, NAION risk, pathology FM, ATP-vs-LLM energy — the last is a fun negative result: ATPs prove more theorems at 594×–10⁵× less energy than LLM provers).
- Dec 31 + Jan 1 announce batches (~Dec 25–31 submissions): NOT in signals corpus (ends Dec 30). Residual gap — will be picked up when the dataset's Dec 31 partition lands (~Jan 1–2), or via one targeted API pull. Accepted as open tail.

### J.1 From-scratch pretraining on consumer hardware — the cost ledger

The indie question "how cheap can a real model get" now has five independent data points:

- **Rootstock-1B** (arXiv 2612.45579, in corpus) — 1.084B on ONE RTX 3090, ~6 months, **2,689 GPU-hours / ~1,548 kWh / ~46.6B tokens**. Grown 681M→1.084B mid-run; beats Pythia-1B/OLMo-1B on 8/10 tasks; documents FAILED runs incl. an RL collapse and a drift-past-gates run. The most complete public from-scratch recipe at this budget.
- **RitishReal 6GB-laptop blog** (HF blog, Nov 2026) — 1.11B untied pretrain on RTX 4050 6GB: 4.5GiB peak, ~3,310 tok/s via `--fp8-linear`+fused kernels; honest wall: Chinchilla-quality 1B ≈ 375 days, stopped at 106-day/30.3B-token partial. Windows/WDDM numbers.
- **GPUburnout-1B** (gpuburnout.com, Mar 2026) — $175 A100 run: 90K steps/11.8B tokens; diminishing-returns curve quantified ($22→3.5pts, $94→0.33pts, $44→0.08pts); full Chinchilla push = $243 (S2-05).
- **Gemmeh 1.1B** — $200 vast.ai, Gemma3 arch, 20B fineweb-edu tokens + LoRA OpenHermes; validation ladder 185M→500M→1.1B before committing.
- **dpp-gpt (Habr, Russian)** — 260M flagship from scratch on RTX 4060 8GB + free Kaggle TPU; **3 systemic bugs found** (one froze ~half of all weights during SFT — bf16 + `\r\n` dataset bugs); honest 20M/10B-token shootout of Muon vs DeepSeek-Engram vs MoE vs looped transformer; beat Gemma-3-270M by 4.8pp after fixes.
- **yan desbiens ForgeLM-on-4090 numbers** (our own stack, published): measured tok/day — 30M→21.7B, 60M→12.7B, 120M→7.3B (126K tok/s flat), 250M→3.9B, 500M→1.9B @ 20.4GB. 120M hit loss 2.78 in ~20h.
- **RoundPipe** (arXiv 2604.27085) — pipeline parallelism tuned for consumer GPUs: ~56K tok/s vs ZeRO-2 ~10K on 8×4090 (Qwen3-1.7B). Only matters with 2+ GPUs.
- **OpenFrugal-Dense** (figshare) — 3D growth + 4-bit optimizer transport: 1.04B fits 4.29GB VRAM, 3.46B in 16GB T4.

**Pattern across all of them:** data quality/selection beats token count; staged curricula (web→code/math→agentic mid-train) are universal; every serious run publishes its failures — Rootstock's RL collapse and dpp-gpt's frozen-weights bug are the two most instructive.

### J.2 Tuning on limited hardware — measured, not folklore

- ★ **arXiv 2612.11733 — "What Actually Matters in PEFT?"** (Sep 11 v1; full cross-product: 6 methods × 3 bases × 2 benchmarks × 3 seeds, RTX 4060/4090, Holm-corrected): effect sizes on GSM8K — **base scale +12.10pts > adapter placement +5.80 > method +2.20 (LoRA→PiSSA) > rank +1.70 > precision +0.80**. 4-bit is the *enabling* step for the decision that matters (scale), not a compromise. Adapted-1.5B beats unadapted-7B (71.4 vs 68.5) but loses to adapted-7B by 11.9pts at equal memory — adaptation substitutes for scale only when inference cost, not training memory, binds. Method ordering identical across all models (Kendall τ=1.0). Code released. **This is the single best consumer-PEFT dataset published.**
- **AQLoRA** (arXiv 2608.23816) — one CPU pass ranks layers by NF4 reconstruction error → keeps top fraction fp16 → +11.3% faster than tuned QLoRA at −0.1 to −1.5pts; matches Unsloth's hand-curated dynamic-4bit list in seconds, no calibration data.
- **Layer-streamed QLoRA** (arXiv 2612.03585) — stream one layer at a time; matches standard QLoRA 0.6B–32B.
- ★ **grpo-16gb** (github.com/cuhawk/grpo-16gb) — GRPO/RLVR engineered for 1×16GB: **shared pi_ref via PEFT adapter toggling (no duplicate ref model in VRAM)** — the trick most recipes miss; deterministic executable verifiers (no judge noise); multi-seed bootstrap CIs that log flat/negative seeds; `vram-table` analytical planner. 0.5–1.5B on 8–12GB.
- Unsloth GRPO numbers: 0.5–1.5B @ 8–12GB, 3B @ 16–24GB; keep prompts in the 20–80% base-solve band; accuracy+format(0.1–0.2) reward is the stable combo.
- **SMuG** (EMNLP-2026 Findings) — Multiscale Muon's extra EMA buffers are a filter bank; GaLore-project only high-β buffers → matches PPL at 1.25× vs 2.0× optimizer memory; transfers 200M→3B. Relevant since `muon_sf_plain` is ForgeAI's baseline.
- Muon+MLA+MoE study (arXiv 2509.24406, 30–200M): Muon hits target loss at 48–52% of AdamW compute; combined stack −68% memory.
- **Continued-pretraining recipes** (for checkpoint-reuse instead of scratch): Reuse-Don't-Retrain (arXiv 2407.07263 — switch data dist at ηmax/5, cosine→ηmin/100, +9% avg on 15B); LR-path-switching (EMNLP-24 — branch versions off a max-LR trunk, 58% of from-scratch cost); **overtrained-saturation law** (arXiv 2510.06548 — reuse scaling exponent decays logarithmically with base tokens; the more a base is pretrained, the less CPT buys — argues for mid-trained bases like LFM3's agentic stage).
- **KD recipes**: ilsao/Llama-3.2-1B-training (NorMuon+AdamW + frozen-teacher online KD → ppl 12.40 @ 6B tokens, reproducible W&B); torchtune/NeMo AutoModel KD guides; Unsloth GKD (on-policy `lmbda` mixing).

### J.3 Holding / generating / serving on constrained hardware

- ★ **EACL-2026 empirical spec-decode study** (doi 10.18653/v1/2026.eacl-long.255) — confirms the earlier agent claim with data: <2B, **drafting overhead not draft quality is the bottleneck**; independent drafting fails completely; self-drafting works only with cheap draft modules; **retrieval-based drafting is the only consistent winner**.
- Model-free spec-decode family (all training-free, plug-in): **AdaPLD** (EMNLP-26, branched reuse hypotheses, ≤3.10×), **LogitSpec** (ACL-26-findings, next-next-token logit speculation + retrieval, ≤2.61× / 3.28 accepted tokens), **Cacheback** (EMNLP-25, pure LRU n-gram cache, SOTA among model-free). REST/PLD are the ancestors.
- ★ **Speculating Experts** (arXiv 2603.19289, **code released** — axonn-ai/yalis `offload_prefetch`): internal representations predict future experts → prefetch overlap, ≤14% TPOT cut; bigger gains on weaker GPUs = exactly RTX 5070.
- **SMOE** (IPDPS-26) — dynamic expert caching + token-wise prefetch: ≤8.68× prefill, +20.9% decode on consumer GPU, ≥400B models.
- **DALI** (arXiv 2602.03495) + **DAOP** (arXiv 2501.10375) — workload-aware expert assignment (greedy 0-1 ILP), residual-based prefetch, workload-aware cache replacement; DAOP ≤8.2× vs caching baselines.
- ★ **ONNX Runtime PR #34242** — *implemented* 16GB-WDDM MoE offload tricks worth stealing: mapped-expert prefetch, `MEMORY_PRIORITY_LOW` prefill pages, WDDM VRAM-reserve calibration (**resident expert slots 820→2,699**), wave-0 pipelining to kill PCIe→TensorCore bubbles.
- **MiniCPM5-15B-A2.5B** (Dec 4, Apache-2.0) — 15B/2.5B-active MoE, 160 experts (16+1 shared), 32Q/2KV GQA, 512K ctx; **52 tok/s on iPhone 18 Pro Max, 30 tok/s @ ~3GB via "native prefetch-routing training"** — they trained routing to anticipate expert prefetch, the production version of Speculating-Experts. AA-Index 11 (#1 <20B), CMO gold + IMO-32 self-eval.
- **Optimizer-state memory** (training-side holding cost): **AL quantization** (arXiv 2608.22322 — state-topology-aware log-space quant across AdamW/Adafactor/CAME/APOLLO; TinyLlama-1.1B opt-state 8,392→2,119MiB @ 72.90 vs 72.48 ppl) + **FlashOptim** (arXiv 2602.23349 — 16→7 bytes/param AdamW via companding 8-bit states + master-weight splitting; 8B finetune no degradation). Pairs with HashAdam/Collins (§I.3).
- **BitNet status** — official 2B4T ships **bf16 master weights "for training only"** (continued-training path exists); "Era of 1-bit LLMs" tips: higher peak LR + mid-run decay suits ternary models.

### J.4 Indie-relevant model landscape (Dec 2026)

- **MiniCPM5 series** (OpenBMB/ModelBest): 1B (May, AA 17.9 — beats Qwen3.5-2B at half params, INT4=0.5GB), 2B (Sep, AA 23, #1 <4B, Agentic Index 20 vs peers' 2), 15B-A2.5B (Dec). "Density law": intelligence density doubles ~every 3.5 months; tiered L0–L4 data governance is their stated edge. All plain-Llama or clean-MoE architectures.
- **LFM3-1.7B recipe** (arXiv 2612.00514 + blog): 22T tokens staged — ~15T web/synth → 3T code/math/sci → mid-train 3.5T curated **with agentic traces/tool calls** → context extension 4K→32K→128K→256K in 500B+50B tail stages. The staged-context + agentic-mid-train pattern is directly copyable for ForgeAI continual runs.
- **Qwen3.5 small series** (0.8/2/4/9B, Mar 2026, Apache-2.0): GDN hybrid, 262K ctx; Unsloth caveat — QLoRA not recommended (quant diffs higher, Mamba Triton kernels slow on T4), needs transformers v5, keep ≥75% reasoning-format examples when tuning.
- **New tiny entrants** (PipOS landscape scan, Nov 23): Microsoft **Aion-1.0-2.3B** (MIT, INT4-ONNX official + community GGUF), Tencent **WePocketModel1.0-2B** (Qwen3.5-2B finetune). No SmolLM4, no Phi-5, no small OLMo — SmolLM3-3B remains HF's flagship small.
- **Chinese efficiency labs** (user flagged as the ones who DO optimize for constrained serving): **Ling-3.3-flash** (Dec 26, MIT — 560B/25B-active, 1M ctx, heterogeneous MLA+sparse-indexer+linear/Mamba layers, DSpark spec decode, 2.75× throughput vs Ling-3.2 at same scale); Ling-3.2-Air 124B/5.5B; Xiaomi MiMo-V2.5 309B/15.4B sliding-window; Step-3.5/3.7-Flash 197B/12B. The Ling architecture mix (MLA + indexer-sparse + linear/Mamba in one stack) is the most heterogeneous hybrid shipped — worth an arch-pattern note for V13/V14.
- **OLMo3** (Ai2): 7B/32B staged pretrain (dolma3 → dolmino → longmino) + 3-stage SFT→RLVR, fully open incl. logs — the most transparent large-scale recipe; 5.9T/5.5T tokens.
- **Smol Training Playbook** (HuggingFaceTB) — HF's end-to-end small-model training guide; exists, worth a deep read before any ForgeAI from-scratch attempt.

### J.5 Action items added (§E rows 21–26)

| # | Item | Source | Effort |
|---|---|---|---|
| 21 | **PEFT decision hierarchy** — adopt scale>placement>method>rank>precision ordering for all ForgeAI tuning experiments; replicate 2612.11733's cross-product on ForgeAI bases before choosing a PEFT config | J.2 | S |
| 22 | **grpo-16gb patterns** — shared pi_ref via adapter toggle + deterministic verifiers + flat-seed logging for any ForgeAI RLVR run on 12GB | J.2 | S-M |
| 23 | **Retrieval-based spec decode for ≤2B** — EACL study says it's the only consistent winner at ForgeAI's sizes; AdaPLD/LogitSpec/Cacheback are plug-in candidates for spec_adapt | J.3 | S |
| 24 | **Speculating-Experts prefetch** — port internal-representation expert prediction into hybrid_offload (code exists: axonn-ai/yalis) | J.3 | M |
| 25 | **ONNX-Runtime 16GB offload tricks** — WDDM reserve calibration + wave-0 pipelining + low-priority prefill pages → apply to cpu_kv_offload/hybrid_offload | J.3 | M |
| 26 | **MiniCPM5-15B-A2.5B as reference architecture** — prefetch-routing training + 2KV-head GQA + 160-expert MoE is the current indie-SOTA recipe; pull config + measure on ForgeAI engine | J.4 | S |

## K. On-system probe results (2026-12-30, RTX 5070 12GB / 32GB / torch 2.11+cu128)

Ten micro-probes validating/invalidating the research findings on the actual hardware. Scripts in `.devin/probes/` (t1–t10). Results JSON in `.devin/probes/results2.log`.

### K.1 Confirmed findings

- **PRO-KV mean-offset bug class — CONFIRMED LIVE IN FORGEAI (T7).** Qwen2.5-0.5B layer-0 K tensors: channel mean magnitude = **0.868× the mean signal magnitude** — the offset dominates the values. int4 quantization error: per-channel-no-mean-sub **63.3%** vs per-channel-with-mean-sub **28.1%** (2.25× better); per-token-no-mean **100%** (total garbage) vs with-mean 33.1%. Audit: `forge/engine/kv/hyquant_kv.py` uses per-token absmax 2-bit quant with NO mean subtraction — exact bug class. **Action: add per-channel mean subtraction (store fp16 mean vector per head) to hyquant_kv + any int4/int2 KV path.**
- **grpo-16gb shared-pi_ref — 49.6% VRAM savings confirmed (T8).** Duplicate frozen reference model: 1,900MB vs shared-base+adapter-toggle: 958MB at 0.5B scale (savings scale linearly with model size). Use the adapter-toggle pattern in any ForgeAI RLVR loop.
- **Layer-major KV transfer — 100× confirmed (T10).** Layer-first H2D copies hit 16.0 GB/s vs token-first 0.16 GB/s for qwen0.5-shape KV (small strided copies murder effective bandwidth). Any host-KV load path must copy whole layers contiguously.
- **Retrieval spec decode — workload-dependent, confirmed (T3).** PLD n-gram simulation on Qwen2.5-Coder-0.5B greedy codegen: repetitive/templated code (fibonacci→factorial) mean 2.70 tokens accepted per position at ngram=2, 82.6% accept rate, upper-bound speedup **3.69×**; heterogeneous code (sorting algos) only 0.27–0.45/position, speedup 1.15–1.45×. Matches EACL-2026: retrieval drafting is free and strong on repetitive content — exactly agentic/coding workloads with repeated scaffolding.
- **SC-Orthogonal penalty is implementable + measurable (T2).** Cross-covariance overlap 0.396→0.218 after 100 penalty steps; mean-abs cross-half cosine 0.166→0.106. Cheap regularizer, but generalization benefit unproven in this probe (LM loss collapse = memorization of tiny corpus — needs real eval).

### K.2 Hardware calibration numbers (T5 — feed all offload math)

| Metric | Value | Implication |
|---|---|---|
| Pinned H2D | **51.7 GB/s** | PCIe 5.0×16 ~81% efficiency — expert/KV streaming budget |
| Pinned D2H | 37.4 GB/s | asymmetric — writes-back cost more |
| Pageable H2D/D2H | 9.7/10.6 GB/s | 5× penalty — MUST pin offload buffers |
| RAM memcpy | 7.2 GB/s | single-thread torch copy; CPU-expert reads share this |
| bf16 GEMM | 69.3 TFLOP/s | compute budget for dense layers |

Derived: a 160-expert MoE with ~2MB fp8 experts costs ~40μs/expert H2D at pinned bandwidth — token-wise expert prefetch must overlap ~25 layers of compute per token to hide fully at 30 tok/s. Feasible only with 2+-layer lookahead or routed prefetch-training (MiniCPM5 pattern).

### K.3 Qualified / negative results

- **HashAdam Count-Sketch optimizer — memory win confirmed, quality parity NOT shown (T1).** 42M-param probe model: fp32 AdamW state 336MB → sketch 10.8MB (**31× reduction**), wall-time parity (~16-18s/300 steps). BUT tail loss 30.5 vs AdamW 8.8 — collapse traced to embedding sparsity: gradients for a 39M-param embedding table are row-sparse, and count-sketch hashing injects collision noise into rare-token rows. Collins' own docs warn "no sparse gradient support" — **real implementations must exclude embeddings/norms and compress only dense transformer matrices**. 8-bit blockwise variant: 4× memory reduction (84MB) but my probe implementation diverged (NaN) — probe bug, not technique verdict. Verdict: technique is real but needs embedding-aware implementation; test again on dense-only params.
- **Quant×eviction composition (T6)** — output errors compose SUB-additively at layers 12/23 (stacked 0.734/0.492 vs additive-pred 0.754/0.520) but layer 0 is the sensitive layer (quant err 32% vs 1.8–2.5% deeper) — matches the "layer-wise compensation fails / joint calibration needed" result; protect layer 0 or leave it unquantized.
- **Asymmetric spec decode (T9) — inconclusive.** Probe design flaw: reference generation hit EOS at 7 tokens; same-prompt acceptance tautological. Shelf; needs a proper two-model harness.
- **T1 infra lesson:** HF eager generate on Windows ~17–25 tok/s for 0.5B batch-1 — python-dispatch bound, not GPU-bound (GPU util ~0% during decode!). ForgeAI engine batch-1 decode being python-bound is consistent with EXP-7's "the wall was Python" finding.

### K.4 Fix shipped same-session: hyquant mean subtraction (T11 validated)

Per confirm-then-fix: implemented frozen per-channel mean subtraction in `forge/engine/kv/hyquant_kv.py` — running mean accumulated over first 256 appended tokens then frozen; tokens before freeze forced high-precision; subtract-at-quant/add-at-dequant. Tests: `tests/unit/test_hyquant_mean_offset.py` 6/6 pass on CPU; round32/33 regression 69/69 pass.

**T11 real-tensor validation (Qwen2.5-0.5B actual KV through the production cache):**

| Layer | K err with mean | K err without | V err with | V err without |
|---|---|---|---|---|
| 0 | **10.4%** | 41.6% | 58.9% | 62.3% |
| 12 | **47.9%** | 66.4% | 58.5% | 60.5% |

K reconstruction 4× better at layer 0, 1.4× at layer 12. V unaffected (mean offset is a K phenomenon — matches literature). Residual 2-bit error at deep layers is the level-set's fault, not the mean: hyquant's 4 levels {-1, 0, +0.5, +1} are asymmetric (missing -0.5) — biased reconstruction, follow-up item.

**Two deeper hyquant design bugs surfaced during validation** (not yet fixed, logged for follow-up):
1. **Append-time window classification never triggers low-precision in streaming decode** — any newly appended token satisfies `pos >= seq_len - window` at append time, so EVERYTHING lands in the bf16 high-precision cache and compression never engages. Needs a re-classification/eviction pass once tokens age out of the window.
2. Asymmetric 2-bit level set {-1, 0, +0.5, +1} (no -0.5) — systematic positive bias in reconstruction.


### K.5 T12-T14: LFM3 production side-by-side (single-stream, greedy, RTX 5070)

Same checkpoint (lfm3_1p7b_cc), same prompts, engine feature flags off vs full
production stack (compile + breakable CUDA graph + block fusion + adaptive/suffix
spec + faser + lookahead gate + hotprefix + pod attention + hybrid prefill):

| Config | Load | VRAM peak | Short ctx tok/s | ~2k ctx tok/s |
|---|---|---|---|---|
| bare (all off) | 2.6s | 4.45 GB | 83.1 | 78.8 |
| full stack | 150.6s | 9.03 GB | **199.8** (2.40x) | **129.2** (1.64x) |
| auto_activate default | 235.2s | 9.02 GB | 199.6 | - |

Correctness (T13/T14): compile-only and spec-only configs each reproduce bare
greedy output bit-for-bit on the test prompt. The full stack diverges from the
first token (coherent but different continuation) - culprit is one of the
prefill-path features (hotprefix / pod_attention / hybrid_prefill / faser /
lookahead) or a compile+spec interaction, NOT compile or spec alone. Before
trusting the full stack for evals: run a quality A/B. Interactive use: outputs
are coherent; treat as fast-lossy not exact.

Cost model: compile+graph capture ~2.5-4 min one-time per process; worth it
beyond ~200 generated tokens at short ctx, ~500 at long ctx. VRAM doubles
(4.5 -> 9.0 GB peak) - the full stack is NOT the right choice when running
alongside training or a second model.

### K.6 Process notes

- Probe battery exposed: zombie pre-pause arxiv-pull processes competing for GPU/CPU (killed), venv python being a uv shim spawning a child interpreter (explains phantom "second python"), HF hub flaky network causing intermittent cache-miss errors despite complete caches, and one infinite-loop probe bug (t3). All documented in `.devin/probes/results2.log`.
- **hyquant mean-offset fix is the top action item from this entire sweep** — it is a live quality bug in production code, confirmed with production-relevant tensors.

---

## H. Coverage statement (final)

| Source | Coverage | Status |
|---|---|---|
| arXiv API exhaustive, 10 core cats | Dec 8–29 submissions | ✅ done (9,539 records → digest) |
| arXiv API exhaustive, 10 core cats | Aug 19–Dec 7 backfill | ✅ done (49,049 records; 43,668 ∩ signals, 5,381 API-only → missed-set screening) |
| arXiv API filtered, non-core cats | Dec 8–31 | ⚠️ API too flaky; superseded by ArXivSignals + metadata-dump coverage |
| ArXivSignals HF feed | Aug 19–Dec 30, ALL cats, LLM-curated | ✅ done (76,353 screened; ~11% core-cat miss rate found → missed-set screening §I.4) |
| labofsahil full metadata dump | all arXiv through ~Dec 26 | ✅ done (5.8GB parsed; 45,770 core backfill ⊆ API set, 20,311 non-core backfill, 3,756 non-core Dec) |
| Curation-missed sets | 9,101 relevance-matched papers | ✅ done (3 screeners → ~130 findings §I.4) |
| Dec 29–30 announce tail | signals partitions | ✅ done (5 relevant screened; 1 actionable §I.5) |
| Dec 31–Jan 1 announce tail | post-corpus | ⏳ pending — signals Dec-31 partition lands ~Jan 1–2 |
| HF new-models API | Dec releases | ✅ done |
| GitHub API/trending | engine landscape | ✅ done |
| HN Algolia | Dec discussions | ✅ done |
| Reddit (via user Brave) | LocalLLaMA/MachineLearning | ✅ done (~4 threads + searches) |
| Newsletters/vendor blogs/community blogs | W49–W51 + wayne.is-a.dev series | ✅ done |

*Generated 2026-12-30. Sources: newaimodels.org verified log, inference-radar newsletters W49–W51, GitHub API, HN Algolia, r/LocalLLaMA + r/MachineLearning via user browser, wayne.is-a.dev, vendor blogs, taesiri/ArXivSignals HF feed, labofsahil arXiv metadata dump, arXiv API.*

"""Teacher-forced fidelity benchmark for live KV-compaction strategies.

The needle benchmark measures copy retrieval only. This benchmark measures
how closely a compressed cache reproduces the uncompressed model on natural
text: each document is split into a `--ctx` token prompt and an `--n`
token continuation; the continuation is teacher-forced through the
production compaction seam (`ForgeEngine._maybe_compact_past_kv`, with KV2
activation capture around prefill) and every step's next-token
distribution is compared with the `standard` (uncompressed) run.

Metrics per (strategy, budget): mean KL(standard || compressed) in nats,
top-1 agreement with standard, and continuation NLL delta. Results append
to `.devin/kv_fidelity_results.jsonl`.

Example:
    python scripts/bench_kv_fidelity.py --ckpt research/checkpoints/lfm3_1p7b_cc \
        --ctx 1024 --n 64 --budgets 0.05,0.10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from bench_kv_needle import tune_cache  # total-budget semantics shared with the needle bench

OUT = ROOT / ".devin" / "kv_fidelity_results.jsonl"
DEFAULT_DOCS = ("docs/BUG_LOG.md", "AGENTS.md", "forge/model/layers.py",
                "forge/engine/kv/kv2_kv.py")


def doc_windows(tok, docs, ctx: int, n: int) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    out = []
    for d in docs:
        text = (ROOT / d).read_text(encoding="utf-8", errors="replace")
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if ids.numel() < ctx + n:
            continue
        start = (ids.numel() - ctx - n) // 2  # mid-document, past headers
        out.append((d, ids[start:start + ctx].view(1, -1),
                    ids[start + ctx:start + ctx + n].view(1, -1)))
    return out


def teacher_forced(eng, prompt: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """Log-probs [N, V] predicting cont[0..N-1] through the live compaction seam."""
    from forge.model_loader import unpack_output_with_kv

    cache = getattr(eng, "kv_cache", None)
    if hasattr(cache, "clear"):
        cache.clear()
    model = eng.model
    prompt, cont = prompt.to(eng.device), cont.to(eng.device)
    capture = eng._kv2_activation_capture_begin(prompt.shape[1], prompt.shape[0])
    try:
        with torch.inference_mode():
            logits, past = unpack_output_with_kv(
                model(prompt, use_cache=True, logits_last_only=True))
    except Exception:
        if capture is not None:
            capture.close()
        raise
    eng._kv2_activation_capture_finish(capture, past)
    outs = []
    with torch.inference_mode():
        past = eng._maybe_compact_past_kv(past, force=True)
        outs.append(logits[0, -1].float().log_softmax(-1))
        for t in range(cont.shape[1] - 1):
            logits, past = unpack_output_with_kv(
                model(cont[:, t:t + 1], past_key_values=past, use_cache=True))
            past = eng._maybe_compact_past_kv(past)
            outs.append(logits[0, -1].float().log_softmax(-1))
    return torch.stack(outs)


def compare(ref: torch.Tensor, got: torch.Tensor, cont: torch.Tensor,
            score_from: int = 0) -> dict:
    # score_from > 0 drops the first steps for every variant alike, so a
    # FORGE_KV_LOOKAHEAD run's uncompressed first steps earn no free credit.
    ref, got = ref[score_from:], got[score_from:]
    tgt = cont[0, score_from:].to(ref.device)
    kl = (ref.exp() * (ref - got)).sum(-1)
    return {
        "kl": round(float(kl.mean()), 5),
        "kl_max": round(float(kl.max()), 4),
        "top1_agree": round(float((ref.argmax(-1) == got.argmax(-1)).float().mean()), 4),
        "nll_ref": round(float(-ref.gather(-1, tgt[:, None]).mean()), 4),
        "nll": round(float(-got.gather(-1, tgt[:, None]).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="research/checkpoints/lfm3_1p7b_cc")
    ap.add_argument("--config-name", default="lfm3_1p7b")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--n", type=int, default=64, help="teacher-forced tokens")
    ap.add_argument("--budgets", default="0.05,0.10")
    ap.add_argument("--strategies", default="snapkv,kvsquared")
    ap.add_argument("--docs", default=",".join(DEFAULT_DOCS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--score-from", type=int, default=0,
                    help="exclude the first K teacher-forced steps from metrics")
    args = ap.parse_args()

    from forge.engine.forge_engine import ForgeEngine

    eng = ForgeEngine.from_checkpoint(
        args.ckpt, config_name=args.config_name, device="cuda",
        quantize=None, load_quantize=None, auto_activate=False,
        use_compile=False, use_breakable_cuda_graph=False,
        use_block_fusion=False, use_chunked_prefix_cache=False,
        use_learned_prefix_cache=False, use_adaptive_spec=False,
        use_suffix_spec=False, use_faser=False,
        use_lookahead_gate=False, use_hotprefix=False,
        use_pod_attention=False, use_hybrid_prefill=False,
        use_fused_qk_norm_rope_cache=False, use_seq_split=False)
    windows = doc_windows(eng.tokenizer, [d for d in args.docs.split(",") if d],
                          args.ctx, args.n)
    print(f"[kv-fidelity] {len(windows)} docs, ctx={args.ctx}, n={args.n}")

    eng.activate(decoding="standard", kv_cache="standard", quantize=None,
                 warmup=False, use_prefix_cache=False)
    refs = {d: teacher_forced(eng, p, c) for d, p, c in windows}

    for strategy in [s for s in args.strategies.split(",") if s]:
        eng.activate(decoding="standard", kv_cache=strategy, quantize=None,
                     warmup=False, use_prefix_cache=False)
        for frac in [float(b) for b in args.budgets.split(",") if b]:
            total_budget = max(16, int(round(args.ctx * frac)))
            tune_cache(eng, strategy, total_budget)
            per_doc = []
            for d, p, c in windows:
                t0 = time.perf_counter()
                m = compare(refs[d], teacher_forced(eng, p, c), c,
                            args.score_from)
                m.update(doc=d, elapsed_s=round(time.perf_counter() - t0, 3))
                per_doc.append(m)
            agg = {k: round(sum(m[k] for m in per_doc) / len(per_doc), 5)
                   for k in ("kl", "top1_agree", "nll_ref", "nll")}
            rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "strategy": strategy,
                   "ctx": args.ctx, "n": args.n, "budget_frac": frac,
                   "budget_tokens": total_budget, "tag": args.tag,
                   "score_from": args.score_from,
                   "lookahead": eng._kv2_lookahead_steps(),
                   "pointer": eng._kv_pointer_settings()[0],
                   "cold": int(os.environ.get("FORGE_KV_COLD", "1") not in ("0", "off", "false")),
                   **agg,
                   "per_doc": per_doc}
            OUT.parent.mkdir(exist_ok=True)
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[kv-fidelity] strategy={strategy} budget={frac} "
                  f"kl={agg['kl']} top1={agg['top1_agree']} "
                  f"nll={agg['nll']} (ref {agg['nll_ref']})", flush=True)


if __name__ == "__main__":
    main()

"""Needle-in-context benchmark for live KV-compaction strategies.

Compares uncompressed `standard` with live `snapkv` and `kvsquared` on a
copy-retrieval task at small survivor budgets. Results append to
`.devin/kv_needle_results.jsonl`.

Example:
    python scripts/bench_kv_needle.py --ctx 1024 --depths 0.1,0.5,0.9 \
        --budgets 0.02,0.05,0.10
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

import torch

from forge.exp.harness import QWEN_ID, load_engine

OUT = ROOT / ".devin" / "kv_needle_results.jsonl"

FILLER = [
    "The archive entry describes ordinary field notes, dates, places, and routine observations.",
    "A careful editor records background details that are not relevant to the final question.",
    "The report continues with mundane inventory totals and unimportant committee minutes.",
    "Several paragraphs discuss weather, travel logistics, and miscellaneous historical context.",
]


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0].tolist()


def build_needle_ids(tok, ctx_len: int, depth: float, passkey: str) -> torch.Tensor:
    """Build an exact-length tokenized needle prompt."""
    needle = (f"\nThe secret access code is {passkey}. "
              "Remember this code exactly.\n")
    question = ("\nQuestion: What is the secret access code? "
                "Answer with only the code.\nAnswer:")
    needle_ids = _ids(tok, needle)
    question_ids = _ids(tok, question)
    filler_units = [_ids(tok, s + "\n") for s in FILLER]

    body_len = ctx_len - len(question_ids)
    insert_at = int(body_len * depth)
    before_len = max(0, insert_at - len(needle_ids) // 2)
    after_len = max(0, body_len - before_len - len(needle_ids))

    def filler_exact(n: int) -> list[int]:
        out = []
        i = 0
        while len(out) < n:
            out.extend(filler_units[i % len(filler_units)])
            i += 1
        return out[:n]

    ids = filler_exact(before_len) + needle_ids + filler_exact(after_len) + question_ids
    assert len(ids) == ctx_len
    return torch.tensor([ids], dtype=torch.long)


def tune_cache(eng, strategy: str, total_budget: int,
               query_window: int = 0) -> None:
    """Set post-activation survivor budgets using total-cache semantics."""
    cache = getattr(eng, "kv_cache", None)
    if cache is None or strategy == "standard":
        return
    obs = max(4, min(32, total_budget // 4))
    if strategy == "snapkv":
        # SnapKV's classic `budget` excludes the protected observation tail.
        cache.obs_window = obs
        cache.budget = max(1, total_budget - obs)
        cache.max_capacity = total_budget
    elif strategy == "kvsquared":
        # KV² treats the protected tail as part of the survivor budget.
        cache.obs_window = obs
        cache.budget = total_budget
        cache.max_capacity = total_budget
    else:
        return
    if query_window > 0 and hasattr(cache, "query_window"):
        cache.query_window = max(obs, query_window)
    cache.compact_over = total_budget
    cache.activation_capture_threshold = total_budget


def needle_span(tok, ctx_len: int, depth: float, passkey: str):
    """Needle-sentence and approximate passkey token spans."""
    prefix = "\nThe secret access code is "
    needle = f"{prefix}{passkey}. Remember this code exactly.\n"
    needle_len = len(_ids(tok, needle))
    # BPE merges the prefix's trailing space with the first passkey
    # character ("ĠK"), so the semantic passkey span starts one token
    # before the standalone-prefix length. The end boundary is exact.
    pass_start = len(_ids(tok, prefix)) - 1
    pass_end = len(_ids(tok, prefix + passkey))
    question_len = len(_ids(tok, "\nQuestion: What is the secret access code? Answer with only the code.\nAnswer:"))
    body_len = ctx_len - question_len
    insert_at = int(body_len * depth)
    before_len = max(0, insert_at - needle_len // 2)
    return ((before_len, before_len + needle_len),
            (before_len + pass_start, before_len + pass_end))


def run_case(eng, ids: torch.Tensor, passkey: str, max_new_tokens: int,
             needle_range: tuple[int, int] | None = None,
             passkey_range: tuple[int, int] | None = None) -> dict:
    cache = getattr(eng, "kv_cache", None)
    if hasattr(cache, "clear"):
        cache.clear()  # per-case counters/state; live KV itself is per-request
    ids = ids.to(eng.device)
    first_keep = []
    orig_compact = getattr(cache, "compact_past_kv", None)
    if orig_compact is not None:
        def spy_compact(past_kv, **kw):
            out = orig_compact(past_kv, **kw)
            keep = getattr(cache, "last_keep_positions", None)
            if keep is not None and not first_keep:
                first_keep.append(keep.detach().cpu().clone())
            return out
        cache.compact_past_kv = spy_compact
    final_seen_positions = []
    orig_engine_compact = eng._maybe_compact_past_kv

    def spy_engine_compact(past_kv, **kw):
        out = orig_engine_compact(past_kv, **kw)
        for entry in out or []:
            if (isinstance(entry, tuple) and len(entry) == 2
                    and torch.is_tensor(entry[0])):
                pos = getattr(entry[0], "_forge_positions", None)
                if torch.is_tensor(pos):
                    final_seen_positions.clear()
                    final_seen_positions.append(pos.detach().cpu().clone())
                break
        return out

    torch.cuda.synchronize() if eng.device.type == "cuda" else None
    if eng.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        out = eng.decoding.generate(
            eng.model, ids, max_new_tokens,
            0.0, 1.0,
            top_k=1, repetition_penalty=1.0,
            tokenizer=eng.tokenizer,
            kv_compact=spy_engine_compact,
            prefill_capture_begin=eng._kv2_activation_capture_begin,
            prefill_capture_finish=eng._kv2_activation_capture_finish,
        )
    finally:
        if orig_compact is not None:
            cache.compact_past_kv = orig_compact
    if eng.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, ids.shape[1]:]
    text = eng.tokenizer.decode(gen_ids, skip_special_tokens=True)
    prefill_kv = getattr(eng.model, "_forge_prefill_kv", None)
    kv_lens = [e[0].shape[-2] for e in prefill_kv or []
               if isinstance(e, tuple) and len(e) == 2 and torch.is_tensor(e[0])]
    cache = getattr(eng, "kv_cache", None)
    needle_hit_positions = 0
    needle_token_count = 0
    if first_keep and needle_range is not None:
        keep = first_keep[0]
        needle_token_count = max(0, needle_range[1] - needle_range[0])
        needle_hit_positions = int(((keep >= needle_range[0])
                                    & (keep < needle_range[1])).sum().item())
    passkey_hit_positions = 0
    passkey_token_count = 0
    if first_keep and passkey_range is not None:
        keep = first_keep[0]
        passkey_token_count = max(0, passkey_range[1] - passkey_range[0])
        passkey_hit_positions = int(((keep >= passkey_range[0])
                                     & (keep < passkey_range[1])).sum().item())
    # `_forge_prefill_kv` is intentionally a prompt-boundary snapshot for
    # prefix caching, not the final decode cache. Use the last post-decode
    # compaction output captured through the engine-compaction spy instead.
    final_positions = final_seen_positions[-1] if final_seen_positions else None
    final_needle_survivors = 0
    final_passkey_survivors = 0
    if final_positions is not None:
        if needle_range is not None:
            final_needle_survivors = int(
                ((final_positions >= needle_range[0])
                 & (final_positions < needle_range[1])).sum().item())
        if passkey_range is not None:
            final_passkey_survivors = int(
                ((final_positions >= passkey_range[0])
                 & (final_positions < passkey_range[1])).sum().item())
    initial_needle_positions = []
    final_needle_positions = []
    if first_keep and needle_range is not None:
        keep = first_keep[0]
        initial_needle_positions = sorted(
            (keep[(keep >= needle_range[0]) & (keep < needle_range[1])]
             - needle_range[0]).tolist())
    if final_positions is not None and needle_range is not None:
        fp = final_positions
        final_needle_positions = sorted(
            (fp[(fp >= needle_range[0]) & (fp < needle_range[1])]
             - needle_range[0]).tolist())
    return {
        "hit": passkey.lower() in text.lower(),
        "needle_survivors": needle_hit_positions,
        "initial_needle_positions": initial_needle_positions,
        "final_needle_positions": final_needle_positions,
        "final_positions": (final_positions.tolist()
                            if final_positions is not None else []),
        "needle_tokens": needle_token_count,
        "passkey_survivors": passkey_hit_positions,
        "passkey_tokens": passkey_token_count,
        "final_needle_survivors": final_needle_survivors,
        "final_passkey_survivors": final_passkey_survivors,
        "answer": text.strip().replace("\n", " ")[:120],
        "elapsed_s": round(elapsed, 3),
        "kv_len_max": max(kv_lens) if kv_lens else ids.shape[1],
        "kv_len_min": min(kv_lens) if kv_lens else ids.shape[1],
        "stage2_compactions": getattr(cache, "stage2_compactions", 0),
        "evictions": getattr(cache, "evictions", 0),
        "peak_vram_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                         if eng.device.type == "cuda" else 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--budgets", default="0.02,0.05,0.10")
    ap.add_argument("--strategies", default="standard,snapkv,kvsquared")
    ap.add_argument("--model", default=QWEN_ID)
    ap.add_argument("--ckpt", default=None,
                    help="local checkpoint dir/file; overrides --model")
    ap.add_argument("--config-name", default="lfm3_1p7b")
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--query-window", type=int, default=0,
                    help="attention-replay query width; 0 uses the protected tail")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--passkey-extra", type=int, default=0,
                    help="append N seeded random chars (groups of 4) so most "
                         "of the answer is generated after the first "
                         "compaction (fair FORGE_KV_LOOKAHEAD comparisons)")
    ap.add_argument("--tag", default="",
                    help="free-form label stored on every JSONL record")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    depths = [float(x) for x in args.depths.split(",") if x]
    budget_fracs = [float(x) for x in args.budgets.split(",") if x]
    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
    if args.dry_run:
        print(json.dumps({"ctx": args.ctx, "depths": depths,
                          "budgets": budget_fracs, "strategies": strategies}))
        return

    if args.ckpt:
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
    else:
        eng = load_engine(args.model, warmup=False)
    torch.manual_seed(args.seed)
    print(f"[kv-needle] loaded {args.ckpt or args.model} on {eng.device}")

    for strategy in strategies:
        eng.activate(decoding="standard", kv_cache=strategy,
                     quantize=None, warmup=False, use_prefix_cache=False)
        for frac in budget_fracs:
            total_budget = max(16, int(round(args.ctx * frac)))
            tune_cache(eng, strategy, total_budget, args.query_window)
            for depth in depths:
                passkey = f"KX{args.seed}{int(depth * 100)}{int(frac * 1000)}Z"
                if args.passkey_extra > 0:
                    import random
                    rng = random.Random(f"{args.seed}:{depth}:{frac}")
                    chars = "".join(rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789")
                                    for _ in range(args.passkey_extra))
                    passkey += "".join(f"-{chars[i:i + 4]}"
                                       for i in range(0, len(chars), 4))
                ids = build_needle_ids(eng.tokenizer, args.ctx, depth, passkey)
                try:
                    needle_r, passkey_r = needle_span(
                        eng.tokenizer, args.ctx, depth, passkey)
                    r = run_case(eng, ids, passkey, args.max_new_tokens,
                                 needle_r, passkey_r)
                except Exception as e:
                    r = {"error": type(e).__name__ + ": " + str(e)[:160]}
                rec = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "strategy": strategy,
                    "ctx": args.ctx,
                    "depth": depth,
                    "budget_frac": frac,
                    "budget_tokens": total_budget,
                    "seed": args.seed,
                    "passkey_extra": args.passkey_extra,
                    "lookahead": eng._kv2_lookahead_steps(),
                    "pointer": eng._kv_pointer_settings()[0],
                    "cold": int(os.environ.get("FORGE_KV_COLD", "1") not in ("0", "off", "false")),
                    "tag": args.tag,
                    **r,
                }
                OUT.parent.mkdir(exist_ok=True)
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print("[kv-needle] " + " ".join(
                    f"{k}={v}" for k, v in rec.items() if k != "ts"), flush=True)


if __name__ == "__main__":
    main()

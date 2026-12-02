"""Bonsai-player client for self-play: OpenAI-compatible API client for the
PrismML Ternary Bonsai llama-server, with per-call stats tracking.

The server is a thinking model: reasoning lands in `reasoning_content`, the
final answer in `content`. Both are counted toward usage; callers almost
always want only `content` — but if the thinking budget eats the whole
completion, content comes back empty (counted as a failure downstream).

Stats: every call is recorded (phase, latency, token counts, tok/s) and can
be flushed to the driver's epoch log. This is the "model stats" half of the
self-play observability the user asked for.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field


@dataclass
class BonsaiStats:
    """Accumulates per-call inference stats."""
    calls: list[dict] = field(default_factory=list)

    def record(self, phase: str, latency_s: float, usage: dict,
               finish: str, empty: bool, timings: dict | None = None) -> None:
        ct = usage.get("completion_tokens", 0)
        pt = usage.get("prompt_tokens", 0)
        timings = timings or {}
        self.calls.append({
            "phase": phase,
            "latency_s": round(latency_s, 2),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "tok_s": round(ct / max(latency_s, 1e-6), 1),
            "finish": finish,
            "empty": empty,
            "cache_n": timings.get("cache_n", 0),
            "uncached_prompt_n": timings.get("prompt_n", 0),
            "server_prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 1),
            "server_decode_tok_s": round(timings.get("predicted_per_second", 0.0), 1),
            "draft_n": timings.get("draft_n", 0),
            "draft_n_accepted": timings.get("draft_n_accepted", 0),
            "ts": round(time.time(), 1),
        })

    def summary(self, since: int = 0) -> dict:
        """Aggregate stats over calls[since:] — per-epoch model telemetry."""
        window = self.calls[since:]
        if not window:
            return {"calls": 0}
        toks = sum(c["completion_tokens"] for c in window)
        secs = sum(c["latency_s"] for c in window)
        draft_n = sum(c.get("draft_n", 0) for c in window)
        cached = sum(c.get("cache_n", 0) for c in window)
        uncached = sum(c.get("uncached_prompt_n", 0) for c in window)
        return {
            "calls": len(window),
            "completion_tokens": toks,
            "prompt_tokens": sum(c["prompt_tokens"] for c in window),
            "gen_seconds": round(secs, 1),
            "mean_tok_s": round(toks / max(secs, 1e-6), 1),
            "empty_rate": round(sum(c["empty"] for c in window)
                                / len(window), 3),
            "length_finish_rate": round(
                sum(c["finish"] == "length" for c in window)
                / len(window), 3),
            "cache_hit_rate": round(cached / max(cached + uncached, 1), 3),
            "draft_accept_rate": round(
                sum(c.get("draft_n_accepted", 0) for c in window)
                / max(draft_n, 1), 3),
        }


class BonsaiPlayer:
    """Thin OpenAI-compatible client for the local Bonsai llama-server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8399",
                 max_tokens: int = 3072, temperature: float = 1.0,
                 top_p: float = 0.95, top_k: int = 20, min_p: float = 0.0,
                 timeout_s: float = 240.0):
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.timeout_s = timeout_s
        self.stats = BonsaiStats()
        self.live_log = None  # optional path: append each call record as it happens
        self.log_content = False  # include final answer text in live-log records
        self.epoch_tag = None  # optional int stamped into live-log records
        self._log_lock = threading.Lock()

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health",
                                        timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def chat(self, prompt: str, phase: str = "misc",
             max_tokens: int | None = None, think: bool = True,
             effort: str | None = None) -> str:
        """Single-turn chat completion. Returns the final answer text
        (content), never the reasoning trace. Empty string on failure.
        think=False disables server-side reasoning (~4x faster; use for
        format-following generations that don't need deliberation)."""
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if effort is not None:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        elif not think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                resp = json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            self.stats.record(phase, time.time() - t0, {}, "error", True)
            return ""
        dt = time.time() - t0
        choice = resp.get("choices", [{}])[0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        usage = resp.get("usage", {})
        self.stats.record(phase, dt, usage,
                          choice.get("finish_reason", "?"),
                          not content.strip(),
                          timings=resp.get("timings", {}))
        if self.live_log:
            try:
                rec = dict(self.stats.calls[-1])
                if self.epoch_tag is not None:
                    rec["epoch"] = self.epoch_tag
                if self.log_content:
                    rec["content"] = content
                with self._log_lock:
                    with open(self.live_log, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        return content

    def chat_batch(self, prompts: list[str], phase: str = "misc",
                   max_tokens: int | None = None, think: bool = True,
                   effort: str | None = None,
                   workers: int = 4) -> list[str]:
        """Parallel batch via threads — the server multiplexes slots.
        Falls back to serial for tiny batches."""
        if len(prompts) <= 1:
            return [self.chat(p, phase=phase, max_tokens=max_tokens,
                              think=think, effort=effort)
                    for p in prompts]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self.chat, p, phase, max_tokens, think,
                              effort)
                    for p in prompts]
            return [f.result() for f in futs]

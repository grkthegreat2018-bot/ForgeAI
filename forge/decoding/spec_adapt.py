"""OpenSet-style adaptive speculative draft-depth control.

Port of the model-independent controller in openset-llm patch 0005.  It
chooses the speculation depth with the best measured expected tokens/sec,
rather than using the common fixed-depth or accept-all/reject-one heuristics:

* per-position chain acceptance is estimated from a sliding window with a
  Beta(1.2, 2.0) prior;
* per-depth wall-clock cost is an EMA, with unexplored depths extrapolated by
  a linear cost model ``(1 + kappa * d)``;
* hysteresis avoids oscillation and periodic exploration refreshes neighbour
  cost estimates.

Verification still decides every emitted token, so changing depth cannot
change greedy outputs — only speed.
"""
from __future__ import annotations

import os
import time
from collections import deque


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class SpecAdaptController:
    """Adaptive draft-depth controller for one generation request.

    Parameters mirror openset-llm's ``LLAMA_SPEC_ADAPT_*`` knobs, prefixed
    with ``FORGE_`` here.  ``max_depth`` is the implementation's hard draft
    budget (for example the number of MTP heads).
    """

    def __init__(self, max_depth: int, min_depth: int | None = None):
        self.max_depth = max(0, min(8, int(max_depth)))
        self.min_depth = (max(0, min(self.max_depth, _env_int(
            "FORGE_SPEC_ADAPT_MIN", 0)))
            if min_depth is None else max(0, min(self.max_depth, int(min_depth))))
        self.kappa = _env_float("FORGE_SPEC_ADAPT_KAPPA", 0.18)
        self.window = max(1, _env_int("FORGE_SPEC_ADAPT_W", 48))
        self.hysteresis = max(0.0, _env_float("FORGE_SPEC_ADAPT_HYST", 0.02))
        self.explore_every = max(0, _env_int("FORGE_SPEC_ADAPT_EXPLORE", 16))
        self.anchor = bool(_env_int("FORGE_SPEC_ADAPT_ANCHOR", 0))

        self.ms = [0.0] * 9
        self.n = [0] * 9
        self.count = [0] * 9
        self.steps = 0
        self.hist: deque[tuple[int, int]] = deque(maxlen=self.window)
        self._pending_depth: int | None = None
        self._t0 = 0.0

    def reset(self) -> None:
        self.ms[:] = [0.0] * 9
        self.n[:] = [0] * 9
        self.count[:] = [0] * 9
        self.steps = 0
        self.hist.clear()
        self._pending_depth = None
        self._t0 = 0.0

    def _acceptance_q(self) -> list[float]:
        """Posterior probability that draft position i is accepted."""
        q = []
        for i in range(max(self.max_depth, 1)):
            acc = 1.2   # Beta prior mean 0.6, weight 2 — openset default
            tri = 2.0
            for depth, accepted in self.hist:
                if depth > i and accepted >= i:
                    tri += 1.0
                    if accepted > i:
                        acc += 1.0
            q.append(acc / tri)
        return q

    def choose_depth(self) -> int:
        """Choose the depth for the next draft/verify step."""
        dmax = self.max_depth
        dmin = self.min_depth
        self.steps += 1
        q = self._acceptance_q()

        ref = -1
        for d in range(dmax + 1):
            if self.n[d] > 0 and (ref < 0 or self.n[d] > self.n[ref]):
                ref = d
        T = [0.0] * 9
        for d in range(dmax + 1):
            if self.n[d] > 0:
                T[d] = self.ms[d]
            elif ref >= 0:
                T[d] = self.ms[ref] * (1.0 + self.kappa * d) / (1.0 + self.kappa * ref)
            else:
                T[d] = 1.0 + self.kappa * d

        # V[d] = expected emitted tokens per step / measured ms per step.
        V = [0.0] * 9
        emitted = 1.0
        chain = 1.0
        for d in range(dmax + 1):
            if d > 0:
                chain *= q[d - 1]
                emitted += chain
            V[d] = emitted / max(T[d], 1e-9)

        if self.anchor and dmax > 0:
            best = dmax
            bestv = V[dmax]
            for d in range(dmin, dmax):
                if V[d] > V[dmax] * (1.0 + self.hysteresis) and V[d] > bestv:
                    bestv = V[d]
                    best = d
        else:
            best = dmin
            bestv = -1.0
            for d in range(dmin, dmax + 1):
                if bestv < 0.0 or V[d] > bestv * (1.0 + self.hysteresis):
                    bestv = V[d]
                    best = d

        ex = self.explore_every
        if ex > 0:
            if self.steps % ex == ex // 2 and best + 1 <= dmax:
                best += 1
            elif self.steps % ex == 0 and best - 1 >= dmin:
                best -= 1

        self.count[best] += 1
        self._pending_depth = best
        self._t0 = time.perf_counter()
        return best

    def record(self, depth: int, accepted: int) -> float:
        """Record a completed draft/verify step; returns elapsed ms."""
        if self._pending_depth is None:
            return 0.0
        elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        d = max(0, min(8, int(depth)))
        self.ms[d] = elapsed_ms if self.n[d] == 0 else 0.8 * self.ms[d] + 0.2 * elapsed_ms
        self.n[d] += 1
        if depth > 0:
            self.hist.append((int(depth), int(accepted)))
        self._pending_depth = None
        return elapsed_ms

    def stats(self) -> dict:
        return {
            "steps": self.steps,
            "depth_counts": {d: self.count[d] for d in range(9) if self.count[d]},
            "ms_per_step": {d: self.ms[d] for d in range(9) if self.n[d]},
            "window": len(self.hist),
        }


def spec_adapt_enabled(default: bool = False) -> bool:
    """Whether OpenSet adaptive depth is enabled by environment."""
    return bool(_env_int("FORGE_SPEC_ADAPT", 1 if default else 0))

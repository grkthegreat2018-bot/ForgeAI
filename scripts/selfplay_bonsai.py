"""Self-play loop driven by the Ternary Bonsai 27B teacher (llama-server).

Plugs Bonsai into the AZR curriculum machinery (propose -> validate ->
solve -> export) by subclassing InfiniteCurriculum and routing only the
generation methods through the Bonsai OpenAI-compatible API. Everything
else — sandbox validation, functional-fingerprint clone rejection,
Goldilocks difficulty adaptation, diversity tracking — is the stock
curriculum.

No local training happens here: successful (task -> solution) pairs are
exported to an SFT JSONL that accumulates as the distillation pool for a
later best-base student.

Logging (the user requirement):
  results/selfplay_bonsai/<run>.jsonl      — per-epoch records, each with
      * self-play progress: proposed/validated/solved counts, rates,
        diversity, difficulty state, domain mix
      * model stats: calls, tokens, mean tok/s, empty/length-finish rates
  results/selfplay_bonsai/<run>.calls.jsonl — per-generation raw records
  results/selfplay_bonsai/<run>.sft.jsonl   — exported distillation pairs

Usage:
  venv\\Scripts\\python.exe scripts\\selfplay_bonsai.py --run bsp1 \
      --epochs 20 --tasks-per-epoch 8 --port 8399
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forge.self_play.infinite_curriculum import InfiniteCurriculum
from forge.self_play.bonsai_player import BonsaiPlayer

OUT_DIR = os.path.join("results", "selfplay_bonsai")


class BonsaiCurriculum(InfiniteCurriculum):
    """InfiniteCurriculum with generation routed to the Bonsai API.

    The stock generation paths are deeply local-model (Jamba ChatML,
    engine batching, think-cap processors); Bonsai handles its own chat
    template and thinking server-side, so we replace both generation
    entry points wholesale. Prefill tricks are dropped — Bonsai writes
    fenced code blocks natively, which is what the extraction layer
    parses.
    """

    def __init__(self, player: BonsaiPlayer, **kw):
        super().__init__(model=None, tokenizer=None, **kw)
        self.player = player

    # The chat-quality prompt paths are gated on `engine is not None` in
    # the stock class; Bonsai is API-backed, not a ForgeEngine, so force
    # them here. The legacy fallback prompts are raw-completion relics for
    # weak local models — empirically ill-posed for a strong teacher
    # (unbounded thinking, zero parseable output).
    def _propose_prompt(self, domain, difficulty, sig_hint, desc_hint):
        from forge.self_play.infinite_curriculum import (
            CHAT_PROPOSE_PROMPT, _PROPOSE_EXAMPLE_BANK)
        return CHAT_PROPOSE_PROMPT.format(
            domain=domain, difficulty=difficulty,
            signature=sig_hint, desc_hint=desc_hint,
            example=self.rng.choice(_PROPOSE_EXAMPLE_BANK),
            avoid_hint=self._avoid_hint(domain=domain))

    def _solve_prompt_text(self, task):
        from forge.self_play.infinite_curriculum import CHAT_SOLVE_PROMPT
        def _tc_repr(x, limit=384):
            r = repr(x)
            return r if len(r) <= limit else r[:limit] + "...<trunc>"
        test_lines = "\n".join(
            f"#   {task.solve_name}({', '.join(_tc_repr(a) for a in tc['args'])})"
            f" == {_tc_repr(tc['expected'])}"
            for tc in task.test_cases)
        return CHAT_SOLVE_PROMPT.format(
            description=task.description,
            solve_name=task.solve_name,
            sig_params=task.input_signature.split(" -> ")[0],
            test_lines=test_lines)

    def _assemble_solution(self, task, prompt, completion):
        """Chat-mode assembly: the reply carries the whole function in a
        fenced block. The stock legacy path concatenates prompt+completion
        (raw-completion continuation), which is garbage for chat replies —
        this mirrors the stock engine branch."""
        import re as _re
        from forge.self_play.infinite_curriculum import (
            _RE_PYTHON_BLOCK, _clean_code)
        code_match = _RE_PYTHON_BLOCK.search(completion)
        body = code_match.group(1) if code_match else completion
        if code_match is None:
            body = _re.sub(r'^\s*```\w*\s*\n', '', body)
        cleaned = _clean_code(body)
        if cleaned:
            body = cleaned
        if _re.search(r"def\s+" + _re.escape(task.solve_name) + r"\s*\(",
                      body):
            return body
        sig = task.input_signature.split(" -> ")[0]
        indented = "\n".join(
            "    " + ln if ln.strip() else ln
            for ln in body.strip("\n").split("\n"))
        return f"def {task.solve_name}{sig}:\n{indented}"

    # Proposals need self-consistency across spec/tests/reference — pure
    # no-think output is incoherent rambling (validation rate collapses to
    # ~0), full thinking costs 55-70s/call. effort-medium is the measured
    # middle: coherent output at ~17s/call. Solutions keep full thinking.
    def _generate_batch(self, prompts, min_tokens=0, think_budget=0,
                        close_suffix="", prefill=None, seeds=None):
        propose = self._trace_phase == "propose"
        return self.player.chat_batch(
            prompts, phase=self._trace_phase,
            max_tokens=2560 if propose else None,
            effort="medium" if propose else None)

    def _generate(self, prompt, min_tokens=0, think_budget=0,
                  close_suffix="", prefill=None):
        propose = self._trace_phase == "propose"
        return self.player.chat(
            prompt, phase=self._trace_phase,
            max_tokens=2560 if propose else None,
            effort="medium" if propose else None)


def export_pair(task, code: str) -> dict:
    return {
        "domain": task.domain,
        "difficulty": task.difficulty,
        "description": task.description,
        "signature": task.signature,
        "test_cases": [
            {"args": list(tc.get("args", [])), "expected": tc.get("expected")}
            for tc in task.test_cases[:8]
        ],
        "reference": task.ref_code,
        "solution": code,
        "ts": round(time.time(), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bsp1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tasks-per-epoch", type=int, default=8)
    ap.add_argument("--propose-batch", type=int, default=4)
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--max-tokens", type=int, default=6144)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"{args.run}.jsonl")
    calls_path = os.path.join(OUT_DIR, f"{args.run}.calls.jsonl")
    sft_path = os.path.join(OUT_DIR, f"{args.run}.sft.jsonl")

    player = BonsaiPlayer(base_url=f"http://127.0.0.1:{args.port}",
                          max_tokens=args.max_tokens)
    player.live_log = calls_path
    if not player.healthy():
        print(f"[bsp] ERROR: no Bonsai server on :{args.port} — start "
              f"llama-server first")
        sys.exit(1)

    curriculum = BonsaiCurriculum(player, device="cpu", max_gen_tokens=512,
                                  temperature=1.0, top_k=20, top_p=0.95)

    domains = list(InfiniteCurriculum.DOMAINS)
    print(f"[bsp] run={args.run} epochs={args.epochs} "
          f"tasks/epoch={args.tasks_per_epoch}")

    log_f = open(log_path, "a", encoding="utf-8")
    sft_f = open(sft_path, "a", encoding="utf-8")

    for epoch in range(args.epochs):
        t0 = time.time()
        player.epoch_tag = epoch
        mark = len(player.stats.calls)
        domain = domains[epoch % len(domains)]

        tasks = curriculum.propose_tasks(domain=domain,
                                         n=args.tasks_per_epoch,
                                         batch_size=args.propose_batch)
        n_valid = len(tasks)

        solved = 0
        exported = 0
        if tasks:
            results = curriculum.solve_tasks_batch(tasks)
            for item in results:
                if item is None:
                    continue
                task, result, _ms = item
                if result.get("final_success"):
                    solved += 1
                    best = next((a.get("code", "") for a in
                                 result.get("attempts", [])
                                 if a.get("success")), "")
                    if best:
                        sft_f.write(json.dumps(export_pair(task, best))
                                    + "\n")
                        exported += 1
            sft_f.flush()

        model_stats = player.stats.summary(since=mark)
        st = curriculum.stats
        rec = {
            "epoch": epoch,
            "domain": domain,
            "wall_s": round(time.time() - t0, 1),
            "proposed_valid": n_valid,
            "solved": solved,
            "exported": exported,
            "solve_rate": round(solved / max(n_valid, 1), 3),
            "validation_rate": round(st.validation_rate, 3),
            "diversity": round(st.diversity_score, 3),
            "model": model_stats,
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"[bsp] ep{epoch} {domain}: valid={n_valid} "
              f"solved={solved} exported={exported} "
              f"tok/s={model_stats.get('mean_tok_s', 0)} "
              f"empty={model_stats.get('empty_rate', 0)} "
              f"({rec['wall_s']}s)")

    print(f"[bsp] done — log {log_path} · sft {sft_path}")


if __name__ == "__main__":
    main()

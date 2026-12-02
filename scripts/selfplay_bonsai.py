"""Self-play/task-bank driver for Ternary Bonsai 27B on llama-server.

Modes:
  epoch   — original coupled propose -> validate -> solve -> export loop
  propose — generate/validate tasks only; they persist in --task-queue-dir
  solve   — reload persisted tasks and solve them, logging every attempt

The split modes are the RSI data-engine path: large task banks can be built
by one model, then solved by the same model, a student, or a coding-specialist
backend without reloading models per task.

Artifacts in results/selfplay_bonsai/:
  <run>.jsonl         — per-epoch/per-batch summaries with model telemetry
  <run>.calls.jsonl   — per-generation inference stats
  <run>.sft.jsonl     — verified positive task/solution pairs only
  <run>.attempts.jsonl — complete task-level positive+negative attempt records
  <run>.server.log    — managed llama-server log, when started by this driver

Interrupt/resume contract:
  * create results/selfplay_bonsai/<run>.STOP to request a clean stop at the
    next proposal/retry/batch boundary;
  * task-level attempts are append-only JSONL and completed tasks are skipped
    when rerunning the same solver configuration;
  * interruption inside a solve batch may redo that batch, but never corrupts
    prior records;
  * --max-minutes provides a second graceful compute-reclaim control;
  * a driver-owned llama-server is stopped on normal or abnormal driver exit.

Usage:
  venv\\Scripts\\python.exe scripts\\selfplay_bonsai.py --run bsp1 \
      --mode epoch --epochs 20 --tasks-per-epoch 8 --port 8399

By default the driver starts the optimized llama-server itself when absent
and stops that owned server on exit. Use --no-manage-server only when
attaching to an externally managed server.
"""
from __future__ import annotations

import argparse
import ast
import atexit
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forge.self_play.infinite_curriculum import InfiniteCurriculum
from forge.self_play.bonsai_player import BonsaiPlayer

OUT_DIR = os.path.join("results", "selfplay_bonsai")


class BonsaiCurriculum(InfiniteCurriculum):
    """InfiniteCurriculum with generation routed to the Bonsai API."""

    def __init__(self, player: BonsaiPlayer,
                 propose_effort: str | None = "medium",
                 solver_effort: str | None = None,
                 propose_max_tokens: int | None = 4608,
                 solver_max_tokens: int | None = None,
                 **kw):
        kw.setdefault("completion_is_reply", True)
        super().__init__(model=None, tokenizer=None, **kw)
        self.player = player
        self.propose_effort = propose_effort
        self.solver_effort = solver_effort
        self.propose_max_tokens = propose_max_tokens
        self.solver_max_tokens = solver_max_tokens

    # The stock chat-quality prompt paths are gated on `engine is not None`;
    # Bonsai is API-backed, so force them here.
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
        """Extract the complete function from a chat reply."""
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

    def _generation_options(self, propose: bool):
        effort = self.propose_effort if propose else self.solver_effort
        max_tokens = (self.propose_max_tokens if propose
                      else self.solver_max_tokens)
        think = True
        if effort is not None and effort.lower() in {"off", "none", "false", "0"}:
            think = False
            effort = None
        return max_tokens, think, effort

    def _generate_batch(self, prompts, min_tokens=0, think_budget=0,
                        close_suffix="", prefill=None, seeds=None):
        propose = self._trace_phase == "propose"
        max_tokens, think, effort = self._generation_options(propose)
        return self.player.chat_batch(
            prompts, phase=self._trace_phase,
            max_tokens=max_tokens, think=think, effort=effort)

    def _generate(self, prompt, min_tokens=0, think_budget=0,
                  close_suffix="", prefill=None):
        propose = self._trace_phase == "propose"
        max_tokens, think, effort = self._generation_options(propose)
        return self.player.chat(
            prompt, phase=self._trace_phase,
            max_tokens=max_tokens, think=think, effort=effort)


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


DEFAULT_SERVER_EXE = r"D:\windsurf\llama-prism\llama-server.exe"
DEFAULT_MODEL = r"D:\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
DEFAULT_KV_BIAS = r"D:\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-kv-bias.gguf"


def server_command(args) -> list[str]:
    """Canonical optimized llama-server invocation for benchmark runs."""
    cmd = [
        args.server_exe,
        "-m", args.model,
        "-ngl", "99", "-fa", "on", "-c", "32768", "-np", "4",
        "--kv-unified", "--checkpoint-every-nt", "1024",
        "--checkpoint-min-step", "1024",
        "-ctk", "q4_0", "-ctv", "q4_0", "-ctkd", "q4_0", "-ctvd", "q4_0",
    ]
    if os.path.exists(args.kv_bias):
        cmd += ["--kv-mean-center", args.kv_bias]
    cmd += [
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0",
        "--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
        "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.1",
        "--metrics", "--port", str(args.port),
    ]
    return cmd


def start_owned_server(args, log_path: str):
    """Start llama-server owned by this process."""
    env = os.environ.copy()
    env.update({
        "GGML_CUDA_FWHT_MMQ": "1",
        "GGML_CUDA_FWHT_MMQ_GLU": "1",
        "GGML_CUDA_GDN_L8P": "1",
        "GGML_CUDA_ARN_PRE": "1",
    })
    log_f = open(log_path, "a", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        server_command(args), stdout=log_f, stderr=subprocess.STDOUT,
        env=env, cwd=os.getcwd())
    job = None
    try:
        from research.persistent_executor import assign_to_job
        handle = getattr(proc, "_handle", None)
        if handle is not None:
            job = assign_to_job(handle, allow_children=True)
    except Exception:
        job = None
    return proc, job, log_f


def stop_owned_server(proc, job, log_f) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if job is not None:
        try:
            from research.persistent_executor import close_job
            close_job(job)
        except Exception:
            pass
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass


class StopController:
    """Run-scoped graceful stop control."""

    def __init__(self, path: str, start_s: float, max_minutes: float = 0.0):
        self.path = path
        self.start_s = start_s
        self.max_minutes = max_minutes
        self.reason = ""
        self._announced = False

    def __call__(self) -> bool:
        if os.path.exists(self.path):
            self.reason = f"stop file exists: {self.path}"
        elif self.max_minutes and (time.time() - self.start_s) >= self.max_minutes * 60:
            self.reason = f"max minutes reached: {self.max_minutes}"
        if self.reason and not self._announced:
            print(f"[bsp] stop requested ({self.reason})")
            self._announced = True
        return bool(self.reason)


def json_default(obj):
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return repr(obj)


def append_jsonl(f, obj: dict) -> None:
    f.write(json.dumps(obj, default=json_default) + "\n")
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        pass


def solver_key(args) -> str:
    effort = args.solver_effort or "default"
    max_tokens = args.solver_max_tokens or args.max_tokens
    model = os.path.basename(args.model)
    return f"{model}|effort={effort}|max_tokens={max_tokens}"


def load_completed_tasks(path: str, key: str) -> set[str]:
    """Read append-only task records and return tasks completed by this solver."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (rec.get("solver_key") == key and rec.get("task_id")
                    and not rec.get("interrupted")):
                done.add(rec["task_id"])
    return done


def attempt_record(task, result: dict, elapsed_ms: float,
                   args, batch_index: int, interrupted: bool = False) -> dict:
    attempts = []
    for a in result.get("attempts", []):
        attempts.append({
            "round": a.get("round", 0),
            "sample": a.get("sample", 0),
            "temperature": a.get("temperature"),
            "success": bool(a.get("success")),
            "error": a.get("error", ""),
            "code": a.get("code", ""),
        })
    return {
        "schema": "azr_attempt_v1",
        "run": args.run,
        "batch_index": batch_index,
        "task_id": task.id,
        "domain": task.domain,
        "difficulty": task.difficulty,
        "description": task.description,
        "signature": task.signature,
        "test_cases": task.test_cases,
        "reference": task.ref_code,
        "solver_key": solver_key(args),
        "solver": {
            "backend": "llama_server_openai",
            "model": args.model,
            "solver_effort": args.solver_effort or "default",
            "solver_max_tokens": args.solver_max_tokens or args.max_tokens,
            "propose_effort": args.propose_effort or "default",
        },
        "final_success": bool(result.get("final_success")),
        "rounds_used": result.get("rounds_used", len(attempts)),
        "best_quality": result.get("best_quality", 0.0),
        "elapsed_ms": round(elapsed_ms, 1),
        "attempts": attempts,
        "interrupted": bool(interrupted or result.get("stopped_early")),
        "ts": round(time.time(), 1),
    }


def process_solve_results(results, curriculum, args, attempts_f, sft_f,
                          batch_index: int, interrupted: bool = False) -> tuple[int, int]:
    """Persist complete attempt records and verified positive SFT pairs."""
    solved = 0
    exported = 0
    for item in results:
        if item is None:
            continue
        task, result, elapsed_ms = item
        success = bool(result.get("final_success"))
        curriculum.record_result(task, success)
        append_jsonl(attempts_f, attempt_record(
            task, result, elapsed_ms, args, batch_index, interrupted))
        if success:
            solved += 1
            best = next((a.get("code", "") for a in result.get("attempts", [])
                         if a.get("success")), "")
            if best:
                append_jsonl(sft_f, export_pair(task, best))
                exported += 1
    return solved, exported


def export_external_pool(task_queue_dir: str, out_path: str) -> tuple[int, int]:
    """Convert persisted AZR task files to InfiniteCurriculum's external-pool format.

    The target loader expects literal-eval strings, so every row is round-trip
    checked here; non-literal payloads are skipped rather than poisoning the
    student task supply.
    """
    rows = []
    skipped = 0
    seen_ids = set()
    for path in sorted(Path(task_queue_dir).glob("azr_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            key = data["id"]
            if key in seen_ids:
                continue
            tests = []
            for tc in data.get("test_cases", []):
                args_s = ", ".join(repr(a) for a in tc.get("args", []))
                expected_s = repr(tc.get("expected"))
                # Exact round-trip contract used by external_propose_tasks.
                ast.literal_eval(f"({args_s},)")
                ast.literal_eval(expected_s)
                tests.append({"args": args_s, "expected": expected_s})
            if len(tests) < 2 or not data.get("ref_code"):
                raise ValueError("needs at least two literal tests and ref_code")
            seen_ids.add(key)
            rows.append({
                "name": data.get("solve_name", "solve"),
                "code": data["ref_code"],
                "desc": data["description"],
                "tests": tests,
                "signature": data.get("signature", "(...)"),
                "key": key,
                "domain": data.get("domain", "algorithms"),
                "difficulty": data.get("difficulty", "easy"),
            })
        except Exception:
            skipped += 1
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return len(rows), skipped


def run_solve_mode(curriculum, player, args, stop_ctl, log_f, attempts_f, sft_f):
    key = solver_key(args)
    completed = load_completed_tasks(
        os.path.join(OUT_DIR, f"{args.run}.attempts.jsonl"), key)
    curriculum.load_queue(max_tasks=100000)
    wanted_domains = {d.strip() for d in args.domains.split(",") if d.strip()}
    pending = [t for t in curriculum._task_queue
               if t.id not in completed
               and (not wanted_domains or t.domain in wanted_domains)]
    if args.max_tasks:
        pending = pending[:args.max_tasks]
    print(f"[bsp] solve queue: pending={len(pending)} completed={len(completed)} "
          f"loaded={curriculum.queue_size()} solver={key}")

    for batch_index, start in enumerate(range(0, len(pending), args.solve_batch)):
        if stop_ctl():
            break
        batch = pending[start:start + args.solve_batch]
        t0 = time.time()
        player.epoch_tag = batch_index
        mark = len(player.stats.calls)
        results = curriculum.solve_tasks_batch(batch)
        interrupted_after_batch = stop_ctl()
        solved, exported = process_solve_results(
            results, curriculum, args, attempts_f, sft_f, batch_index,
            interrupted_after_batch)
        model_stats = player.stats.summary(since=mark)
        rec = {
            "mode": "solve",
            "batch": batch_index,
            "tasks": len(batch),
            "wall_s": round(time.time() - t0, 1),
            "solved": solved,
            "exported": exported,
            "solve_rate": round(solved / max(len(batch), 1), 3),
            "domains": sorted({t.domain for t in batch}),
            "difficulties": sorted({t.difficulty for t in batch}),
            "model": model_stats,
            "interrupted": bool(stop_ctl()),
        }
        append_jsonl(log_f, rec)
        print(f"[bsp] solve batch {batch_index}: tasks={len(batch)} "
              f"solved={solved} exported={exported} ({rec['wall_s']}s)")
        if stop_ctl():
            break


def run_epoch_mode(curriculum, player, args, stop_ctl, log_f, attempts_f, sft_f):
    domains = list(InfiniteCurriculum.DOMAINS)
    print(f"[bsp] run={args.run} mode={args.mode} "
          f"epochs={args.start_epoch}..{args.epochs - 1} "
          f"tasks/epoch={args.tasks_per_epoch}")

    for epoch in range(args.start_epoch, args.epochs):
        if stop_ctl():
            break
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
        if tasks and args.mode == "epoch" and not stop_ctl():
            results = curriculum.solve_tasks_batch(tasks)
            solved, exported = process_solve_results(
                results, curriculum, args, attempts_f, sft_f, epoch,
                stop_ctl())

        model_stats = player.stats.summary(since=mark)
        st = curriculum.stats
        reject_counts = getattr(curriculum, "last_reject_counts", {})
        attempted = n_valid + sum(reject_counts.values())
        rec = {
            "mode": args.mode,
            "epoch": epoch,
            "domain": domain,
            "wall_s": round(time.time() - t0, 1),
            "proposed_attempted": attempted,
            "proposed_valid": n_valid,
            "proposal_yield": round(n_valid / max(attempted, 1), 3),
            "solved": solved,
            "exported": exported,
            "solve_rate": round(solved / max(n_valid, 1), 3),
            "validation_rate": round(st.validation_rate, 3),
            "diversity": round(st.diversity_score, 3),
            "reject_counts": reject_counts,
            "model": model_stats,
            "interrupted": bool(stop_ctl()),
        }
        append_jsonl(log_f, rec)
        print(f"[bsp] ep{epoch} {domain}: valid={n_valid} "
              f"solved={solved} exported={exported} "
              f"tok/s={model_stats.get('mean_tok_s', 0)} "
              f"empty={model_stats.get('empty_rate', 0)} "
              f"({rec['wall_s']}s)")
        if stop_ctl():
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bsp1")
    ap.add_argument("--mode", choices=["epoch", "propose", "solve", "export-pool"], default="epoch")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--start-epoch", type=int, default=0,
                    help="first epoch index to run; --epochs is the end index")
    ap.add_argument("--tasks-per-epoch", type=int, default=8)
    ap.add_argument("--propose-batch", type=int, default=4)
    ap.add_argument("--solve-batch", type=int, default=8)
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="solve mode only; 0 means all pending tasks")
    ap.add_argument("--domains", default="",
                    help="solve mode only; optional comma-separated domain filter")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="gracefully stop after this many minutes; 0 disables")
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--propose-effort", default="medium")
    ap.add_argument("--propose-max-tokens", type=int, default=4608)
    ap.add_argument("--solver-effort", default=None,
                    help="reasoning effort for solves; use 'off' to disable thinking")
    ap.add_argument("--solver-max-tokens", type=int, default=0,
                    help="0 means use --max-tokens")
    ap.add_argument("--task-queue-dir", default=None)
    ap.add_argument("--pool-out", default=os.path.join(OUT_DIR, "bonsai_task_pool.json"),
                    help="export-pool output JSON")
    ap.add_argument("--no-manage-server", action="store_true",
                    help="do not auto-start/stop llama-server")
    ap.add_argument("--server-exe", default=DEFAULT_SERVER_EXE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--kv-bias", default=DEFAULT_KV_BIAS)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"{args.run}.jsonl")
    calls_path = os.path.join(OUT_DIR, f"{args.run}.calls.jsonl")
    sft_path = os.path.join(OUT_DIR, f"{args.run}.sft.jsonl")
    attempts_path = os.path.join(OUT_DIR, f"{args.run}.attempts.jsonl")
    stop_path = os.path.join(OUT_DIR, f"{args.run}.STOP")
    start_s = time.time()

    if args.mode == "export-pool":
        if not args.task_queue_dir:
            print("[bsp] ERROR: export-pool requires --task-queue-dir")
            sys.exit(1)
        n_rows, n_skipped = export_external_pool(args.task_queue_dir, args.pool_out)
        print(f"[bsp] exported {n_rows} external-pool tasks "
              f"({n_skipped} skipped) -> {args.pool_out}")
        return

    player = BonsaiPlayer(base_url=f"http://127.0.0.1:{args.port}",
                          max_tokens=args.max_tokens)
    player.live_log = calls_path
    player.log_content = True

    owned = None
    if not player.healthy() and not args.no_manage_server:
        server_log = os.path.join(OUT_DIR, f"{args.run}.server.log")
        print(f"[bsp] starting managed llama-server on :{args.port}")
        owned = start_owned_server(args, server_log)
        atexit.register(stop_owned_server, *owned)
        deadline = time.time() + 90
        while time.time() < deadline and not player.healthy():
            if owned[0].poll() is not None:
                break
            time.sleep(0.5)

    if not player.healthy():
        print(f"[bsp] ERROR: no Bonsai server on :{args.port} — start "
              f"llama-server first or omit --no-manage-server")
        sys.exit(1)

    curriculum = BonsaiCurriculum(
        player, device="cpu", max_gen_tokens=512,
        temperature=1.0, top_k=20, top_p=0.95,
        task_queue_dir=args.task_queue_dir,
        propose_effort=args.propose_effort,
        solver_effort=args.solver_effort,
        propose_max_tokens=args.propose_max_tokens,
        solver_max_tokens=args.solver_max_tokens or None)
    stop_ctl = StopController(stop_path, start_s, args.max_minutes)
    curriculum.stop_callback = stop_ctl

    with open(log_path, "a", encoding="utf-8") as log_f, \
            open(sft_path, "a", encoding="utf-8") as sft_f, \
            open(attempts_path, "a", encoding="utf-8") as attempts_f:
        if args.mode == "solve":
            run_solve_mode(curriculum, player, args, stop_ctl,
                           log_f, attempts_f, sft_f)
        else:
            run_epoch_mode(curriculum, player, args, stop_ctl,
                           log_f, attempts_f, sft_f)

    if stop_ctl.reason:
        print(f"[bsp] stopped early — {stop_ctl.reason}")
    print(f"[bsp] done — log {log_path} · sft {sft_path} · attempts {attempts_path}")


if __name__ == "__main__":
    main()

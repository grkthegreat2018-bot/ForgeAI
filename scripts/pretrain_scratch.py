"""Minimal scratch-pretraining loop for fast training-data-effect iteration.

Design goals (overnight R&D 2026-12-30/31, see docs/research/OVERNIGHT_2026-12-31.md):
  - sub-hour full-model training on RTX 5070: measured ceiling ~150-190k tok/s
    for the 13-23M class (EXP5) -> 12-23M x 20 tok/param fits in 22-51 min
  - optional Net2Net growth mid-run (forge/model/growth.py) — train cheap
    at small size, grow, continue (EXP6-verified lossless)
  - tok/s + MFU logging built-in (the missing instrumentation)
  - --max-time-minutes hard cap for use alongside a gaming/foreground machine

Data: flat concatenation of pre-tokenized .ids.npy shards (tok_cache format:
variable-length per-document arrays, concatenated with EOS separators), or any
directory of .ids.npy files. Random-crop contiguous windows each step.

Usage:
  venv\\Scripts\\python.exe scripts\\pretrain_scratch.py \
      --data research/data/tok_cache --steps 2000 --seq-len 1024 --batch-size 8 \
      --d-model 384 --n-layers 6 --grow-at-step 1000 --grow-depth 2 --grow-ffn 0.5 \
      --max-time-minutes 50 --save research/checkpoints/scratch_test.safetensors
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import os
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_token_stream(data_dir: str, eos: int = 65535) -> np.ndarray:
    """Load packed_stream.bin if present (single sequential file — the SMR-safe
    format), else concatenate .ids.npy shards (slow: many tiny random reads)."""
    # Explicit file path wins — EXP17 data-effect arms require distinct
    # streams; the auto-discovery below silently loaded the merged stream
    # for every arm regardless of --data (caught pre-analysis).
    dp = Path(data_dir)
    if dp.is_file() and dp.suffix == '.bin':
        a = np.fromfile(dp, dtype=np.uint32)
        print(f"token stream: {len(a) / 1e6:.1f}M tokens from {dp.name} (explicit)")
        return a.astype(np.int32)
    for name in ('packed_stream_all.bin', 'packed_stream.bin'):
        packed = Path('research/data') / name
        if packed.exists():
            a = np.fromfile(packed, dtype=np.uint32)
            print(f"token stream: {len(a) / 1e6:.1f}M tokens from {name}")
            return a.astype(np.int32)
    shards = sorted(Path(data_dir).rglob('*.ids.npy'))
    if not shards:
        raise SystemExit(f"no .ids.npy shards under {data_dir}")
    parts = []
    total = 0
    for sp in shards:
        a = np.load(sp, mmap_mode='r')
        parts.append(np.asarray(a, dtype=np.int32))
        total += len(a) + 1
    stream = np.empty(total, dtype=np.int32)
    pos = 0
    for a in parts:
        stream[pos:pos + len(a)] = a
        stream[pos + len(a)] = eos
        pos += len(a) + 1
    print(f"token stream: {total / 1e6:.1f}M tokens from {len(shards)} shards")
    return stream


class MinimalMuon(torch.optim.Optimizer):
    """Canonical Muon (Keller Jordan): Newton-Schulz orthogonalized momentum
    for 2D hidden weights; everything else should go to an aux AdamW — this
    class handles only the params it's given. Nesterov momentum, then
    orthogonalize the update via 5-step quintic Newton-Schulz in bf16."""

    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @staticmethod
    def _newton_schulz(G, steps):
        a, b, c = 3.4445, -4.7750, 2.1428
        X = G.bfloat16()
        transposed = X.size(-2) > X.size(-1)
        if transposed:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom = group['lr'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if 'buf' not in state:
                    state['buf'] = torch.zeros_like(g)
                buf = state['buf']
                buf.mul_(mom).add_(g)
                u = g.add(buf, alpha=mom)  # nesterov
                if p.dim() == 2:
                    u = self._newton_schulz(u, group['ns_steps']).to(p.dtype)
                    scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                    p.add_(u, alpha=-lr * scale)
                else:
                    p.add_(u, alpha=-lr)


class RMSMuon(MinimalMuon):
    """Muon with post-orthogonalization RMS matching (probe-validated
    2027-01-01, see docs/research/OVERNIGHT_2026-12-31.md): canonical Muon
    amplifies scale-invariant noise to full-magnitude coherent updates and
    diverges at this scale; rescaling the orthogonalized update to RMS 0.2
    before applying lr restores magnitude sensitivity. Micro-scale probe:
    final 7.00 vs adamw 7.25 vs canonical muon 8.79 on identical batches."""

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom = group['lr'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if 'buf' not in state:
                    state['buf'] = torch.zeros_like(g)
                buf = state['buf']
                buf.mul_(mom).add_(g)
                u = g.add(buf, alpha=mom)
                if p.dim() == 2:
                    u = self._newton_schulz(u, group['ns_steps']).to(p.dtype)
                    rms = u.pow(2).mean().sqrt().clamp_min(1e-12)
                    u = u * (0.2 / rms)
                    p.add_(u, alpha=-lr)
                else:
                    p.add_(u, alpha=-lr)


class _MultiOpt:
    """Optimizer facade stepping multiple inner optimizers as one."""

    def __init__(self, opts):
        self.opts = list(opts)

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad()

    def step(self):
        for o in self.opts:
            o.step()


def build_model(args):
    from forge.config import ModelConfig
    from forge.model.llm import ConfigurableResearchLLM
    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        intermediate_size=args.intermediate_size or int(8 * args.d_model / 3),
        attn_type="gqa",
        attn_bias=False,
        ffn_type="swiglu",
        norm_type="rmsnorm",
        rope_base=1_000_000.0,
        max_seq_len=args.seq_len,
        use_qk_norm=True,
    )
    model = ConfigurableResearchLLM(cfg)
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='research/data/tok_cache')
    ap.add_argument('--vocab-size', type=int, default=65536)
    ap.add_argument('--d-model', type=int, default=384)
    ap.add_argument('--n-layers', type=int, default=6)
    ap.add_argument('--n-heads', type=int, default=6)
    ap.add_argument('--n-kv-heads', type=int, default=2)
    ap.add_argument('--intermediate-size', type=int, default=0)
    ap.add_argument('--seq-len', type=int, default=1024)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--optimizer', default='adamw', choices=['adamw', 'muon', 'rmsmuon'])
    ap.add_argument('--grow-at-step', type=int, default=0, help='0 = no growth')
    ap.add_argument('--grow-depth', type=int, default=0)
    ap.add_argument('--grow-ffn', type=float, default=0.0)
    ap.add_argument('--max-time-minutes', type=float, default=0, help='hard cap, 0=off')
    ap.add_argument('--ce-mode', default='chunked', choices=['fp32', 'bf16', 'chunked'])
    ap.add_argument('--ce-chunk', type=int, default=512)
    ap.add_argument('--sc-ortho', type=float, default=0.0,
                    help='SC-Orthogonal penalty weight (0=off, try 0.01)')
    ap.add_argument('--lr-schedule', action='store_true',
                    help='enable WSD warmup-stable-decay schedule')
    ap.add_argument('--save', default='')
    ap.add_argument('--holdout-tail', type=int, default=0,
                    help='reserve this many tail tokens from sampling (clean eval)')
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ckpt-every', type=int, default=0,
                    help='rolling checkpoint every N steps to <save>.ckpt (0=off)')
    ap.add_argument('--resume', action='store_true',
                    help='resume from <save>.ckpt if present (weights+optimizer+step)')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = 'cuda'
    t_start = time.time()

    stream = load_token_stream(args.data)
    # Keep the stream in pinned CPU memory as int32 and copy per-batch —
    # 382M tokens as GPU int64 costs 3GB VRAM for zero benefit; per-step
    # batch transfer is ~64KB over 51GB/s pinned PCIe (microseconds).
    stream_cpu = torch.from_numpy(stream.astype(np.int32)).pin_memory()
    n = stream_cpu.numel()
    max_start = n - args.seq_len - 2 - args.holdout_tail
    if max_start <= 0:
        raise SystemExit(f"token stream too small ({n}) for seq_len {args.seq_len}")

    model, cfg = build_model(args)
    model = model.to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model: {nparams / 1e6:.1f}M params, vocab {args.vocab_size}")

    def make_opt(m):
        if args.optimizer in ('muon', 'rmsmuon'):
            # canonical split: muon for 2D block weights, adamw for embed/head/norm
            muon_params, adam_params = [], []
            for name, p in m.named_parameters():
                if p.dim() == 2 and 'embed' not in name and 'head' not in name:
                    muon_params.append(p)
                else:
                    adam_params.append(p)
            print(f"muon split: {len(muon_params)} muon / {len(adam_params)} adamw params")
            muon_cls = RMSMuon if args.optimizer == 'rmsmuon' else MinimalMuon
            opts = [muon_cls(muon_params, lr=args.lr * 6.0),
                    torch.optim.AdamW(adam_params, lr=args.lr, betas=(0.9, 0.95), fused=True)]
            return _MultiOpt(opts)
        return torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), fused=True)

    opt = make_opt(model)

    # --- crash-resume: restore weights/optimizer/step from rolling ckpt ---
    ckpt_path = (args.save + '.ckpt') if args.save else ''
    start_step = 0
    resume_state = None
    if args.resume and ckpt_path and os.path.exists(ckpt_path):
        resume_state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        start_step = int(resume_state.get('step', 0))
        # reproduce architecture deterministically: if the ckpt was taken
        # post-growth, apply the same growth events BEFORE loading weights
        if (args.grow_at_step and start_step >= args.grow_at_step
                and len(model.blocks) < resume_state.get('n_layers', len(model.blocks))):
            from forge.model.growth import grow_model_depth, grow_model_ffn
            if args.grow_depth:
                grow_model_depth(model, args.grow_depth)
            if args.grow_ffn > 0:
                grow_model_ffn(model, args.grow_ffn)
            model = model.to(dev)
            opt = make_opt(model)
        model.load_state_dict(resume_state['model'], strict=False)
        try:
            opts = opt.opts if isinstance(opt, _MultiOpt) else [opt]
            for o, osd in zip(opts, resume_state.get('opt', [])):
                o.load_state_dict(osd)
        except Exception as e:
            print(f'[resume] optimizer state not restored ({e}); momentum reset')
        print(f"[resume] from step {start_step}, loss {resume_state.get('loss', 0):.3f}")

    sco = None
    if args.sc_ortho > 0:
        from forge.training.sc_orthogonal import SCOrthogonalHook
        sco = SCOrthogonalHook(model, weight=args.sc_ortho)
        print(f"sc-orthogonal penalty on, weight {args.sc_ortho}")
    model.train()

    # WSD (warmup-stable-decay / trapezoidal) schedule: warmup first 3%,
    # stable, linear decay to 10% over final 20% of steps. Constant LR
    # plateaus early and masks differences between experiment arms.
    def lr_mult(step):
        warm = max(1, int(args.steps * 0.03))
        decay_start = int(args.steps * 0.8)
        if step < warm:
            return step / warm
        if step < decay_start or not args.lr_schedule:
            return 1.0
        frac = (step - decay_start) / max(1, args.steps - decay_start)
        return 1.0 - 0.9 * frac

    def set_lr(mult):
        opts = opt.opts if isinstance(opt, _MultiOpt) else [opt]
        for o in opts:
            for g in o.param_groups:
                if 'base_lr' not in g:
                    g['base_lr'] = g['lr']
                g['lr'] = g['base_lr'] * mult

    def sample_batch(bs):
        starts = torch.randint(0, max_start, (bs,))
        offs = torch.arange(args.seq_len + 1)
        idx = starts.unsqueeze(1) + offs.unsqueeze(0)
        seq = stream_cpu[idx].long().to(dev, non_blocking=True)
        return seq[:, :-1], seq[:, 1:]

    grown = bool(start_step and args.grow_at_step and start_step >= args.grow_at_step)
    tok_since_log, t_log = 0, time.time()
    losses = []
    tokens_total = int(resume_state.get('tokens_total', 0)) if resume_state else 0
    step = start_step
    while step < args.steps:
        step += 1
        if args.lr_schedule:
            set_lr(lr_mult(step))
        if args.grow_at_step and step == args.grow_at_step and not grown:
            from forge.model.growth import grow_model_depth, grow_model_ffn
            if args.grow_depth:
                positions = grow_model_depth(model, args.grow_depth)
                print(f"[growth] inserted identity blocks at {positions}")
            if args.grow_ffn > 0:
                grow_model_ffn(model, args.grow_ffn)
                print(f"[growth] ffn width +{args.grow_ffn * 100:.0f}%")
            cfg.n_layers = len(model.blocks)
            nparams_new = sum(p.numel() for p in model.parameters())
            print(f"[growth] params {nparams / 1e6:.1f}M -> {nparams_new / 1e6:.1f}M")
            # Optimizer-state carry: growth creates NEW param objects (inserted
            # blocks / replaced linears). Surviving params keep their momentum
            # if we register only the unknown params instead of recreating the
            # optimizer. EXP11's fresh-optimizer reset cost visible in the
            # step-500 loss bump — this is the fix.
            def register_new(optimizer, params):
                known = {id(p) for g in optimizer.param_groups for p in g['params']}
                fresh = [p for p in params if id(p) not in known]
                if fresh:
                    optimizer.add_param_group({'params': fresh})
                return len(fresh)
            if isinstance(opt, _MultiOpt) and len(opt.opts) == 2:
                # muon split: route 2D non-embed/head to muon, rest to adamw
                muo, ado = opt.opts
                known = {id(p) for o in opt.opts for g in o.param_groups for p in g['params']}
                fresh = [p for p in model.parameters() if id(p) not in known]
                fm = [p for p in fresh if p.dim() == 2]
                fa = [p for p in fresh if p.dim() != 2]
                if fm:
                    muo.add_param_group({'params': fm})
                if fa:
                    ado.add_param_group({'params': fa})
                print(f"[growth] carried optimizer state; registered {len(fresh)} new params")
            elif hasattr(opt, 'add_param_group'):
                nreg = register_new(opt, list(model.parameters()))
                print(f"[growth] carried optimizer state; registered {nreg} new params")
            else:
                opt = make_opt(model)
                print("[growth] optimizer recreated (no add_param_group support)")
            grown = True

        xb, yb = sample_batch(args.batch_size)
        opt.zero_grad()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if args.ce_mode == 'chunked':
                # skip the in-model head matmul entirely; compute CE from
                # post-norm hidden states with backward recompute — logits
                # never materialize (measured: 655KB/token fp32 inside torch
                # CE even for bf16 inputs, the binding memory constraint).
                model._skip_head = True
                out = model(xb, return_hidden=True)
                hidden = out[2]
                from forge.training.chunked_ce import chunked_cross_entropy
                loss = chunked_cross_entropy(
                    hidden.reshape(-1, hidden.shape[-1]), model.head.weight,
                    yb.reshape(-1), chunk=args.ce_chunk)
            else:
                out = model(xb)
                logits = out[0] if isinstance(out, tuple) else out
                if args.ce_mode == 'fp32':
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]).float(), yb.reshape(-1))
                else:
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        if sco is not None:
            loss = loss + sco.penalty()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if sco is not None:
            sco.clear()
        tokens_total += args.batch_size * args.seq_len
        tok_since_log += args.batch_size * args.seq_len

        # rolling crash-checkpoint: weights + optimizer + progress, atomic replace
        if args.ckpt_every and ckpt_path and step % args.ckpt_every == 0:
            try:
                opts = opt.opts if isinstance(opt, _MultiOpt) else [opt]
                payload = {
                    'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'opt': [o.state_dict() for o in opts],
                    'step': step, 'tokens_total': tokens_total,
                    'loss': sum(losses[-50:]) / max(1, len(losses[-50:])),
                    'n_layers': len(model.blocks),
                }
                tmp = ckpt_path + '.tmp'
                torch.save(payload, tmp)
                os.replace(tmp, ckpt_path)
            except Exception as e:
                print(f'[ckpt] save failed ({e}) — training continues')

        if step % args.log_every == 0:
            dt = time.time() - t_log
            tps = tok_since_log / dt
            mfu = 6 * sum(p.numel() for p in model.parameters()) * (tok_since_log / dt) / dt / 69e12 * dt
            mfu = 6 * sum(p.numel() for p in model.parameters()) * tps / 69e12
            elapsed = time.time() - t_start
            print(f"step {step}/{args.steps} loss {sum(losses[-args.log_every:]) / len(losses[-args.log_every:]):.3f} "
                  f"tok/s {tps:.0f} mfu {mfu:.2f} vram {torch.cuda.memory_allocated() / 2**30:.1f}GB "
                  f"elapsed {elapsed / 60:.1f}min", flush=True)
            tok_since_log, t_log = 0, time.time()

        if args.max_time_minutes and (time.time() - t_start) > args.max_time_minutes * 60:
            print(f"[time-cap] hit {args.max_time_minutes}min at step {step}")
            break

    final = sum(losses[-50:]) / min(len(losses), 50)
    total_min = (time.time() - t_start) / 60
    summary = {
        'steps': step, 'final_loss': round(final, 3),
        'tokens_seen_m': round(tokens_total / 1e6, 1),
        'minutes': round(total_min, 1),
        'avg_tok_s': round(tokens_total / (time.time() - t_start)),
        'params_m': round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        'grown': grown,
    }
    print('PRETRAIN_SUMMARY ' + json.dumps(summary))
    if args.save:
        from safetensors.torch import save_file
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, args.save)
        # stash config next to weights for later loading
        import dataclasses
        meta = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else {}
        Path(str(args.save) + '.config.json').write_text(json.dumps(meta, default=str))
        print(f"saved {args.save}")


if __name__ == '__main__':
    main()

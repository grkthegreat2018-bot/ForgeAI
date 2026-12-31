"""Chunked cross-entropy with backward recompute — kills the fp32 logits whale.

Measured problem (RTX 5070, overnight R&D 2026-12-31, probe_memory_truth):
torch cross_entropy materializes fp32 log_softmax internally even for bf16
inputs: cost is ~10 bytes/position/vocab. At vocab 65536 that's 655KB per
token position — bs8/seq1024 peaks 7.4GB and bs16/1024 hits 14.6GB, over
the WDDM paging cliff. Memory, not compute, caps tokens/step for
large-vocab small models.

This implementation computes the loss in position-chunks during forward,
saving only hidden states + head weight + targets (logits never persisted).
Backward recomputes logits chunk-by-chunk — mathematically identical
gradients, peak memory one chunk instead of the full sequence.

Cost: logits computed twice (once forward, once backward) — the head matmul
is a large fraction of small-model FLOPs, so per-step time grows somewhat,
while the unlocked batch size typically nets much more throughput. Validated
against naive CE in tests/unit/test_chunked_ce.py.

Usage:
    loss = chunked_cross_entropy(hidden2d, head_weight, targets, chunk=512)
where hidden2d is (N, d_model) flat positions, weight is (vocab, d_model),
targets is (N,) int64. Mean reduction over positions.
"""
from __future__ import annotations

import torch


class _ChunkedCE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk):
        N, d = hidden.shape
        device = hidden.device
        total = torch.zeros((), device=device, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                logits = torch.matmul(hidden[s:e], weight.t()).float()
                logp = torch.log_softmax(logits, dim=-1)
                total -= logp.gather(1, targets[s:e].unsqueeze(1)).sum()
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk = chunk
        ctx.N = N
        return (total / N).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets = ctx.saved_tensors
        chunk, N = ctx.chunk, ctx.N
        grad_hidden = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
        grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        weight32 = weight.float()  # one conversion, reused across chunks
        scale = grad_out.float() / N
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            h = hidden[s:e].float()
            logits = torch.matmul(h, weight32.t())
            probs = torch.softmax(logits, dim=-1)
            # probs -> probs - onehot(targets): grad of CE wrt logits
            neg = torch.full((e - s, 1), -1.0, dtype=probs.dtype, device=probs.device)
            probs.scatter_add_(1, targets[s:e].unsqueeze(1), neg)
            grad_logits = probs * scale
            grad_hidden[s:e] = torch.matmul(grad_logits, weight32)
            grad_weight += torch.matmul(grad_logits.t(), h)
        return grad_hidden.to(hidden.dtype), grad_weight.to(weight.dtype), None, None


def chunked_cross_entropy(hidden2d: torch.Tensor, weight: torch.Tensor,
                          targets: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Mean cross-entropy over N flat positions, memory-bounded.

    hidden2d: (N, d_model) final hidden states (pre-LM-head), any dtype.
    weight:   (vocab, d_model) LM head weight (tied embedding is fine —
              autograd accumulates into the shared parameter correctly).
    targets:  (N,) int64 class indices.
    chunk:    positions per chunk (memory = chunk x vocab x 4 bytes x ~2).
    """
    return _ChunkedCE.apply(hidden2d, weight, targets, chunk)

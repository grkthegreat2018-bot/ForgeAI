"""SC-Orthogonal training — state/constraint subspace regularization.

From Arcade-3B (March 2026): split the final hidden representation into a
"State" half (what information is stored) and a "Constraint" half (how it
should be retrieved), and penalize cross-subspace correlation so the two
halves carry independent information. No architectural changes — just an
added loss term on the hidden states feeding the LM head.

Claimed benefit: improved generalization at zero parameter cost. Cost per
step: one small covariance matrix multiply (d/2 x d/2 on the batch) —
negligible vs the LM head matmul.

Usage:
    penalty = sc_orthogonality_loss(hidden, weight=0.01)
    loss = task_loss + penalty

`hidden` is the pre-LM-head hidden state, shape (batch, seq, d_model) or
(batch, d_model). The penalty is scale-invariant in expectation because it
uses normalized cross-correlation, not raw covariance.
"""
from __future__ import annotations

import torch


def sc_orthogonality_loss(hidden: torch.Tensor, weight: float = 0.01) -> torch.Tensor:
    """Normalized cross-subspace correlation penalty.

    Splits channels into halves S and C, z-scores each channel across the
    batch*seq positions, and returns weight * mean(|corr(S_i, C_j)|^2).
    Zero when the subspaces are linearly independent; bounded in [0, weight].
    """
    if hidden.dim() == 3:
        h = hidden.reshape(-1, hidden.shape[-1])
    elif hidden.dim() == 2:
        h = hidden
    else:
        raise ValueError(f"hidden must be (..., d_model), got {hidden.shape}")
    d = h.shape[-1]
    half = d // 2
    s = h[:, :half].float()
    c = h[:, half:2 * half].float()
    # z-score per channel (guard zero-variance channels)
    s = s - s.mean(dim=0, keepdim=True)
    c = c - c.mean(dim=0, keepdim=True)
    s_std = s.norm(dim=0, keepdim=True).clamp_min(1e-6)
    c_std = c.norm(dim=0, keepdim=True).clamp_min(1e-6)
    # cross-correlation matrix (half x half), normalized to [-1, 1]
    corr = (s.T @ c) / (s_std.T @ c_std)
    return weight * (corr ** 2).mean()


class SCOrthogonalHook:
    """Forward pre-hook style helper: captures the LM head input and returns
    the penalty term. Attach once per training loop:

        sco = SCOrthogonalHook(model, weight=0.01)
        ...inside step...
        loss = task_loss + sco.penalty()   # reads most recent captured input
        sco.clear()                        # after backward, before next step

    Implementation note: rather than a real hook (which complicates compile),
    the training loop passes hidden states directly when available — this
    class is for models whose forward doesn't expose them.
    """

    def __init__(self, model: torch.nn.Module, weight: float = 0.01):
        self.weight = weight
        self._captured: torch.Tensor | None = None
        head = getattr(model, 'head', None) or getattr(model, 'lm_head', None)
        if head is None:
            raise ValueError("model has no .head/.lm_head to hook")
        head.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        x = args[0] if args else None
        if torch.is_tensor(x):
            self._captured = x

    def penalty(self) -> torch.Tensor:
        if self._captured is None:
            raise RuntimeError("no hidden state captured — run forward first")
        return sc_orthogonality_loss(self._captured, self.weight)

    def clear(self):
        self._captured = None

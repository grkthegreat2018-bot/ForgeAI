"""Net2Net-style function-preserving model growth.

Implements exact growth operations for ForgeLM-style pre-norm residual
transformers (ModularBlock: x + attn(ln1(x)) + ffn(ln2(x))):

- ``insert_identity_block`` / depth growth: new blocks with zeroed output
  projections contribute exactly zero to the residual stream — bit-exact
  function preservation at insertion (Net2DeeperNet-style).
- ``grow_ffn_width``: Net2WiderNet on SwiGLUFFN — duplicate hidden neurons
  in w_gate/w_up rows, and split the corresponding w_down input columns
  in half. Contribution w·a becomes (w/2)·a + (w/2)·a — bit-exact in
  fp32, near-exact in bf16 (rounding only).

Deliberately NOT implemented (documented constraints):
- d_model width growth: touches every residual-stream consumer including
  the embedding and all norm weights — messy exactness, poor ROI. Design
  growth schedules around a fixed d_model chosen up front.
- attention head duplication: RoPE makes duplicated heads non-independent;
  exactness holds only for output-scaled identical copies which add no
  capacity diversity. Use depth+FFN growth instead.

Bit-exactness is verified by tests in tests/unit/test_growth.py comparing
pre/post-growth logits on identical inputs.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


def zero_block_outputs(block: nn.Module) -> list[str]:
    """Zero the output projections of a ModularBlock so it contributes
    exactly zero to the residual stream. Returns list of zeroed param names
    for logging."""
    zeroed = []
    attn = getattr(block, 'attn', None)
    if attn is not None:
        for name in ('o_proj', 'out_proj', 'wo', 'output_proj'):
            proj = getattr(attn, name, None)
            if proj is not None and hasattr(proj, 'weight'):
                proj.weight.data.zero_()
                zeroed.append(f'attn.{name}')
                break
        # conv/mamba blocks: zero output projection if present
        if not zeroed:
            for name, mod in attn.named_children():
                if isinstance(mod, nn.Linear) and 'out' in name:
                    mod.weight.data.zero_()
                    zeroed.append(f'attn.{name}')
    ffn = getattr(block, 'ffn', None) or getattr(block, 'mlp', None)
    if ffn is not None:
        for name in ('w_down', 'down_proj', 'o_proj', 'out_proj'):
            proj = getattr(ffn, name, None)
            if proj is not None and hasattr(proj, 'weight'):
                proj.weight.data.zero_()
                zeroed.append(f'ffn.{name}')
                break
    return zeroed


def clone_zero_block(block: nn.Module) -> nn.Module:
    """Deep-copy a block and zero its output projections — the clone is an
    exact identity in the residual stream but has full nonzero internal
    weights (ln scales, attention qkv, ffn gate/up), so gradients flow
    into it immediately and it can specialize from step one."""
    clone = copy.deepcopy(block)
    zero_block_outputs(clone)
    return clone


def insert_identity_blocks(model: nn.Module, positions: list[int]) -> list[int]:
    """Insert cloned identity blocks into model.blocks at the given positions
    (positions refer to the ORIGINAL indexing; insertions happen in ascending
    order so earlier insertions shift later positions — pass positions in
    ascending order and they are adjusted automatically).

    Returns the actual insertion indices used (in final indexing).
    """
    blocks = model.blocks
    inserted = []
    for offset, pos in enumerate(sorted(positions)):
        src_idx = min(pos, len(blocks) - 1)
        clone = clone_zero_block(blocks[src_idx])
        clone.layer_idx = len(blocks)  # re-indexed below
        insert_at = min(pos + 1 + offset, len(blocks))
        blocks.insert(insert_at, clone)
        inserted.append(insert_at)
    # re-index layer_idx across all blocks
    for i, b in enumerate(blocks):
        if hasattr(b, 'layer_idx'):
            b.layer_idx = i
    return inserted


def grow_ffn_width(ffn: nn.Module, n_new: int) -> None:
    """Net2WiderNet-exact FFN width growth for SwiGLUFFN-style modules
    (w_gate/w_up: hidden x d, w_down: d x hidden — plus optional biases).

    Duplicates the FIRST n_new hidden neurons: rows of w_gate/w_up are
    copied, and the corresponding input columns of w_down are duplicated
    at HALF magnitude (both the original and the copy), preserving the
    exact input-output function in fp32.

    Note: duplicating the first n neurons rather than random ones is fine
    because the function is preserved either way; post-growth training
    breaks the symmetry.
    """
    wg, wu, wd = ffn.w_gate, ffn.w_up, ffn.w_down
    hidden_old = wg.weight.shape[0]
    assert 0 < n_new <= hidden_old, f"n_new={n_new} must be in (0, {hidden_old}]"
    dev, dt = wg.weight.device, wg.weight.dtype

    new_gate = nn.Linear(wg.in_features, hidden_old + n_new, bias=wg.bias is not None)
    new_up = nn.Linear(wu.in_features, hidden_old + n_new, bias=wu.bias is not None)
    new_down = nn.Linear(hidden_old + n_new, wd.out_features, bias=wd.bias is not None)
    new_gate = new_gate.to(device=dev, dtype=dt)
    new_up = new_up.to(device=dev, dtype=dt)
    new_down = new_down.to(device=dev, dtype=dt)

    with torch.no_grad():
        # gate/up: copy all rows, duplicate first n_new rows
        new_gate.weight[:hidden_old] = wg.weight
        new_gate.weight[hidden_old:] = wg.weight[:n_new]
        new_up.weight[:hidden_old] = wu.weight
        new_up.weight[hidden_old:] = wu.weight[:n_new]
        if wg.bias is not None:
            new_gate.bias[:hidden_old] = wg.bias
            new_gate.bias[hidden_old:] = wg.bias[:n_new]
        if wu.bias is not None:
            new_up.bias[:hidden_old] = wu.bias
            new_up.bias[hidden_old:] = wu.bias[:n_new]
        # down: halve the columns of duplicated neurons (originals AND copies)
        wd_w = wd.weight.clone()
        wd_w[:, :n_new] = wd_w[:, :n_new] * 0.5
        new_down.weight[:, :hidden_old] = wd_w
        new_down.weight[:, hidden_old:] = wd_w[:, :n_new]
        if wd.bias is not None:
            new_down.bias.copy_(wd.bias)

    ffn.w_gate = new_gate
    ffn.w_up = new_up
    ffn.w_down = new_down


def grow_model_depth(model: nn.Module, n_new_layers: int) -> list[int]:
    """Insert n_new_layers identity blocks evenly spaced through the model.
    Returns insertion positions."""
    n = len(model.blocks)
    positions = sorted(set(round(i * (n - 1) / max(n_new_layers, 1)) for i in range(n_new_layers)))
    result = insert_identity_blocks(model, positions)
    # ConfigurableResearchLLM caches per-layer device placement on first
    # forward — the cache is sized to the pre-growth layer count and must be
    # invalidated so it rebuilds for the new depth.
    for attr in ('_block_devices', '_embed_device', '_ln_f_device'):
        if getattr(model, attr, None) is not None:
            setattr(model, attr, None)
    return result


def grow_model_ffn(model: nn.Module, frac: float = 0.5) -> None:
    """Grow every attention-type block's FFN width by frac (n_new = frac * hidden)."""
    for block in model.blocks:
        ffn = getattr(block, 'ffn', None) or getattr(block, 'mlp', None)
        if ffn is not None and all(hasattr(ffn, n) for n in ('w_gate', 'w_up', 'w_down')):
            hidden = ffn.w_gate.weight.shape[0]
            grow_ffn_width(ffn, max(1, int(hidden * frac)))

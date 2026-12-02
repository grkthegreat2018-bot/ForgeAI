"""Canonical proposer-base resolution for evolution and RSI training.

The RSI hone trains Forge-format LoRA adapters and expects the runtime
proposer to hot-swap them on a ForgeEngine checkpoint. Raw HF models can
be useful generators when passed explicitly, but the transformers fallback
has no Forge LoRA hot-swap surface; selecting one as the silent default
makes training and deployment diverge. The canonical default is therefore
the existing LFM3 Forge checkpoint, never the raw cached Qwen model.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN_CODER_3B_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
LFM3_PROPOSER_DIRS = ("lfm3_1p7b_cc_fq", "lfm3_1p7b_cc")


def qwen_coder_cached(repo_id: str = QWEN_CODER_3B_ID) -> bool:
    """True when the HF snapshot is already local (never downloads)."""
    try:
        from forge.exp.harness import snap_dir
        snap_dir(repo_id)
        return True
    except Exception:
        return False


def canonical_lfm3_proposer_base(root: str | Path | None = None) -> str | None:
    """First local LFM3 Forge checkpoint, in deployable preference order."""
    repo = Path(root) if root is not None else REPO_ROOT
    for name in LFM3_PROPOSER_DIRS:
        p = repo / "research" / "checkpoints" / name
        if (p / "forge_convert.json").is_file():
            return str(p)
    return None


def resolve_proposer_base(explicit: str | Path | None = None,
                          root: str | Path | None = None) -> str:
    """Resolve the one base shared by runtime proposing and LoRA training.

    An explicit model/checkpoint is honored verbatim. Without one, only the
    canonical Forge LFM3 checkpoint is eligible: it is the artifact whose
    key layout the LoRA trainer uses and whose engine can hot-swap the
    resulting adapters. A cached raw HF Qwen is deliberately not a fallback;
    using it for generation while training LFM3 adapters (or vice versa) is
    a silent placebo. If no canonical checkpoint exists, fail loudly.
    """
    if explicit:
        return str(explicit)
    base = canonical_lfm3_proposer_base(root)
    if base is not None:
        return base
    if qwen_coder_cached():
        detail = (f"{QWEN_CODER_3B_ID} is cached, but raw HF Qwen is not "
                  "LoRA-hot-swappable on the HF generation branch")
    else:
        detail = f"{QWEN_CODER_3B_ID} is not cached either"
    raise FileNotFoundError(
        "no LoRA-capable canonical proposer checkpoint found: expected "
        "research/checkpoints/lfm3_1p7b_cc_fq or lfm3_1p7b_cc with "
        f"forge_convert.json ({detail}). Pass --model/--base only for a "
        "ported Forge checkpoint, or convert the LFM3 proposer first.")

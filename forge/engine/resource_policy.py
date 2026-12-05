"""Resource-aware serving policy ported from openset-llm's serve mode.

OpenSet runs CPU-resident models, so its memory guard uses system RAM.
ForgeEngine usually runs CUDA-resident models, so the binding resource is the
smaller of total VRAM (when CUDA is active) and system RAM.  The policy is
conservative and explicit: it is only applied when ``use_resource_policy`` is
set, reports its effective decision, and can be overridden for speculation
with ``FORGE_SPEC_FORCE=1``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

_SPECULATIVE_DECODINGS = {
    "speculative", "external_draft_speculative", "ngram_speculative",
    "medusa", "dspark", "eagle3", "mtp_selfspec",
    "self_speculative_sparse", "specbound", "suffix_draft", "uno",
}


def system_ram_gb() -> float:
    """Total system RAM in GiB, best-effort without a psutil dependency."""
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    return 32.0


def binding_memory_gb(device) -> tuple[float, str]:
    """Memory resource that constrains resident weights+KV."""
    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        return total, "vram"
    return system_ram_gb(), "ram"


def spec_context_threshold(kv_cache: str, kv_bits: int | None = None) -> int:
    """OpenSet low-memory speculation thresholds mapped onto Forge KV names."""
    name = (kv_cache or "standard").lower()
    if name in ("kv6",):
        return 12288
    if name in ("kv5", "kv4", "int4", "snapkv_4bit", "hadamard_int4"):
        return 16384
    if name in ("kv8", "int8") or kv_bits == 8:
        return 8192
    # Quantizing bookkeeping strategies are conservative here: unless the
    # caller explicitly chooses one of the bit-packed names above, treat the
    # live decode state as full-precision because most Forge strategies are
    # bookkeeping-only (AUDIT A2).
    return 4096


@dataclass(frozen=True)
class ResourcePolicy:
    memory_gb: float
    memory_kind: str
    low_memory: bool
    context_tokens: int
    spec_threshold: int
    speculation_allowed: bool
    spec_depth: int
    requested_decoding: str
    effective_decoding: str
    forced: bool
    reason: str

    def to_dict(self) -> dict:
        return {
            "memory_gb": round(self.memory_gb, 2),
            "memory_kind": self.memory_kind,
            "low_memory": self.low_memory,
            "context_tokens": self.context_tokens,
            "spec_threshold": self.spec_threshold,
            "speculation_allowed": self.speculation_allowed,
            "spec_depth": self.spec_depth,
            "requested_decoding": self.requested_decoding,
            "effective_decoding": self.effective_decoding,
            "forced": self.forced,
            "reason": self.reason,
        }


def evaluate_resource_policy(*, device, kv_cache: str, decoding: str,
                             context_tokens: int | None,
                             kv_bits: int | None = None) -> ResourcePolicy:
    """Evaluate OpenSet's memory/context speculation policy for Forge."""
    mem_gb, kind = binding_memory_gb(device)
    # OpenSet uses a 12GB machine boundary.  On CUDA the same boundary is a
    # useful first approximation for the RTX 5070/12GB target; CPU-only
    # machines use RAM directly.
    low = mem_gb <= 12.5
    ctx = int(context_tokens or 4096)
    threshold = spec_context_threshold(kv_cache, kv_bits)
    requested = decoding or "standard"
    speculative = requested in _SPECULATIVE_DECODINGS
    forced = os.environ.get("FORGE_SPEC_FORCE", "0") == "1"
    depth = 3 if low else 5
    allowed = True
    reason = "high-memory policy: speculation unrestricted"
    if low:
        reason = (f"low-{kind} policy ({mem_gb:.1f}GiB): threshold "
                  f"{threshold} tokens")
        if speculative and ctx > threshold and not forced:
            allowed = False
            reason += f"; context {ctx} exceeds threshold"
    if forced:
        reason += "; FORGE_SPEC_FORCE=1"
    effective = requested
    if speculative and not allowed:
        effective = "standard"
    return ResourcePolicy(
        memory_gb=mem_gb, memory_kind=kind, low_memory=low,
        context_tokens=ctx, spec_threshold=threshold,
        speculation_allowed=allowed, spec_depth=depth,
        requested_decoding=requested, effective_decoding=effective,
        forced=forced, reason=reason,
    )

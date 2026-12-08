"""Archived-model tests — excluded from default collection.

These modules exercise retired base models (ForgeLM V2 Jamba-3B, archived
2026-12-08). They load multi-GB checkpoints on CPU — the V2 forward test
builds the full 3B model in fp32 next to a 6 GB state dict and crashed the
full unit run with a Windows access violation under memory pressure.
Active models are granite / spark / lfm3, with Qwen2.5-0.5B as the minimal
working model for tests (see AGENTS.md "Active Models").

Opt in explicitly: ``FORGE_RUN_ARCHIVED=1 pytest tests/archive``.
"""

import os

collect_ignore_glob = [] if os.environ.get("FORGE_RUN_ARCHIVED") == "1" else ["test_*.py"]

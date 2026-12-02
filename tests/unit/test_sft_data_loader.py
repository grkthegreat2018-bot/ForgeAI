"""Tests for SFT data loader silent-corruption fix (critique F13).

Validates that ``load_examples``:
  - logs per-row errors with file path, line number, and exception class
  - tracks skips by error class in the summary
  - raises on the first malformed row when ``strict_data=True``
  - still loads valid rows alongside bad ones when ``strict_data=False``
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from forge.training.runners.sft_train import (
    _apply_reward_weights,
    collate_batch,
    load_examples,
)


@pytest.fixture
def jsonl_file(tmp_path):
    """Write a JSONL file with the given lines and return its path."""

    def _write(lines: list[str]) -> str:
        p = tmp_path / "data.jsonl"
        p.write_text("\n".join(lines), encoding="utf-8")
        return str(p)

    return _write


class TestLoadExamplesLogging:
    """Per-row error logging (F13)."""

    def test_valid_rows_loaded(self, jsonl_file):
        lines = [
            json.dumps({"prompt": "hello", "response": "world"}),
            json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
        ]
        path = jsonl_file(lines)
        examples = load_examples([path])
        assert len(examples) == 2

    def test_rft_variants_survive_dedup(self, jsonl_file):
        """RFT k-sample design: distinct responses to one prompt must all
        load; only exact prompt+response duplicates dedup (spark sft3 lost
        259->50 proposer rows to the old prompt-only key)."""
        lines = [
            json.dumps({"prompt": "solve X", "response": "answer A"}),
            json.dumps({"prompt": "solve X", "response": "answer B"}),
            json.dumps({"prompt": "solve X", "response": "answer A"}),
            json.dumps({"prompt": "solve Y", "response": "answer A"}),
        ]
        path = jsonl_file(lines)
        examples = load_examples([path])
        assert len(examples) == 3
        assert [e["response"] for e in examples] == [
            "answer A", "answer B", "answer A"]

    def test_bad_json_logged_not_silent(self, jsonl_file, caplog):
        """A malformed JSON line should be logged at WARNING, not silently skipped."""
        lines = [
            json.dumps({"prompt": "good", "response": "row"}),
            "this is not json {{{",
            json.dumps({"prompt": "another", "response": "good"}),
        ]
        path = jsonl_file(lines)
        with caplog.at_level(logging.WARNING, logger="forge.training.runners.sft_train"):
            examples = load_examples([path])
        # Two valid rows loaded
        assert len(examples) == 2
        # The bad line should appear in the logs
        assert any("JSON parse error" in rec.message for rec in caplog.records)
        # Line number should be in the log
        assert any(":2" in rec.message or "line 2" in rec.message.lower() for rec in caplog.records)

    def test_schema_mismatch_logged(self, jsonl_file, caplog):
        """A row missing both 'messages' and 'prompt' should be logged."""
        lines = [
            json.dumps({"prompt": "good", "response": "row"}),
            json.dumps({"unrelated": "data"}),
        ]
        path = jsonl_file(lines)
        with caplog.at_level(logging.WARNING, logger="forge.training.runners.sft_train"):
            examples = load_examples([path])
        assert len(examples) == 1
        assert any("Schema mismatch" in rec.message for rec in caplog.records)

    def test_skip_summary_by_class(self, jsonl_file, caplog):
        """The per-file summary should break down skips by error class."""
        lines = [
            "not json 1",
            "not json 2",
            json.dumps({"prompt": "good", "response": "row"}),
        ]
        path = jsonl_file(lines)
        with caplog.at_level(logging.WARNING, logger="forge.training.runners.sft_train"):
            load_examples([path])
        # Summary should mention JSONDecodeError count
        assert any("JSONDecodeError=2" in rec.message for rec in caplog.records)


class TestStrictData:
    """--strict-data flag behavior (F13)."""

    def test_strict_raises_on_bad_json(self, jsonl_file):
        lines = [
            json.dumps({"prompt": "good", "response": "row"}),
            "not json at all",
        ]
        path = jsonl_file(lines)
        with pytest.raises(json.JSONDecodeError):
            load_examples([path], strict_data=True)

    def test_strict_raises_on_schema_mismatch(self, jsonl_file):
        lines = [
            json.dumps({"prompt": "good", "response": "row"}),
            json.dumps({"unrelated": "data"}),
        ]
        path = jsonl_file(lines)
        with pytest.raises(ValueError, match="Schema mismatch"):
            load_examples([path], strict_data=True)

    def test_strict_passes_when_all_valid(self, jsonl_file):
        lines = [
            json.dumps({"prompt": "good", "response": "row"}),
            json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
        ]
        path = jsonl_file(lines)
        examples = load_examples([path], strict_data=True)
        assert len(examples) == 2

    def test_non_strict_skips_bad_rows(self, jsonl_file):
        """Default (strict_data=False) should skip bad rows, not raise."""
        lines = [
            "bad json",
            json.dumps({"prompt": "good", "response": "row"}),
            json.dumps({"unrelated": "data"}),
        ]
        path = jsonl_file(lines)
        examples = load_examples([path], strict_data=False)
        assert len(examples) == 1


class TestMissingFile:
    """Missing files should warn, not crash."""

    def test_missing_file_warns(self, caplog):
        with caplog.at_level(logging.WARNING, logger="forge.training.runners.sft_train"):
            examples = load_examples(["/nonexistent/path/file.jsonl"])
        assert len(examples) == 0
        assert any("not found" in rec.message for rec in caplog.records)


def _ex(n, reward=None):
    ex = {"input_ids": [1] * n, "labels": [1] * n}
    if reward is not None:
        ex["reward"] = reward
    return ex


class TestCollateRewardWeights:
    """reward_weights is None for all-default batches — kills a per-step
    GPU sync in the training loop."""

    def test_all_default_returns_none(self):
        batch = [_ex(4), _ex(6, reward=1.0)]
        _, _, _, rw, _ = collate_batch(batch, pad_id=0, device="cpu")
        assert rw is None

    def test_missing_key_returns_none(self):
        batch = [_ex(3), _ex(5)]
        _, _, _, rw, _ = collate_batch(batch, pad_id=0, device="cpu")
        assert rw is None

    def test_non_default_returns_tensor(self):
        batch = [_ex(4), _ex(6, reward=0.5)]
        _, _, _, rw, _ = collate_batch(batch, pad_id=0, device="cpu")
        assert isinstance(rw, torch.Tensor)
        assert rw.tolist() == [1.0, 0.5]


class TestApplyRewardWeights:
    """The train-loop reward application is single-pass and batch-size safe."""

    def test_singleton_reward_is_not_erased(self):
        rw = torch.tensor([0.25])
        out = _apply_reward_weights(rw)
        torch.testing.assert_close(out, rw)

    def test_multirow_reward_is_first_order_not_squared(self):
        rw = torch.tensor([0.4, 0.8])
        out = _apply_reward_weights(rw)
        expected = rw / rw.mean()
        torch.testing.assert_close(out, expected)
        # The duplicated block used to square the normalized weights, making
        # the relative ratio 0.25 instead of the first-order 0.5.
        torch.testing.assert_close(out[0] / out[1], torch.tensor(0.5))

    def test_combines_easy_sample_weights_once(self):
        rw = torch.tensor([0.4, 0.8])
        sw = torch.tensor([2.0, 3.0])
        out = _apply_reward_weights(rw, sw)
        torch.testing.assert_close(out, sw * (rw / rw.mean()))

    def test_no_reward_preserves_existing_sample_weights(self):
        sw = torch.tensor([0.7, 1.3])
        assert _apply_reward_weights(None, sw) is sw


def test_finetune_proposer_reward_reaches_per_tag_lora_jsonl(tmp_path, monkeypatch):
    """End-to-end data-path regression: export rows -> finetune_proposer
    `own` rows -> <tag>.lora.jsonl. Rewards must not be stripped, and the
    written per-tag file is mean-normalized so batch-size-1 training keeps
    relative weighting."""
    import importlib.util
    from types import SimpleNamespace

    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "finetune_proposer", repo / "scripts" / "finetune_proposer.py")
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)

    data = tmp_path / "export.jsonl"
    export_rows = [
        {"prompt": "p1", "response": "r1", "target": "reward_tag",
         "reward": 0.2, "delta": 0.1},
        {"prompt": "p2", "response": "r2", "target": "reward_tag",
         "reward": 0.6, "delta": 0.3},
        {"prompt": "p3", "response": "r3", "target": "reward_tag",
         "delta": 0.2},
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in export_rows),
                    encoding="utf-8")
    base = tmp_path / "base_ckpt"
    base.mkdir()
    (base / "forge_convert.json").write_text(
        json.dumps({"forge_config": "lfm3_1p7b"}), encoding="utf-8")
    lora_root = tmp_path / "loras"
    monkeypatch.chdir(tmp_path)  # keep merged-save scratch out of the repo

    def _fake_sft_run(cmd):
        save = Path(cmd[cmd.index("--save") + 1])
        save.parent.mkdir(parents=True, exist_ok=True)
        save.with_suffix(".lora.safetensors").write_text(
            "adapter", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fp.subprocess, "run", _fake_sft_run)
    monkeypatch.setattr(sys, "argv", [
        "finetune_proposer.py", "--mode", "lora",
        "--data", str(data), "--db", str(tmp_path / "missing.db"),
        "--base", str(base), "--lora-root", str(lora_root),
        "--lora-min-new", "2",
    ])
    assert fp.main() == 0

    rows = [json.loads(x) for x in
            (lora_root / "reward_tag.lora.jsonl").read_text(
                encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert [r["reward"] for r in rows[:2]] == pytest.approx([0.5, 1.5])
    assert "reward" not in rows[2]  # legacy rows keep the default weight

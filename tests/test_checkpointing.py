"""Unit tests for resumable checkpointing and README report verification."""

from __future__ import annotations

import json
from pathlib import Path

from aradegdoc import checkpointing
from aradegdoc.checkpointing import ResumableJSONLWriter, resolve_latest_hf_checkpoint
from aradegdoc.report import END_MARKER, START_MARKER
from aradegdoc.report import main as report_main


def test_resumable_jsonl_writer_roundtrip_and_arabic_preservation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "preds.jsonl"
    writer1 = ResumableJSONLWriter(local_path=jsonl_path, hf_repo_id=None, sync_every=25)

    writer1.append({"sample_id": "s1", "vendor": "شركة النور"})
    writer1.append({"sample_id": "s2", "vendor": "مؤسسة الأمل"})
    writer1.append({"sample_id": "s3", "total_raw": "١٢٥٠"})

    writer2 = ResumableJSONLWriter(local_path=jsonl_path, hf_repo_id=None, sync_every=25)
    completed = writer2.load_completed_ids()
    assert completed == {"s1", "s2", "s3"}

    writer2.append({"sample_id": "s4", "vendor": "متجر السلام"})
    writer2.append({"sample_id": "s5", "note": "ملاحظة يدوية"})

    raw_text = jsonl_path.read_text(encoding="utf-8")
    assert "شركة النور" in raw_text  # ensure_ascii=False preserved raw Arabic
    assert "١٢٥٠" in raw_text

    lines = [line for line in raw_text.splitlines() if line.strip()]
    assert len(lines) == 5
    parsed_ids = [json.loads(line)["sample_id"] for line in lines]
    assert parsed_ids == ["s1", "s2", "s3", "s4", "s5"]


def test_resolve_latest_hf_checkpoint_mocked(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    class FakeHfApi:
        def __init__(self, token=None):  # type: ignore[no-untyped-def]
            self.token = token

        def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
            return [
                "README.md",
                "checkpoint-50/model.safetensors",
                "checkpoint-200/model.safetensors",
                "checkpoint-100/config.json",
            ]

    captured: dict[str, object] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(checkpointing, "HfApi", FakeHfApi)
    monkeypatch.setattr(checkpointing, "snapshot_download", fake_snapshot_download)

    ckpt = resolve_latest_hf_checkpoint("org/model-repo", tmp_path)
    assert ckpt == tmp_path / "checkpoint-200"
    assert captured["allow_patterns"] == ["checkpoint-200/*"]


def test_report_check_passes_after_generation_and_fails_on_tamper(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        f"# Title\n\n{START_MARKER}\nstale content\n{END_MARKER}\n",
        encoding="utf-8",
    )

    rc_gen = report_main(
        ["--readme", str(readme_path), "--artifacts-dir", str(artifacts_dir)]
    )
    assert rc_gen == 0

    rc_ok = report_main(
        ["--check", "--readme", str(readme_path), "--artifacts-dir", str(artifacts_dir)]
    )
    assert rc_ok == 0

    tampered = readme_path.read_text(encoding="utf-8").replace(
        "No benchmark runs recorded yet (Phase 0).",
        "| fake | test | 0.9999 | 0.0000 | 0.0000 | 0.0000 |",
    )
    readme_path.write_text(tampered, encoding="utf-8")

    rc_fail = report_main(
        ["--check", "--readme", str(readme_path), "--artifacts-dir", str(artifacts_dir)]
    )
    assert rc_fail == 1


def test_hf_checkpoint_and_jsonl_forward_pinned_revision_and_env_token(
    tmp_path: Path, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_env_secret_token")
    monkeypatch.setenv("ARADEGDOC_HF_REVISION", "a1b2c3d4")

    download_calls: list[dict[str, object]] = []

    def fake_hf_hub_download(**kwargs: object) -> str:
        download_calls.append(dict(kwargs))
        target = tmp_path / "remote.jsonl"
        target.write_text('{"sample_id": "s99"}\n', encoding="utf-8")
        return str(target)

    monkeypatch.setattr(checkpointing, "hf_hub_download", fake_hf_hub_download)

    writer = ResumableJSONLWriter(
        local_path=tmp_path / "local.jsonl",
        hf_repo_id="org/dataset-repo",
        hf_path_in_repo="preds.jsonl",
    )
    assert writer.load_completed_ids() == {"s99"}
    assert download_calls[0]["revision"] == "a1b2c3d4"
    assert download_calls[0]["token"] == "hf_env_secret_token"

    list_calls: list[dict[str, object]] = []
    snapshot_calls: list[dict[str, object]] = []

    class FakeHfApi:
        def __init__(self, token=None):  # type: ignore[no-untyped-def]
            self.token = token

        def list_repo_files(self, **kwargs: object) -> list[str]:
            list_calls.append({"token": self.token, **kwargs})
            return ["checkpoint-10/config.json"]

    def fake_snapshot_download(**kwargs: object) -> str:
        snapshot_calls.append(dict(kwargs))
        return str(tmp_path)

    monkeypatch.setattr(checkpointing, "HfApi", FakeHfApi)
    monkeypatch.setattr(checkpointing, "snapshot_download", fake_snapshot_download)

    ckpt = resolve_latest_hf_checkpoint("org/model-repo", tmp_path, revision="deadbeef")
    assert ckpt == tmp_path / "checkpoint-10"
    assert list_calls[0]["revision"] == "deadbeef"
    assert list_calls[0]["token"] == "hf_env_secret_token"
    assert snapshot_calls[0]["revision"] == "deadbeef"
    assert snapshot_calls[0]["token"] == "hf_env_secret_token"

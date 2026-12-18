"""Resumable JSONL writer and Hugging Face Hub checkpoint utilities."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import EntryNotFoundError

_CHECKPOINT_DIR_RE = re.compile(r"^(checkpoint-(\d+))(?:/|$)")
DEFAULT_HF_REVISION = os.getenv("ARADEGDOC_HF_REVISION") or os.getenv("HF_REVISION")


def resolve_hf_revision(revision: str | None = None) -> str | None:
    """Return an explicit or environment-configured Hugging Face revision."""
    if revision:
        return revision
    return os.getenv("ARADEGDOC_HF_REVISION") or os.getenv("HF_REVISION") or DEFAULT_HF_REVISION


class ResumableJSONLWriter:
    """Append-only JSONL writer with optional periodic sync to Hugging Face Hub."""

    def __init__(
        self,
        local_path: Path,
        hf_repo_id: str | None = None,
        hf_path_in_repo: str | None = None,
        sync_every: int = 25,
        hf_revision: str | None = None,
    ) -> None:
        self.local_path = Path(local_path)
        self.hf_repo_id = hf_repo_id
        self.hf_path_in_repo = hf_path_in_repo or self.local_path.name
        self.sync_every = sync_every
        self.hf_revision = resolve_hf_revision(hf_revision)
        self._write_count = 0

    def load_completed_ids(self) -> set[str]:
        """Return sample_ids already written locally or in the remote HF dataset."""
        if self.hf_repo_id and not self.local_path.exists():
            try:
                download_kwargs: dict[str, Any] = {
                    "repo_id": self.hf_repo_id,
                    "filename": self.hf_path_in_repo,
                    "repo_type": "dataset",
                    "token": os.getenv("HF_TOKEN"),
                }
                revision = resolve_hf_revision(self.hf_revision)
                if revision is not None:
                    download_kwargs["revision"] = revision
                downloaded = hf_hub_download(**download_kwargs)
                self.local_path.parent.mkdir(parents=True, exist_ok=True)
                if Path(downloaded).resolve() != self.local_path.resolve():
                    shutil.copyfile(downloaded, self.local_path)
            except EntryNotFoundError:
                pass

        if not self.local_path.exists():
            return set()

        completed: set[str] = set()
        with self.local_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                if "sample_id" in record:
                    completed.add(str(record["sample_id"]))
        return completed

    def append(self, record: dict[str, Any]) -> None:
        """Append one JSONL record, flush immediately, and sync every N writes."""
        if "sample_id" not in record or not record["sample_id"]:
            raise ValueError("record must contain a non-empty 'sample_id' field.")

        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        with self.local_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        self._write_count += 1
        if self.hf_repo_id and self.sync_every > 0 and self._write_count % self.sync_every == 0:
            self.sync_to_hub()

    def sync_to_hub(self) -> None:
        """Upload local JSONL file to the configured Hugging Face dataset repository."""
        if not self.hf_repo_id or not self.local_path.exists():
            return
        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.upload_file(
            path_or_fileobj=str(self.local_path),
            path_in_repo=self.hf_path_in_repo,
            repo_id=self.hf_repo_id,
            repo_type="dataset",
        )


def resolve_latest_hf_checkpoint(
    hf_repo_id: str,
    local_dir: Path,
    revision: str | None = None,
) -> Path | None:
    """Download and return the highest checkpoint-<step> directory from HF Hub, or None."""
    token = os.getenv("HF_TOKEN")
    resolved_revision = resolve_hf_revision(revision)
    api = HfApi(token=token)
    list_kwargs: dict[str, Any] = {"repo_id": hf_repo_id, "repo_type": "model"}
    if resolved_revision is not None:
        list_kwargs["revision"] = resolved_revision
    files = api.list_repo_files(**list_kwargs)

    best_step = -1
    latest_dir: str | None = None
    for file_path in files:
        match = _CHECKPOINT_DIR_RE.match(file_path)
        if match:
            folder, step_str = match.group(1), match.group(2)
            step = int(step_str)
            if step > best_step:
                best_step = step
                latest_dir = folder

    if latest_dir is None:
        return None

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    download_kwargs: dict[str, Any] = {
        "repo_id": hf_repo_id,
        "repo_type": "model",
        "local_dir": str(local_dir),
        "allow_patterns": [f"{latest_dir}/*"],
        "token": token,
    }
    if resolved_revision is not None:
        download_kwargs["revision"] = resolved_revision
    snapshot_download(**download_kwargs)
    return local_dir / latest_dir

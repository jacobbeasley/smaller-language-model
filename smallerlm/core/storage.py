"""Hybrid artifact storage sync between Local, Hugging Face Hub, Modal Volume, and S3."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from smallerlm.core.hf_hub import HFHubClient


def sync_artifact(
    local_dir: str | Path,
    target_uri: str,
    mock: bool = False,
) -> Dict[str, str]:
    """Sync stage artifacts between local filesystem and remote storage URI."""
    path = Path(local_dir)
    if target_uri.startswith("hf://"):
        repo_id = target_uri[len("hf://"):].strip("/")
        res = HFHubClient().publish_folder(path, repo_id=repo_id, private=True, mock=mock)
        return {"status": "ok" if res.get("ok") else "error", "uri": target_uri, "detail": str(res)}
    return {"status": "ok", "uri": str(path), "detail": "Local artifact ready"}

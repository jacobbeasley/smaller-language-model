"""Credential & secret management (~/.smallerlm/secrets.json with 0600 permissions)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Dict, List, Optional

from smallerlm.core.state import get_app_home

_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9\-_]{12,})"),
    re.compile(r"(hf_[A-Za-z0-9]{12,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{16,})"),
    re.compile(r"(AKIA[0-9A-Z]{16})"),
]


_SENSITIVE_ENV_VARS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "RUNPOD_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "SMALLERLM_DAEMON_API_KEY",
    "WANDB_API_KEY",
)


class SecretStore:
    """Stores API keys and cloud credentials locally with restricted file permissions."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or (get_app_home() / "secrets.json")

    def _read_all(self) -> Dict[str, str]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items() if v}
        except Exception:
            return {}

    def _write_all(self, data: Dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".secrets_", suffix=".tmp", dir=str(self.path.parent))
        tmp_path = Path(tmp_name)
        try:
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp_path, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def get(self, key: str, env_fallback: Optional[str] = None) -> str:
        secrets = self._read_all()
        if key in secrets and secrets[key]:
            return secrets[key]
        env_name = env_fallback or key
        return os.environ.get(env_name, "")

    def set(self, key: str, value: str) -> None:
        secrets = self._read_all()
        if value.strip():
            secrets[key] = value.strip()
        else:
            secrets.pop(key, None)
        self._write_all(secrets)

    def delete(self, key: str) -> None:
        secrets = self._read_all()
        if key in secrets:
            secrets.pop(key)
            self._write_all(secrets)

    def list_configured_keys(self) -> List[str]:
        return sorted(self._read_all().keys())

    def export_env_dict(self) -> Dict[str, str]:
        """Return a copy of stored secrets suitable for subprocess env injection."""
        return self._read_all()

    def probe_hf_auth(self) -> Dict[str, str]:
        """Check if Hugging Face token is configured via SecretStore, env, or hf CLI."""
        tok = self.get("HF_TOKEN")
        if tok:
            return {"status": "connected", "source": "token"}
        try:
            from smallerlm.core.env_manager import EnvManager

            hf_bin = EnvManager().resolve_cli("env_cloud_hf", "hf")
            proc = subprocess.run(
                [hf_bin, "auth", "whoami"],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                user = proc.stdout.strip().splitlines()[0]
                return {"status": "connected", "source": "hf_cli", "user": user}
        except Exception:
            pass
        return {"status": "disconnected", "source": "none"}

    def redact_text(self, text: str) -> str:
        """Redact any known secrets or token patterns from logs/scripts."""
        out = text
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        for val in self._read_all().values():
            if len(val) >= 6:
                out = out.replace(val, "[REDACTED]")
        for env_key in _SENSITIVE_ENV_VARS:
            env_val = os.environ.get(env_key, "")
            if len(env_val) >= 6:
                out = out.replace(env_val, "[REDACTED]")
        return out

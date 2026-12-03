"""Remote Daemon Registry (~/.smallerlm/daemons.json) with SecretStore API key support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import get_app_home, utc_now_iso


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "remote_node"


def build_auth_headers(api_key: str = "") -> Dict[str, str]:
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
        headers["X-API-Key"] = api_key.strip()
    return headers


@dataclass
class RemoteDaemonNode:
    id: str
    name: str
    url: str
    enabled: bool = True
    api_key_secret_key: str = ""
    tags: List[str] = field(default_factory=list)
    last_status: str = "unknown"  # unknown | online | offline | unauthorized
    last_hardware: Dict[str, Any] = field(default_factory=dict)
    last_seen: str = ""
    last_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RemoteDaemonNode":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RemoteDaemonStore:
    """Persists registered remote daemon runners without storing plaintext API keys in JSON."""

    def __init__(
        self,
        path: Optional[Path] = None,
        secrets: Optional[SecretStore] = None,
    ) -> None:
        self.path = path or (get_app_home() / "daemons.json")
        self.secrets = secrets or SecretStore()

    def _read_raw(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"nodes": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("nodes"), dict):
                return data
        except Exception:
            pass
        return {"nodes": {}}

    def _write_raw(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_nodes(self) -> List[RemoteDaemonNode]:
        raw = self._read_raw().get("nodes", {})
        return [RemoteDaemonNode.from_dict(v) for v in raw.values() if isinstance(v, dict)]

    def get_node(self, node_id: str) -> Optional[RemoteDaemonNode]:
        raw = self._read_raw().get("nodes", {})
        item = raw.get(node_id)
        return RemoteDaemonNode.from_dict(item) if isinstance(item, dict) else None

    def get_api_key(self, node: RemoteDaemonNode) -> str:
        if node.api_key_secret_key:
            return self.secrets.get(node.api_key_secret_key)
        return ""

    def upsert_node(
        self,
        name: str,
        url: str,
        node_id: Optional[str] = None,
        api_key: Optional[str] = None,
        enabled: bool = True,
        tags: Optional[List[str]] = None,
    ) -> RemoteDaemonNode:
        nid = _slugify(node_id or name)
        clean_url = url.strip().rstrip("/")
        if not clean_url.startswith(("http://", "https://")):
            clean_url = f"http://{clean_url}"

        existing = self.get_node(nid)
        secret_key = existing.api_key_secret_key if existing else f"REMOTE_DAEMON_KEY_{nid.upper()}"
        if api_key is not None:
            if api_key.strip():
                self.secrets.set(secret_key, api_key.strip())
            else:
                self.secrets.delete(secret_key)

        node = RemoteDaemonNode(
            id=nid,
            name=name.strip() or nid,
            url=clean_url,
            enabled=enabled,
            api_key_secret_key=secret_key if self.secrets.get(secret_key) else "",
            tags=list(tags if tags is not None else (existing.tags if existing else [])),
            last_status=existing.last_status if existing else "unknown",
            last_hardware=existing.last_hardware if existing else {},
            last_seen=existing.last_seen if existing else "",
            last_error=existing.last_error if existing else "",
        )
        data = self._read_raw()
        data.setdefault("nodes", {})[nid] = node.to_dict()
        self._write_raw(data)
        return node

    def remove_node(self, node_id: str) -> bool:
        data = self._read_raw()
        nodes = data.get("nodes", {})
        if node_id not in nodes:
            return False
        item = nodes.pop(node_id)
        secret_key = item.get("api_key_secret_key") if isinstance(item, dict) else ""
        if secret_key:
            self.secrets.delete(secret_key)
        self._write_raw(data)
        return True

    def _save_node_status(self, node: RemoteDaemonNode) -> None:
        data = self._read_raw()
        data.setdefault("nodes", {})[node.id] = node.to_dict()
        self._write_raw(data)

    def ping_node(self, node_id: str, timeout: float = 4.0) -> RemoteDaemonNode:
        node = self.get_node(node_id)
        if node is None:
            raise KeyError(f"Unknown remote daemon '{node_id}'")

        api_key = self.get_api_key(node)
        headers = build_auth_headers(api_key)

        try:
            req_health = urllib.request.Request(f"{node.url}/api/v1/health", headers=headers, method="GET")
            with urllib.request.urlopen(req_health, timeout=timeout) as resp:
                _ = json.loads(resp.read().decode("utf-8"))

            req_hw = urllib.request.Request(f"{node.url}/api/v1/hardware", headers=headers, method="GET")
            with urllib.request.urlopen(req_hw, timeout=timeout) as resp:
                hw_data = json.loads(resp.read().decode("utf-8"))

            node.last_status = "online"
            node.last_hardware = hw_data.get("hardware", hw_data) if isinstance(hw_data, dict) else {}
            node.last_seen = utc_now_iso()
            node.last_error = ""
        except urllib.error.HTTPError as exc:
            node.last_status = "unauthorized" if exc.code in (401, 403) else "offline"
            node.last_error = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            node.last_status = "offline"
            node.last_error = str(exc)

        self._save_node_status(node)
        return node

    def ping_all(self, timeout: float = 4.0) -> List[RemoteDaemonNode]:
        results: List[RemoteDaemonNode] = []
        for n in self.list_nodes():
            results.append(self.ping_node(n.id, timeout=timeout))
        return results

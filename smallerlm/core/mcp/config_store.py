"""Reads and writes standard ~/.smallerlm/mcp.json server configurations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from smallerlm.core.state import get_app_home, load_defaults


class MCPConfigStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or (get_app_home() / "mcp.json")
        if not self.path.exists():
            self._seed_defaults()

    def _seed_defaults(self) -> None:
        presets = load_defaults().get("mcp_presets", [])
        servers: Dict[str, Any] = {}
        for p in presets:
            pid = p["id"]
            servers[pid] = dict(p)
        self.save_all(servers)

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.exists():
            self._seed_defaults()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return dict(data.get("mcpServers", {}))
        except Exception:
            return {}

    def save_all(self, servers: Dict[str, Dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")

    def get_enabled_servers(self) -> List[Dict[str, Any]]:
        return [cfg for cfg in self.load_all().values() if cfg.get("enabled")]

    def set_enabled(self, server_id: str, enabled: bool) -> None:
        servers = self.load_all()
        if server_id in servers:
            servers[server_id]["enabled"] = enabled
            self.save_all(servers)

    def upsert_server(self, server_id: str, cfg: Dict[str, Any]) -> None:
        servers = self.load_all()
        servers[server_id] = cfg
        self.save_all(servers)

    def export_json(self, dest_path: str | Path) -> Path:
        dest = Path(dest_path)
        dest.write_text(json.dumps({"mcpServers": self.load_all()}, indent=2), encoding="utf-8")
        return dest

    def import_json(self, src_path: str | Path) -> Dict[str, Dict[str, Any]]:
        data = json.loads(Path(src_path).read_text(encoding="utf-8"))
        servers = dict(data.get("mcpServers", {}))
        self.save_all(servers)
        return servers

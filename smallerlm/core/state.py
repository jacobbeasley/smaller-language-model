"""Thread-safe AppState store, EventBus, defaults loader, and project.smallerlm.json I/O."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import HardwareProfile, ModelEntry, ProjectConfig


def get_app_home() -> Path:
    home = Path.home() / ".smallerlm"
    home.mkdir(parents=True, exist_ok=True)
    return home


def load_defaults() -> Dict[str, Any]:
    defaults_path = Path(__file__).resolve().parent.parent / "config" / "defaults.json"
    with defaults_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class EventBus:
    """Lightweight thread-safe publish/subscribe event bus."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: Dict[str, List[Callable[[Any], None]]] = {}
        self._ui_dispatcher: Optional[Callable[[Callable[[], None]], None]] = None

    def set_ui_dispatcher(self, dispatcher: Callable[[Callable[[], None]], None]) -> None:
        """Register a UI-thread dispatcher (e.g., lambda fn: root.after(0, fn))."""
        with self._lock:
            self._ui_dispatcher = dispatcher

    def subscribe(self, topic: str, callback: Callable[[Any], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.setdefault(topic, []).append(callback)

        def unsubscribe() -> None:
            with self._lock:
                cbs = self._subscribers.get(topic, [])
                if callback in cbs:
                    cbs.remove(callback)

        return unsubscribe

    def publish(self, topic: str, payload: Any = None) -> None:
        with self._lock:
            callbacks = list(self._subscribers.get(topic, []))
            dispatcher = self._ui_dispatcher
        for cb in callbacks:
            if dispatcher is not None:
                dispatcher(lambda fn=cb, data=payload: fn(data))
            else:
                cb(payload)


class AppState:
    """Centralized thread-safe application state."""

    def __init__(self, mock_mode: bool = False) -> None:
        self._lock = threading.RLock()
        self.bus = EventBus()
        self.mock_mode = mock_mode
        self.defaults: Dict[str, Any] = load_defaults()
        self.models: List[ModelEntry] = [
            ModelEntry.from_dict(m) for m in self.defaults.get("models", [])
        ]
        default_out = str(get_app_home() / "outputs" / "my_smallerlm")
        self.project: ProjectConfig = ProjectConfig(
            base_model_id=self.defaults.get("default_model_id", "Qwen/Qwen3-4B"),
            output_dir=default_out,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
        )
        self.hardware: HardwareProfile = HardwareProfile(is_mock=mock_mode)
        self.guided_mode: bool = True
        self.theme: str = "light"
        self.active_view: str = "wizard"
        self.wizard_step: int = 1
        self.is_running: bool = False
        self.local_models: List[Dict[str, Any]] = []
        self.local_datasets: List[Dict[str, Any]] = []
        self.active_inference_url: str = ""
        self.active_inference_model: str = ""
        self.load_settings()

    def settings_path(self) -> Path:
        return get_app_home() / "settings.json"

    def load_settings(self) -> Dict[str, Any]:
        path = self.settings_path()
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if isinstance(data, dict):
            if isinstance(data.get("theme"), str):
                self.theme = data["theme"]
            if isinstance(data.get("guided_mode"), bool):
                self.guided_mode = data["guided_mode"]
            return data
        return {}

    def save_settings(self) -> Path:
        path = self.settings_path()
        payload = {
            "theme": self.theme,
            "guided_mode": self.guided_mode,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def get_model_entry(self, model_id: str) -> Optional[ModelEntry]:
        with self._lock:
            for m in self.models:
                if m.id == model_id:
                    return m
            return None

    def update_project(self, **kwargs: Any) -> ProjectConfig:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self.project, k):
                    setattr(self.project, k, v)
            self.project.updated_at = utc_now_iso()
            proj = self.project
        self.bus.publish("project_updated", proj)
        return proj

    def set_project(self, project: ProjectConfig) -> None:
        with self._lock:
            self.project = project
        self.bus.publish("project_updated", project)

    def set_hardware(self, hw: HardwareProfile) -> None:
        with self._lock:
            self.hardware = hw
        self.bus.publish("hardware_updated", hw)

    def set_active_view(self, view_id: str) -> None:
        with self._lock:
            self.active_view = view_id
        self.bus.publish("view_changed", view_id)

    def set_wizard_step(self, step: int) -> None:
        with self._lock:
            self.wizard_step = max(1, min(4, step))
        self.bus.publish("wizard_step_changed", self.wizard_step)

    def save_project(self, path: Optional[str | Path] = None) -> Path:
        with self._lock:
            target = Path(path) if path else (
                Path(self.project.project_file)
                if self.project.project_file
                else Path(self.project.output_dir or get_app_home()) / "project.smallerlm.json"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            self.project.project_file = str(target)
            self.project.updated_at = utc_now_iso()
            payload = self.project.to_dict()
        with target.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self._record_recent_project(target, payload.get("name", "Untitled"))
        self.bus.publish("project_saved", str(target))
        return target

    def load_project(self, path: str | Path) -> ProjectConfig:
        src = Path(path)
        with src.open("r", encoding="utf-8") as f:
            data = json.load(f)
        proj = ProjectConfig.from_dict(data)
        proj.project_file = str(src)
        self.set_project(proj)
        self._record_recent_project(src, proj.name)
        return proj

    def _record_recent_project(self, path: Path, name: str) -> None:
        recent_file = get_app_home() / "recent_projects.json"
        entries: List[Dict[str, str]] = []
        if recent_file.exists():
            try:
                entries = json.loads(recent_file.read_text(encoding="utf-8"))
            except Exception:
                entries = []
        s_path = str(path.resolve())
        entries = [e for e in entries if e.get("path") != s_path]
        entries.insert(0, {"name": name, "path": s_path, "updated_at": utc_now_iso()})
        entries = entries[:10]
        recent_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def get_recent_projects(self) -> List[Dict[str, str]]:
        recent_file = get_app_home() / "recent_projects.json"
        if not recent_file.exists():
            return []
        try:
            entries = json.loads(recent_file.read_text(encoding="utf-8"))
            return [e for e in entries if Path(e.get("path", "")).exists()]
        except Exception:
            return []

"""Thread-safe AppState store, EventBus, defaults loader, and project.smallerlm.json I/O."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import HardwareProfile, ModelEntry, ProjectConfig


def format_size_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return "0 B"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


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

    def list_all_projects(self) -> List[Dict[str, Any]]:
        """Return all saved and output-folder projects with disk size and artifact metadata."""
        by_key: Dict[str, Dict[str, Any]] = {}
        ordered_keys: List[str] = []

        def _add_entry(
            proj_file: Optional[Path],
            out_dir: Optional[Path],
            fallback_name: str = "Untitled",
            updated_at: str = "",
        ) -> None:
            data: Dict[str, Any] = {}
            if proj_file and proj_file.exists():
                try:
                    data = json.loads(proj_file.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            resolved_out = Path(data.get("output_dir") or (str(out_dir) if out_dir else "")) if (data.get("output_dir") or out_dir) else None
            key = str(resolved_out.resolve()) if resolved_out and resolved_out.exists() else (str(proj_file.resolve()) if proj_file else fallback_name)
            if key in by_key:
                return
            gguf_files: List[str] = []
            has_config = False
            size_bytes = 0
            if resolved_out and resolved_out.exists():
                size_bytes = _dir_size_bytes(resolved_out)
                gguf_files = sorted(
                    str(p.relative_to(resolved_out))
                    for p in resolved_out.rglob("*.gguf")
                    if ".cache" not in p.parts
                )
                has_config = any(
                    ".cache" not in p.parts and "work" not in p.parts
                    for p in resolved_out.rglob("config.json")
                )
            elif proj_file and proj_file.exists():
                size_bytes = proj_file.stat().st_size

            by_key[key] = {
                "name": str(data.get("name") or fallback_name),
                "project_file": str(proj_file) if proj_file and proj_file.exists() else "",
                "output_dir": str(resolved_out) if resolved_out else "",
                "base_model_id": str(data.get("base_model_id") or ""),
                "goal_id": str(data.get("goal_id") or ""),
                "dataset_path": str(data.get("dataset_path") or ""),
                "quality_preset": str(data.get("quality_preset") or ""),
                "target_runtime": str(data.get("target_runtime") or ""),
                "updated_at": updated_at or str(data.get("updated_at") or ""),
                "gguf_files": gguf_files,
                "has_weights": bool(gguf_files or has_config),
                "size_bytes": size_bytes,
                "size_human": format_size_bytes(size_bytes),
                "eval_report": data.get("eval_report"),
            }
            ordered_keys.append(key)

        for rec in self.get_recent_projects():
            p = Path(rec.get("path", ""))
            _add_entry(p, None, fallback_name=rec.get("name", p.stem), updated_at=rec.get("updated_at", ""))

        outputs_root = get_app_home() / "outputs"
        if outputs_root.exists():
            for d in sorted(outputs_root.iterdir()):
                if not d.is_dir():
                    continue
                pf = d / "project.smallerlm.json"
                _add_entry(pf if pf.exists() else None, d, fallback_name=d.name)

        return [by_key[k] for k in ordered_keys]

    def delete_project(self, project_file: str = "", output_dir: str = "", delete_files: bool = False) -> None:
        """Remove a project from recent_projects.json and optionally delete its files on disk."""
        recent_file = get_app_home() / "recent_projects.json"
        if recent_file.exists():
            try:
                entries = json.loads(recent_file.read_text(encoding="utf-8"))
                norm_pf = str(Path(project_file).resolve()) if project_file else ""
                entries = [
                    e for e in entries
                    if not (norm_pf and str(Path(e.get("path", "")).resolve()) == norm_pf)
                ]
                recent_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")
            except Exception:
                pass
        if delete_files:
            if output_dir and Path(output_dir).exists():
                if self._is_safe_project_delete_target(Path(output_dir)):
                    shutil.rmtree(output_dir, ignore_errors=True)
                else:
                    raise ValueError(f"Refusing to delete unsafe output directory: {output_dir}")
            if project_file and Path(project_file).exists():
                try:
                    Path(project_file).unlink()
                except OSError:
                    pass
        self.bus.publish("projects_changed", None)

    @staticmethod
    def _is_safe_project_delete_target(target: Path) -> bool:
        """Prevent accidental rmtree of /, $HOME, cwd, ~/.smallerlm, or non-project directories."""
        resolved = target.resolve()
        app_home = get_app_home().resolve()
        outputs_root = (app_home / "outputs").resolve()
        protected = {
            resolved.anchor and Path(resolved.anchor).resolve(),
            Path.home().resolve(),
            Path.cwd().resolve(),
            app_home,
            outputs_root,
        }
        if resolved in protected or len(resolved.parts) <= 2:
            return False
        if resolved.is_relative_to(outputs_root):
            return True
        markers = ("project.smallerlm.json", "model_card_stub.json", "config.json")
        return any((resolved / m).exists() for m in markers)

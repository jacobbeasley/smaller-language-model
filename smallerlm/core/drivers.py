"""Unified DriverFactory and Base Driver interfaces for Operations, Compute, and Serving."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Generic, List, Optional, Type, TypeVar

from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle, StageResult


@dataclass
class DriverManifest:
    """Declarative metadata loaded from a driver folder's manifest.json."""

    id: str
    display_name: str
    category: str  # operations | compute | serving
    description: str = ""
    driver_class: str = "Driver"
    priority: int = 100
    stage_order: int = 0
    mock_only: bool = False
    experimental: bool = False
    # Operation-specific
    operations: List[str] = field(default_factory=list)
    supported_goals: List[str] = field(default_factory=list)
    requires_dense_arch: bool = False
    requires_gpu: bool = True
    supports_gguf_export: bool = False
    docker_image: str = ""
    # Environment-specific
    env_name: str = ""
    env_tier: str = ""
    env_packages: List[str] = field(default_factory=list)
    cli_binary: str = ""
    probe_import: str = ""
    # Compute-specific
    auth_env_vars: List[Dict[str, str]] = field(default_factory=list)
    gpu_tiers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Serving-specific
    supports_gguf: bool = False
    supports_safetensors: bool = False
    supports_tool_calling: bool = False
    default_port: int = 8080
    # Discovery metadata
    folder_path: Optional[Path] = None

    @classmethod
    def from_json(cls, path: Path) -> "DriverManifest":
        data = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "folder_path"}
        m = cls(**valid)
        m.folder_path = path.parent
        return m


class BaseOperationDriver(ABC):
    """Base class for ML operation drivers (shrink_rebuild, teach_data, clone_brain, smaller_faster)."""

    manifest: DriverManifest

    @property
    def name(self) -> str:
        return self.manifest.id

    @property
    def display_name(self) -> str:
        return self.manifest.display_name

    @property
    def env_name(self) -> str:
        return self.manifest.env_name

    @property
    def requires_dense_arch(self) -> bool:
        return self.manifest.requires_dense_arch

    @property
    def requires_gpu(self) -> bool:
        return self.manifest.requires_gpu

    def is_compatible_with_arch(self, arch_type: str) -> Dict[str, Any]:
        if self.manifest.requires_dense_arch and arch_type != "dense_transformer":
            return {
                "compatible": False,
                "level": "warning",
                "message": (
                    f"{self.display_name} expects a standard dense Transformer architecture; "
                    f"selected model is '{arch_type}'. Consider Qwen/Qwen3-4B or switch engine."
                ),
            }
        return {"compatible": True, "level": "ok", "message": "Compatible"}

    @abstractmethod
    def build_stage_bundle(
        self,
        project: ProjectConfig,
        stage_id: str,
        input_model: str,
        output_dir: str,
        preset_cfg: Dict[str, Any],
        smoke_test: bool = False,
    ) -> StageBundle:
        """Produce a portable, secret-free StageBundle."""


class BaseComputeDriver(ABC):
    """Base class for compute backend execution platform drivers."""

    manifest: DriverManifest

    @property
    def name(self) -> str:
        return self.manifest.id

    @property
    def display_name(self) -> str:
        return self.manifest.display_name

    def resolve_gpu(self, gpu_tier: str) -> Dict[str, Any]:
        tiers = self.manifest.gpu_tiers or {}
        info = dict(tiers.get(gpu_tier) or tiers.get("starter") or {})
        info.setdefault("hourly_usd", 0.0)
        return info

    @abstractmethod
    def check_auth(self) -> Dict[str, str]:
        """Return {'status': 'connected'|'disconnected'|'ready', 'detail': ...}."""

    @abstractmethod
    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        """Estimate USD cost for running this stage."""

    @abstractmethod
    def export_dry_run(
        self,
        bundle: StageBundle,
        spec: ComputeSpec,
        dest_dir: Path,
    ) -> Dict[str, Path]:
        """Write clean, secret-free runnable scripts/configs to dest_dir."""

    @abstractmethod
    def run_stage(
        self,
        bundle: StageBundle,
        spec: ComputeSpec,
        workdir: Path,
        log_cb: Callable[[str], None],
        mock: bool = False,
    ) -> StageResult:
        """Execute the StageBundle and return a StageResult."""

    def cancel(self) -> None:
        pass

    def get_dashboard_url(self) -> Optional[str]:
        return None


class BaseServingDriver(ABC):
    """Base class for model serving runtime drivers (llama-server, ollama, vllm, etc.)."""

    manifest: DriverManifest

    @property
    def name(self) -> str:
        return self.manifest.id

    @property
    def display_name(self) -> str:
        return self.manifest.display_name

    @abstractmethod
    def detect(self) -> bool:
        """Return True if the serving binary or local daemon is available."""

    @abstractmethod
    def start(self, model_path_or_id: str, port: Optional[int] = None, **kwargs: Any) -> str:
        """Start or connect to the server and return its OpenAI-compatible /v1 base URL."""

    @abstractmethod
    def stop(self) -> None:
        """Stop any managed server process."""

    def health_check(self) -> bool:
        return self.detect()


T = TypeVar("T")


class DriverFactory(Generic[T]):
    """Discovers folder-per-driver packages, caches manifests, and lazy-loads driver.py."""

    def __init__(self, category: str) -> None:
        self.category = category
        self._manifests: Dict[str, DriverManifest] = {}
        self._classes: Dict[str, Type[T]] = {}
        self._load_errors: List[Dict[str, str]] = []
        self._discovered = False

    def load_errors(self) -> List[Dict[str, str]]:
        return list(self._load_errors)

    def discover(self, extra_roots: Optional[List[Path]] = None) -> None:
        if self._discovered and not extra_roots:
            return
        builtin_root = Path(__file__).resolve().parent.parent / "drivers" / self.category
        user_root = Path.home() / ".smallerlm" / "plugins" / self.category
        roots = [builtin_root, user_root, *(extra_roots or [])]

        for root in roots:
            if not root.exists() or not root.is_dir():
                continue
            for sub in sorted(root.iterdir()):
                if not sub.is_dir():
                    continue
                if sub.name.startswith("_") and sub.name != "_mock":
                    continue
                manifest_file = sub / "manifest.json"
                if not manifest_file.exists():
                    continue
                try:
                    m = DriverManifest.from_json(manifest_file)
                    self._manifests[m.id] = m
                    self._classes.pop(m.id, None)
                except Exception as exc:
                    self._load_errors.append({"path": str(manifest_file), "error": str(exc)})
                    continue

        self._discover_entry_points()
        self._discovered = True

    def _discover_entry_points(self) -> None:
        group = f"smallerlm.drivers.{self.category}"
        try:
            eps = importlib_metadata.entry_points(group=group)
        except Exception:
            return
        for ep in eps:
            try:
                cls = ep.load()
                if hasattr(cls, "manifest"):
                    self._manifests[cls.manifest.id] = cls.manifest
                    self._classes[cls.manifest.id] = cls
            except Exception:
                continue

    def register_external(self, manifest: DriverManifest, cls: Type[T]) -> None:
        self._manifests[manifest.id] = manifest
        self._classes[manifest.id] = cls

    def manifests(self, include_mock: bool = False) -> List[DriverManifest]:
        self.discover()
        items = [m for m in self._manifests.values() if include_mock or not m.mock_only]
        return sorted(items, key=lambda m: (m.priority, m.id))

    def get_manifest(self, driver_id: str) -> Optional[DriverManifest]:
        self.discover()
        return self._manifests.get(driver_id)

    def create(self, driver_id: str) -> T:
        self.discover()
        if driver_id not in self._manifests:
            raise KeyError(f"Unknown {self.category} driver: '{driver_id}'")
        manifest = self._manifests[driver_id]
        if driver_id not in self._classes:
            assert manifest.folder_path is not None
            driver_py = manifest.folder_path / "driver.py"
            mod_name = f"smallerlm_driver_{self.category}_{driver_id}"
            spec = importlib.util.spec_from_file_location(mod_name, str(driver_py))
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load driver module from {driver_py}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            cls = getattr(mod, manifest.driver_class)
            self._classes[driver_id] = cls

        instance = self._classes[driver_id]()
        setattr(instance, "manifest", manifest)
        return instance

    def all_instances(self, include_mock: bool = False) -> Dict[str, T]:
        return {m.id: self.create(m.id) for m in self.manifests(include_mock=include_mock)}

    def by_goal(self, goal_id: str, include_mock: bool = False) -> List[DriverManifest]:
        matches = [m for m in self.manifests(include_mock=include_mock) if goal_id in m.supported_goals]
        return sorted(matches, key=lambda m: (m.stage_order, m.priority, m.id))


OPERATION_FACTORY: DriverFactory[BaseOperationDriver] = DriverFactory("operations")
COMPUTE_FACTORY: DriverFactory[BaseComputeDriver] = DriverFactory("compute")
SERVING_FACTORY: DriverFactory[BaseServingDriver] = DriverFactory("serving")


def resolve_provider_gpu(tier_id: str, provider_name: str) -> Dict[str, Any]:
    """Resolve GPU SKU & hourly rate from the compute driver's manifest.json."""
    m = COMPUTE_FACTORY.get_manifest(provider_name)
    if not m:
        return {"hourly_usd": 0.0}
    tiers = m.gpu_tiers or {}
    info = dict(tiers.get(tier_id) or tiers.get("starter") or {})
    info.setdefault("hourly_usd", 0.0)
    return info

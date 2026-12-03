"""Goal-first pipeline router powered by OPERATION_FACTORY and COMPUTE_FACTORY."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from smallerlm.config.schema import (
    ComputeSpec,
    HardwareProfile,
    ModelEntry,
    ProjectConfig,
    StageBundle,
)
from smallerlm.core.drivers import (
    BaseComputeDriver,
    BaseOperationDriver,
    COMPUTE_FACTORY,
    DriverManifest,
    OPERATION_FACTORY,
)
from smallerlm.core.state import load_defaults


def get_adapter_registry(include_mock: bool = False) -> Dict[str, BaseOperationDriver]:
    return OPERATION_FACTORY.all_instances(include_mock=include_mock)


def get_provider_registry(include_mock: bool = False) -> Dict[str, BaseComputeDriver]:
    return COMPUTE_FACTORY.all_instances(include_mock=include_mock)


@dataclass
class PlannedStage:
    bundle: StageBundle
    adapter: BaseOperationDriver
    provider: BaseComputeDriver
    compute_spec: ComputeSpec
    estimated_cost_usd: float


@dataclass
class PipelinePlan:
    stages: List[PlannedStage]
    warnings: List[str]
    compute_summary: str
    total_estimated_cost_usd: float


def check_model_compatibility(
    model_entry: Optional[ModelEntry],
    adapter_names: List[str],
) -> List[Dict[str, str]]:
    """Return compatibility badges/warnings for a model + operation driver list."""
    registry = get_adapter_registry(include_mock=True)
    arch = model_entry.arch_type if model_entry else "dense_transformer"
    results: List[Dict[str, str]] = []
    for name in adapter_names:
        driver = registry.get(name)
        if not driver:
            continue
        chk = driver.is_compatible_with_arch(arch)
        results.append({"adapter": name, **chk})
    return results


def _select_engines_for_goal(
    goal_id: str,
    hw: HardwareProfile,
    overrides: Dict[str, str],
) -> List[str]:
    candidates: List[DriverManifest] = OPERATION_FACTORY.by_goal(goal_id)
    if not candidates:
        candidates = OPERATION_FACTORY.manifests()

    # Group by stage_order and pick best-priority driver per stage
    by_stage: Dict[int, List[DriverManifest]] = {}
    for m in candidates:
        by_stage.setdefault(m.stage_order, []).append(m)

    defaults: List[str] = []
    for order in sorted(by_stage.keys()):
        stage_cands = sorted(by_stage[order], key=lambda m: (m.priority, m.id))
        chosen = stage_cands[0].id
        if goal_id == "teach_data" and len(hw.gpus) > 1:
            if any(m.id == "llamafactory" for m in stage_cands):
                chosen = "llamafactory"
        defaults.append(chosen)

    all_manifests = {m.id for m in OPERATION_FACTORY.manifests(include_mock=True)}
    selected: List[str] = []
    for idx, eng in enumerate(defaults):
        ov = overrides.get(f"stage_{idx}") or overrides.get(eng)
        chosen = ov if (ov and ov in all_manifests) else eng
        selected.append(chosen)
    return selected


def build_pipeline_plan(
    project: ProjectConfig,
    hw: HardwareProfile,
    model_entry: Optional[ModelEntry] = None,
) -> PipelinePlan:
    defaults = load_defaults()
    adapters_reg = get_adapter_registry(include_mock=True)
    providers_reg = get_provider_registry(include_mock=True)

    preset_cfg = next(
        (p for p in defaults.get("quality_presets", []) if p["id"] == project.quality_preset),
        {"id": "balanced", "epochs": 2, "lora_r": 32, "max_seq_len": 4096, "quant_bits": "Q4_K_M"},
    )

    engine_names = _select_engines_for_goal(project.goal_id, hw, project.engine_overrides)
    warnings: List[str] = []

    for chk in check_model_compatibility(model_entry, engine_names):
        if not chk["compatible"]:
            warnings.append(chk["message"])

    base_out = Path(project.output_dir or (Path.home() / ".smallerlm" / "outputs" / "run"))
    stages: List[PlannedStage] = []
    current_input = project.base_model_id or "Qwen/Qwen3-4B"
    total_cost = 0.0

    for idx, eng_name in enumerate(engine_names):
        adapter = adapters_reg[eng_name]
        stage_id = f"stage_{idx + 1}_{eng_name}"
        stage_out = str(base_out / stage_id)
        bundle = adapter.build_stage_bundle(
            project=project,
            stage_id=stage_id,
            input_model=current_input,
            output_dir=stage_out,
            preset_cfg=preset_cfg,
            smoke_test=project.compute_spec.smoke_test,
        )

        spec = ComputeSpec.from_dict(project.compute_spec.to_dict())
        stage_ov = project.stage_compute_overrides.get(f"stage_{idx}") or project.stage_compute_overrides.get(stage_id)
        if stage_ov:
            if stage_ov.startswith("remote_daemon:"):
                spec.provider = "remote_daemon"
                spec.daemon_id = stage_ov.split(":", 1)[1].strip()
            else:
                spec.provider = stage_ov
        else:
            mode = project.compute_mode
            if mode == "local":
                spec.provider = "local"
            elif mode == "remote_daemon":
                spec.provider = "remote_daemon"
            elif mode == "cloud":
                if spec.provider == "local":
                    spec.provider = "hf_jobs" if "hf_jobs" in providers_reg else "local"
            elif mode in ("hybrid", "auto"):
                if not bundle.requires_gpu and hw.ram_gb >= 64.0:
                    spec.provider = "local"
                elif bundle.requires_gpu and hw.total_vram_gb >= 12.0 and project.goal_id == "teach_data":
                    spec.provider = "local"
                elif spec.provider == "local" and bundle.requires_gpu and hw.total_vram_gb < 12.0:
                    spec.provider = "hf_jobs" if "hf_jobs" in providers_reg else "local"
                    if spec.provider == "local":
                        warnings.append(
                            f"Local GPU VRAM ({hw.total_vram_gb} GB) is below 12 GB; "
                            "cloud GPU (HF Jobs / Modal) recommended for GPU stages."
                        )

        provider = providers_reg.get(spec.provider) or providers_reg["local"]
        cost = provider.estimate_cost(bundle, spec)
        total_cost += cost
        stages.append(
            PlannedStage(
                bundle=bundle,
                adapter=adapter,
                provider=provider,
                compute_spec=spec,
                estimated_cost_usd=cost,
            )
        )
        current_input = stage_out

    if project.goal_id == "clone_brain" and hw.total_vram_gb < 48.0 and project.compute_mode == "local":
        warnings.append("VRAM < 48 GB detected: DistillKit will automatically use Offline Mode (pre-captured logits).")

    prov_names = sorted({s.provider.display_name for s in stages})
    summary = " + ".join(prov_names) if prov_names else "Local"
    return PipelinePlan(
        stages=stages,
        warnings=warnings,
        compute_summary=summary,
        total_estimated_cost_usd=round(total_cost, 2),
    )

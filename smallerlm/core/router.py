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
from smallerlm.core.estimator import (
    estimate_stage_resources,
    load_estimator_config,
    resolve_compute_specs,
    resolve_params_b,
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
    total_estimated_minutes: int = 0
    max_min_vram_gb: float = 0.0
    recommended_gpu_tier: Optional[str] = None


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
        {"id": "max_quality", "epochs": 5, "lora_r": 128, "max_seq_len": 16384, "quant_bits": "Q8_0"},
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
    total_minutes = 0
    max_min_vram = 0.0
    recommended_gpu_tier: Optional[str] = None
    cfg = load_estimator_config()
    fallback_rows = project.dataset_recipe.target_rows if project.dataset_recipe else 0
    params_b = resolve_params_b(project.base_model_id, model_entry)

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
        tflops_bf16, avail_vram_gb = resolve_compute_specs(
            provider.name, provider.manifest.gpu_tiers, spec.gpu_tier, hw, cfg
        )
        est = estimate_stage_resources(
            adapter_name=adapter.name,
            requires_gpu=bundle.requires_gpu,
            model_id=project.base_model_id,
            model_entry=model_entry,
            preset_cfg=preset_cfg,
            dataset_path=project.dataset_path,
            fallback_rows=fallback_rows,
            tflops_bf16=tflops_bf16,
            available_vram_gb=avail_vram_gb,
            cpu_cores=hw.cpu_cores,
            smoke_test=project.compute_spec.smoke_test,
            provider_name=provider.name,
            gpu_tier=spec.gpu_tier,
            cfg=cfg,
        )
        bundle.min_vram_gb = est.min_vram_gb
        bundle.estimated_minutes = est.estimated_minutes
        bundle.metadata["estimated_tokens"] = est.estimated_tokens
        bundle.metadata["min_ram_gb"] = est.min_ram_gb
        bundle.metadata["params_b"] = params_b

        cost = provider.estimate_cost(bundle, spec)
        total_cost += cost
        total_minutes += est.estimated_minutes
        max_min_vram = max(max_min_vram, est.min_vram_gb)

        # Hardware sizing warnings for GPU stages
        if bundle.requires_gpu and est.min_vram_gb > 0:
            if provider.name == "local" and hw.total_vram_gb > 0:
                if est.min_vram_gb > hw.total_vram_gb * cfg.undersize_vram_margin:
                    warnings.append(
                        f"Stage '{bundle.stage_name}' needs ~{est.min_vram_gb:.1f} GB VRAM, "
                        f"which may exceed your local {hw.total_vram_gb:.1f} GB GPU. "
                        "Consider Fast Draft preset or a Cloud GPU."
                    )
            elif provider.name not in ("local", "ssh") and provider.manifest.gpu_tiers:
                tier_order = ("starter", "pro", "powerhouse")
                if est.min_vram_gb > avail_vram_gb * cfg.undersize_vram_margin:
                    fit_tier = None
                    for cand in tier_order:
                        _, cand_vram = resolve_compute_specs(provider.name, provider.manifest.gpu_tiers, cand, hw, cfg)
                        if cand_vram * cfg.undersize_vram_margin >= est.min_vram_gb:
                            fit_tier = cand
                            break
                    recommended_gpu_tier = recommended_gpu_tier or fit_tier
                    rec_txt = f"Switch to '{fit_tier}'" if fit_tier else "Use multi-GPU / smaller model"
                    warnings.append(
                        f"{provider.display_name} '{spec.gpu_tier}' ({avail_vram_gb:.0f} GB VRAM) may OOM "
                        f"for '{bundle.stage_name}' (~{est.min_vram_gb:.1f} GB min VRAM). {rec_txt}."
                    )
                elif spec.gpu_tier in ("pro", "powerhouse") and not project.compute_spec.smoke_test:
                    for cand in tier_order:
                        if cand == spec.gpu_tier:
                            break
                        cand_tflops, cand_vram = resolve_compute_specs(
                            provider.name, provider.manifest.gpu_tiers, cand, hw, cfg
                        )
                        if est.min_vram_gb <= cand_vram * cfg.oversize_vram_threshold:
                            cand_est = estimate_stage_resources(
                                adapter_name=adapter.name,
                                requires_gpu=bundle.requires_gpu,
                                model_id=project.base_model_id,
                                model_entry=model_entry,
                                preset_cfg=preset_cfg,
                                dataset_path=project.dataset_path,
                                fallback_rows=fallback_rows,
                                tflops_bf16=cand_tflops,
                                available_vram_gb=cand_vram,
                                cpu_cores=hw.cpu_cores,
                                smoke_test=False,
                                provider_name=provider.name,
                                gpu_tier=cand,
                                cfg=cfg,
                            )
                            cand_spec = ComputeSpec.from_dict(spec.to_dict())
                            cand_spec.gpu_tier = cand
                            cand_bundle = StageBundle.from_dict(bundle.to_dict())
                            cand_bundle.estimated_minutes = cand_est.estimated_minutes
                            cand_cost = provider.estimate_cost(cand_bundle, cand_spec)
                            if cost >= cand_cost * cfg.oversize_cost_ratio and (cost - cand_cost) >= 0.05:
                                recommended_gpu_tier = recommended_gpu_tier or cand
                                warnings.append(
                                    f"{provider.display_name} '{spec.gpu_tier}' ({avail_vram_gb:.0f} GB, ~${cost:.2f}) "
                                    f"is oversized for '{bundle.stage_name}' (~{est.min_vram_gb:.1f} GB VRAM). "
                                    f"'{cand}' ({cand_vram:.0f} GB) fits comfortably at ~${cand_cost:.2f} (~{cand_est.estimated_minutes}m)."
                                )
                            break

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

    if total_minutes > project.compute_spec.timeout_minutes * cfg.timeout_warning_ratio:
        warnings.append(
            f"Estimated duration (~{total_minutes} min) approaches/exceeds Safety Timeout "
            f"({project.compute_spec.timeout_minutes} min). Increase timeout to avoid mid-run termination."
        )

    prov_names = sorted({s.provider.display_name for s in stages})
    summary = " + ".join(prov_names) if prov_names else "Local"
    return PipelinePlan(
        stages=stages,
        warnings=warnings,
        compute_summary=summary,
        total_estimated_cost_usd=round(total_cost, 2),
        total_estimated_minutes=total_minutes,
        max_min_vram_gb=round(max_min_vram, 1),
        recommended_gpu_tier=recommended_gpu_tier,
    )

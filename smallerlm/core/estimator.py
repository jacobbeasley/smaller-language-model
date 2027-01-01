"""Tunable heuristic estimator for VRAM, training duration, and hardware sizing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from smallerlm.config.schema import EstimatorConfig, HardwareProfile, ModelEntry
from smallerlm.core.state import get_app_home, load_defaults, utc_now_iso


_PARAM_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/\s])")


@dataclass
class DatasetStats:
    row_count: int
    avg_tokens_per_row: int
    is_estimated: bool = True


@dataclass
class StageEstimate:
    min_vram_gb: float
    min_ram_gb: float
    estimated_minutes: int
    estimated_tokens: int


def get_heuristics_path() -> Path:
    return get_app_home() / "heuristics.json"


def get_benchmarks_path() -> Path:
    return get_app_home() / "run_benchmarks.json"


def load_estimator_config() -> EstimatorConfig:
    """Load tunable estimator heuristics from defaults.json + ~/.smallerlm/heuristics.json."""
    defaults = load_defaults()
    base = dict(defaults.get("estimator_heuristics") or {})
    user_path = get_heuristics_path()
    if user_path.exists():
        try:
            user_data = json.loads(user_path.read_text(encoding="utf-8"))
            if isinstance(user_data, dict):
                # Merge nested driver_profiles cleanly
                base_profiles = dict(base.get("driver_profiles") or {})
                user_profiles = user_data.get("driver_profiles")
                if isinstance(user_profiles, dict):
                    for k, v in user_profiles.items():
                        if isinstance(v, dict):
                            merged_p = dict(base_profiles.get(k) or {})
                            merged_p.update(v)
                            base_profiles[k] = merged_p
                for k, v in user_data.items():
                    if k != "driver_profiles":
                        base[k] = v
                base["driver_profiles"] = base_profiles
        except Exception:
            pass
    return EstimatorConfig.from_dict(base)


def save_estimator_overrides(overrides: Dict[str, Any]) -> Path:
    """Persist user heuristic overrides to ~/.smallerlm/heuristics.json."""
    path = get_heuristics_path()
    existing: Dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}
    existing.update(overrides)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path


def resolve_params_b(model_id: str, model_entry: Optional[ModelEntry] = None) -> float:
    """Resolve parameter count (in billions) from ModelEntry or model_id string."""
    if model_entry is not None and model_entry.params_b > 0:
        return float(model_entry.params_b)
    m = _PARAM_RE.search(model_id or "")
    if m:
        try:
            val = float(m.group(1))
            if 0.05 <= val <= 1000.0:
                return val
        except ValueError:
            pass
    return 4.0


def inspect_dataset_stats(
    dataset_path: str,
    fallback_rows: int = 0,
    cfg: Optional[EstimatorConfig] = None,
) -> DatasetStats:
    """Estimate row count and avg tokens/row in O(1) via 64 KB sample."""
    cfg = cfg or load_estimator_config()
    default_rows = max(1, fallback_rows or cfg.default_rows)
    default_tok = max(16, cfg.default_tokens_per_row)

    raw = (dataset_path or "").strip()
    if not raw:
        return DatasetStats(row_count=default_rows, avg_tokens_per_row=default_tok, is_estimated=True)

    p = Path(raw)
    if not p.exists() or not p.is_file():
        return DatasetStats(row_count=default_rows, avg_tokens_per_row=default_tok, is_estimated=True)

    try:
        file_size = p.stat().st_size
        if file_size <= 0:
            return DatasetStats(row_count=default_rows, avg_tokens_per_row=default_tok, is_estimated=True)
        sample_bytes = 65536
        with p.open("rb") as f:
            chunk = f.read(sample_bytes)
        text = chunk.decode("utf-8", errors="ignore")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return DatasetStats(row_count=default_rows, avg_tokens_per_row=default_tok, is_estimated=True)

        # If the whole file fit in the sample, count exact lines
        if file_size <= sample_bytes:
            row_count = len(lines)
        else:
            avg_line_bytes = max(16.0, len(chunk) / max(1, len(lines)))
            row_count = max(1, int(round(file_size / avg_line_bytes)))

        avg_chars = sum(len(ln) for ln in lines) / len(lines)
        avg_tokens = max(16, min(32768, int(round(avg_chars / max(1.0, cfg.chars_per_token)))))
        return DatasetStats(row_count=row_count, avg_tokens_per_row=avg_tokens, is_estimated=file_size > sample_bytes)
    except OSError:
        return DatasetStats(row_count=default_rows, avg_tokens_per_row=default_tok, is_estimated=True)


def lookup_gpu_specs(gpu_name: str, cfg: Optional[EstimatorConfig] = None) -> Tuple[float, float]:
    """Return (tflops_bf16, vram_gb) for a GPU name using tunable patterns."""
    cfg = cfg or load_estimator_config()
    upper = (gpu_name or "").upper()
    for entry in cfg.gpu_tflops_patterns:
        pat = str(entry.get("pattern", "")).upper()
        if pat and pat in upper:
            return (
                float(entry.get("tflops_bf16", 40.0)),
                float(entry.get("vram_gb", 0.0)),
            )
    if not upper or "CPU" in upper:
        return (2.0, 0.0)
    return (40.0, 0.0)


def resolve_compute_specs(
    provider_name: str,
    provider_tiers: Dict[str, Any],
    gpu_tier: str,
    hw: HardwareProfile,
    cfg: Optional[EstimatorConfig] = None,
) -> Tuple[float, float]:
    """Return (effective_tflops_bf16, available_vram_gb) for the target compute."""
    cfg = cfg or load_estimator_config()
    if provider_name in ("local", "ssh"):
        if not hw.gpus or hw.total_vram_gb <= 0:
            return (2.0, 0.0)
        tflops_list = [lookup_gpu_specs(str(g.get("name", "")), cfg)[0] for g in hw.gpus]
        base_tflops = max(tflops_list) if tflops_list else 40.0
        n = len(tflops_list)
        agg_tflops = base_tflops * (1.0 + max(0, n - 1) * cfg.multi_gpu_scaling_efficiency)
        return (round(agg_tflops, 1), float(hw.total_vram_gb))

    tier_info = dict(provider_tiers.get(gpu_tier) or provider_tiers.get("starter") or {})
    tflops = float(tier_info.get("tflops_bf16") or 0.0)
    vram = float(tier_info.get("vram_gb") or 0.0)
    if tflops <= 0 or vram <= 0:
        gpu_label = str(
            tier_info.get("gpu")
            or tier_info.get("flavor")
            or tier_info.get("accelerators")
            or ""
        )
        p_tflops, p_vram = lookup_gpu_specs(gpu_label, cfg)
        if tflops <= 0:
            tflops = p_tflops
        if vram <= 0:
            defaults_tiers = load_defaults().get("gpu_tiers", {})
            vram = float((defaults_tiers.get(gpu_tier) or {}).get("vram_gb") or p_vram or 24.0)
    return (tflops, vram)


def load_run_benchmarks() -> List[Dict[str, Any]]:
    path = get_benchmarks_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def record_run_benchmark(
    adapter_name: str,
    provider_name: str,
    gpu_tier: str,
    params_b: float,
    estimated_tokens: int,
    elapsed_seconds: float,
) -> None:
    """Record a completed non-mock stage for future throughput calibration."""
    if elapsed_seconds <= 1.0 or estimated_tokens <= 0:
        return
    records = load_run_benchmarks()
    records.append({
        "timestamp": utc_now_iso(),
        "adapter": adapter_name,
        "provider": provider_name,
        "gpu_tier": gpu_tier,
        "params_b": round(params_b, 2),
        "estimated_tokens": int(estimated_tokens),
        "elapsed_seconds": round(elapsed_seconds, 2),
    })
    # Keep most recent 100 benchmark entries
    records = records[-100:]
    get_benchmarks_path().write_text(json.dumps(records, indent=2), encoding="utf-8")


def _calibration_factor(
    adapter_name: str,
    provider_name: str,
    gpu_tier: str,
    params_b: float,
    estimated_tokens: int,
    raw_compute_minutes: float,
) -> float:
    """Return a multiplier (~0.5..2.0) from matching historical runs, or 1.0."""
    if raw_compute_minutes <= 0.1 or estimated_tokens <= 0:
        return 1.0
    records = load_run_benchmarks()
    matches = [
        r for r in records
        if r.get("adapter") == adapter_name
        and r.get("provider") == provider_name
        and r.get("gpu_tier") == gpu_tier
        and abs(float(r.get("params_b", 0.0)) - params_b) <= max(1.0, params_b * 0.5)
    ]
    if not matches:
        return 1.0
    ratios: List[float] = []
    for r in matches[-5:]:
        hist_tok = max(1, int(r.get("estimated_tokens", 1)))
        hist_min = float(r.get("elapsed_seconds", 0.0)) / 60.0
        scaled_expected = raw_compute_minutes * (hist_tok / estimated_tokens)
        if scaled_expected > 0.1 and hist_min > 0.05:
            ratios.append(max(0.4, min(2.5, hist_min / scaled_expected)))
    if not ratios:
        return 1.0
    return sum(ratios) / len(ratios)


def estimate_stage_resources(
    adapter_name: str,
    requires_gpu: bool,
    model_id: str,
    model_entry: Optional[ModelEntry],
    preset_cfg: Dict[str, Any],
    dataset_path: str,
    fallback_rows: int = 0,
    tflops_bf16: float = 125.0,
    available_vram_gb: float = 24.0,
    cpu_cores: int = 8,
    smoke_test: bool = False,
    provider_name: str = "local",
    gpu_tier: str = "starter",
    cfg: Optional[EstimatorConfig] = None,
) -> StageEstimate:
    """Estimate min VRAM (GB), min RAM (GB), and duration (minutes) for a stage."""
    cfg = cfg or load_estimator_config()
    params_b = resolve_params_b(model_id, model_entry)
    profiles = cfg.driver_profiles or {}
    profile = dict(profiles.get(adapter_name) or {})

    if not profile:
        if adapter_name == "_mock":
            profile = {"mode": "mock", "vram_gb_per_b": 0.0, "overhead_gb": 0.0, "stage_overhead_minutes": 1.0}
        elif requires_gpu:
            profile = {
                "mode": "qlora",
                "vram_gb_per_b": cfg.qlora_gb_per_b,
                "activation_scale": 1.0,
                "overhead_gb": cfg.cuda_overhead_gb,
                "flops_per_param_token": cfg.flops_per_param_token_qlora,
                "stage_overhead_minutes": cfg.stage_overhead_minutes,
            }
        else:
            profile = {"mode": "prune_cpu", "vram_gb_per_b": 0.0, "ram_gb_per_b": 2.5, "overhead_gb": 4.0, "cpu_minutes_per_b": 1.5, "stage_overhead_minutes": 1.0}

    mode = str(profile.get("mode", "qlora"))
    if mode == "mock":
        return StageEstimate(min_vram_gb=0.0, min_ram_gb=1.0, estimated_minutes=1, estimated_tokens=0)

    epochs = max(1, int(preset_cfg.get("epochs", 3)))
    lora_r = max(8, int(preset_cfg.get("lora_r", 64)))
    max_seq_len = max(512, int(preset_cfg.get("max_seq_len", 4096)))
    ds = inspect_dataset_stats(dataset_path, fallback_rows=fallback_rows, cfg=cfg)

    if smoke_test:
        eff_rows = min(ds.row_count, 20)
        eff_epochs = 1
        eff_seq = min(max_seq_len, 1024)
    else:
        eff_rows = ds.row_count
        eff_epochs = epochs
        eff_seq = max_seq_len

    eff_tokens_per_row = min(eff_seq, ds.avg_tokens_per_row)
    total_tokens = eff_rows * eff_tokens_per_row * eff_epochs
    overhead_min = float(profile.get("stage_overhead_minutes", cfg.stage_overhead_minutes))

    # --- Min VRAM & RAM estimation ---
    if mode == "qlora":
        gb_per_b = float(profile.get("vram_gb_per_b", cfg.qlora_gb_per_b))
        act_scale = float(profile.get("activation_scale", 1.0))
        overhead_gb = float(profile.get("overhead_gb", cfg.cuda_overhead_gb))
        act_gb = cfg.activation_coeff * eff_seq * math.sqrt(max(0.1, params_b)) * act_scale
        lora_gb = cfg.lora_r_gb_coeff * lora_r
        min_vram = round(params_b * gb_per_b + act_gb + lora_gb + overhead_gb, 1)
        min_ram = round(max(8.0, params_b * 2.5 + 4.0), 1)
    elif mode == "full_sft":
        gb_per_b = float(profile.get("vram_gb_per_b", cfg.full_sft_gb_per_b))
        act_scale = float(profile.get("activation_scale", 1.25))
        overhead_gb = float(profile.get("overhead_gb", 4.0))
        act_gb = cfg.activation_coeff * eff_seq * math.sqrt(max(0.1, params_b)) * act_scale
        min_vram = round(params_b * gb_per_b + act_gb + overhead_gb, 1)
        min_ram = round(max(16.0, params_b * 4.0 + 8.0), 1)
    elif mode == "distill":
        # Offline mode when <48 GB, Online mode (teacher + student) when >=48 GB
        overhead_gb = float(profile.get("overhead_gb", 2.5))
        if available_vram_gb > 0 and available_vram_gb < 48.0:
            min_vram = round(params_b * 2.0 + 2.0, 1)
        else:
            # Assume teacher is ~2x student or at least 7B
            teacher_b = max(params_b * 2.0, 7.0)
            min_vram = round((teacher_b * 2.0) + (params_b * 2.2) + overhead_gb, 1)
        min_ram = round(max(16.0, params_b * 3.5 + 8.0), 1)
    elif mode == "prune_gpu":
        gb_per_b = float(profile.get("vram_gb_per_b", 2.5))
        overhead_gb = float(profile.get("overhead_gb", 2.0))
        min_vram = round(params_b * gb_per_b + overhead_gb, 1)
        min_ram = round(max(16.0, params_b * 3.0 + 4.0), 1)
    elif mode == "prune_cpu":
        ram_per_b = float(profile.get("ram_gb_per_b", 2.5))
        overhead_gb = float(profile.get("overhead_gb", 4.0))
        min_vram = 0.0
        min_ram = round(max(8.0, params_b * ram_per_b + overhead_gb), 1)
    elif mode == "quant_calib":
        gb_per_b = float(profile.get("vram_gb_per_b", cfg.quant_gb_per_b))
        overhead_gb = float(profile.get("overhead_gb", cfg.cuda_overhead_gb))
        min_vram = round(params_b * gb_per_b + overhead_gb, 1)
        min_ram = round(max(8.0, params_b * 2.5 + 4.0), 1)
    else:
        min_vram = round(params_b * cfg.qlora_gb_per_b + cfg.cuda_overhead_gb, 1)
        min_ram = round(max(8.0, params_b * 2.5 + 4.0), 1)

    # --- Duration estimation ---
    if smoke_test:
        return StageEstimate(
            min_vram_gb=min_vram,
            min_ram_gb=min_ram,
            estimated_minutes=max(1, int(round(overhead_min))),
            estimated_tokens=total_tokens,
        )

    eff_tflops = max(2.0, tflops_bf16) * max(0.05, cfg.default_mfu)
    if mode == "prune_cpu":
        cpu_scale = max(0.25, 8.0 / max(1, cpu_cores))
        compute_min = params_b * float(profile.get("cpu_minutes_per_b", 1.5)) * cpu_scale
    elif mode == "quant_calib":
        calib_samples = float(profile.get("calib_samples", 128))
        base_min_per_b = float(profile.get("minutes_per_b_at_100tflops", 0.9))
        compute_min = params_b * base_min_per_b * (calib_samples / 128.0) * (100.0 / max(10.0, tflops_bf16))
    else:
        flops_pt = float(profile.get("flops_per_param_token", cfg.flops_per_param_token_qlora))
        if mode == "prune_gpu":
            calib_samples = float(profile.get("calib_samples", 256))
            eff_tokens = min(total_tokens, int(calib_samples * eff_tokens_per_row))
        else:
            eff_tokens = total_tokens
        # FLOPs = flops_pt * (params_b * 1e9) * eff_tokens
        # TFLOPS = eff_tflops * 1e12 FLOPs/sec => seconds = (flops_pt * params_b * eff_tokens) / (eff_tflops * 1000)
        compute_sec = (flops_pt * params_b * eff_tokens) / (eff_tflops * 1000.0)
        compute_min = compute_sec / 60.0

    cal = _calibration_factor(adapter_name, provider_name, gpu_tier, params_b, total_tokens, compute_min)
    total_min = max(1, int(math.ceil(overhead_min + compute_min * cal)))
    return StageEstimate(
        min_vram_gb=min_vram,
        min_ram_gb=min_ram,
        estimated_minutes=total_min,
        estimated_tokens=total_tokens,
    )

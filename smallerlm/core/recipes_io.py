"""Secret-free .smallerlm.json Recipe export and import."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from smallerlm.config.schema import DatasetRecipeConfig, ProjectConfig, RecipeBundle
from smallerlm.core.state import utc_now_iso

_SECRET_KEY_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
]

_FORBIDDEN_FIELDS = {"api_key", "token", "secret", "password", "hf_token", "ssh_key"}


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, str):
        cleaned = val
        for pat in _SECRET_KEY_PATTERNS:
            cleaned = pat.sub("[REDACTED_SECRET]", cleaned)
        return cleaned
    if isinstance(val, list):
        return [_sanitize_value(v) for v in val]
    if isinstance(val, dict):
        out: Dict[str, Any] = {}
        for k, v in val.items():
            if k.lower() in _FORBIDDEN_FIELDS:
                continue
            out[k] = _sanitize_value(v)
        return out
    return val


def build_recipe_from_project(
    project: ProjectConfig,
    adapters: Optional[List[str]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> RecipeBundle:
    eval_summary: Optional[Dict[str, Any]] = None
    if project.eval_report is not None:
        er = project.eval_report
        eval_summary = {
            "teacher_model": er.teacher_model,
            "student_model": er.student_model,
            "teacher_tok_s": er.teacher_tok_s,
            "student_tok_s": er.student_tok_s,
            "speedup_factor": er.speedup_factor,
            "quality_retention_pct": er.quality_retention_pct,
        }

    dr_copy: Optional[DatasetRecipeConfig] = None
    if project.dataset_recipe is not None:
        raw_dr = _sanitize_value(project.dataset_recipe.to_dict())
        # Strip local machine file paths from shareable recipe
        raw_dr["source_files"] = [Path(p).name for p in raw_dr.get("source_files", [])]
        dr_copy = DatasetRecipeConfig.from_dict(raw_dr)

    used_adapters = adapters or [r.adapter_name for r in project.stage_results] or []

    return RecipeBundle(
        name=project.name,
        goal_id=project.goal_id,
        base_model_id=project.base_model_id or "Qwen/Qwen3-4B",
        quality_preset=project.quality_preset,
        target_runtime=project.target_runtime,
        adapters=used_adapters,
        hyperparameters=_sanitize_value(hyperparameters or {}),
        dataset_recipe=dr_copy,
        eval_summary=eval_summary,
        created_at=utc_now_iso(),
    )


def export_recipe(
    project: ProjectConfig,
    dest_path: str | Path,
    adapters: Optional[List[str]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Path:
    recipe = build_recipe_from_project(project, adapters=adapters, hyperparameters=hyperparameters)
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_value(recipe.to_dict())
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def import_recipe(src_path: str | Path) -> RecipeBundle:
    src = Path(src_path)
    data = json.loads(src.read_text(encoding="utf-8"))
    return RecipeBundle.from_dict(_sanitize_value(data))


def apply_recipe_to_project(recipe: RecipeBundle, project: ProjectConfig) -> ProjectConfig:
    project.name = recipe.name or project.name
    project.goal_id = recipe.goal_id or project.goal_id
    project.base_model_id = recipe.base_model_id or "Qwen/Qwen3-4B"
    project.quality_preset = recipe.quality_preset or "balanced"
    project.target_runtime = recipe.target_runtime or "GGUF / Ollama"
    if recipe.dataset_recipe is not None:
        project.dataset_recipe = recipe.dataset_recipe
    project.updated_at = utc_now_iso()
    return project

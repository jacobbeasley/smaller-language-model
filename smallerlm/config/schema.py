"""Typed dataclasses and serialization helpers for SmallerLanguageModel."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelEntry:
    id: str = "Qwen/Qwen3-4B"
    label: str = "Qwen/Qwen3-4B (Recommended Starter)"
    gguf_repo: str = "Qwen/Qwen3-4B-GGUF"
    gguf_quant: str = "Q4_K_M"
    params_b: float = 4.0
    license: str = "Apache-2.0"
    gated: bool = False
    arch_type: str = "dense_transformer"
    native_context: int = 32768
    max_context_yarn: int = 131072
    tool_calling: bool = True
    thinking_modes: bool = True
    vram_qlora_gb: int = 12
    gguf_size_gb: float = 2.5
    tier: str = "recommended_default"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelEntry":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class HardwareProfile:
    os_name: str = ""
    arch: str = ""
    cpu_cores: int = 1
    ram_gb: float = 8.0
    disk_free_gb: float = 20.0
    gpus: List[Dict[str, Any]] = field(default_factory=list)
    total_vram_gb: float = 0.0
    has_docker: bool = False
    has_uv: bool = False
    has_hf_cli: bool = False
    has_ollama: bool = False
    has_llama_server: bool = False
    has_vllm: bool = False
    is_mock: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class DatasetRecipeConfig:
    recipe_type: str = "domain_series"  # domain_series | docs_to_qa | dpo_pairs | mcp_traces
    domain_description: str = ""
    seed_examples: List[str] = field(default_factory=list)
    source_files: List[str] = field(default_factory=list)
    target_rows: int = 100
    generator_model: str = "openai/gpt-4o-mini"
    judge_model: str = "openai/gpt-4o-mini"
    enable_judge: bool = True
    min_judge_score: float = 3.5
    scrub_pii: bool = True
    hard_budget_usd: float = 5.0
    output_format: str = "chatml"  # chatml | sharegpt | dpo | nemo
    system_prompt: str = "You are a helpful, accurate assistant."
    topic_prompt: str = ""
    instruction_prompt: str = ""
    response_prompt: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetRecipeConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ComputeSpec:
    provider: str = "local"  # local | hf_jobs | modal | runpod | skypilot | ssh
    gpu_tier: str = "starter"  # starter | pro | powerhouse
    timeout_minutes: int = 60
    smoke_test: bool = False
    use_docker: bool = False
    ssh_host: str = ""
    ssh_user: str = ""
    ssh_port: int = 22
    ssh_workdir: str = "~/smallerlm_runs"
    daemon_id: str = ""
    daemon_url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComputeSpec":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EstimatorConfig:
    qlora_gb_per_b: float = 0.65
    full_sft_gb_per_b: float = 12.0
    quant_gb_per_b: float = 2.0
    cuda_overhead_gb: float = 2.0
    activation_coeff: float = 0.0004
    lora_r_gb_coeff: float = 0.01
    flops_per_param_token_qlora: float = 3.0
    flops_per_param_token_full: float = 6.0
    default_mfu: float = 0.30
    multi_gpu_scaling_efficiency: float = 0.85
    stage_overhead_minutes: float = 2.0
    chars_per_token: float = 4.0
    default_tokens_per_row: int = 256
    default_rows: int = 500
    estimate_variance_pct: float = 0.25
    undersize_vram_margin: float = 0.90
    oversize_vram_threshold: float = 0.75
    oversize_cost_ratio: float = 1.5
    timeout_warning_ratio: float = 0.90
    modal_container_overhead_hourly_usd: float = 0.10
    driver_profiles: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    gpu_tflops_patterns: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EstimatorConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class StageBundle:
    stage_id: str
    stage_name: str
    adapter_name: str
    env_name: str
    command: List[str]
    files: Dict[str, str] = field(default_factory=dict)  # relative_path -> content
    docker_image: str = ""
    input_model: str = ""
    output_dir: str = ""
    requires_gpu: bool = True
    estimated_minutes: int = 10
    min_vram_gb: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StageBundle":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class StageResult:
    stage_id: str
    stage_name: str
    adapter_name: str
    provider_name: str
    status: str = "pending"  # pending | running | completed | failed | cancelled
    elapsed_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    output_path: str = ""
    dashboard_url: str = ""
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StageResult":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EvalMetricRow:
    prompt: str
    expected: str
    teacher_output: str
    student_output: str
    teacher_tok_s: float = 0.0
    student_tok_s: float = 0.0
    teacher_ttft_ms: float = 0.0
    student_ttft_ms: float = 0.0
    retention_score: float = 100.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalMetricRow":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EvalReport:
    teacher_model: str
    student_model: str
    num_samples: int = 0
    teacher_tok_s: float = 0.0
    student_tok_s: float = 0.0
    speedup_factor: float = 1.0
    teacher_ttft_ms: float = 0.0
    student_ttft_ms: float = 0.0
    teacher_size_gb: float = 0.0
    student_size_gb: float = 0.0
    quality_retention_pct: float = 0.0
    created_at: str = ""
    rows: List[EvalMetricRow] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalReport":
        rows = [EvalMetricRow.from_dict(r) for r in data.get("rows", [])]
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "rows"}
        return cls(**valid, rows=rows)


@dataclass
class ProjectConfig:
    name: str = "My Custom SmallerLM"
    goal_id: str = "teach_data"
    base_model_id: str = "Qwen/Qwen3-4B"
    dataset_path: str = ""
    val_dataset_path: str = ""
    output_dir: str = ""
    quality_preset: str = "max_quality"
    target_runtime: str = "GGUF / Ollama"
    compute_mode: str = "auto"  # local | cloud | hybrid | auto
    compute_spec: ComputeSpec = field(default_factory=ComputeSpec)
    engine_overrides: Dict[str, str] = field(default_factory=dict)
    stage_compute_overrides: Dict[str, str] = field(default_factory=dict)
    dataset_recipe: Optional[DatasetRecipeConfig] = None
    stage_results: List[StageResult] = field(default_factory=list)
    eval_report: Optional[EvalReport] = None
    created_at: str = ""
    updated_at: str = ""
    project_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "goal_id": self.goal_id,
            "base_model_id": self.base_model_id,
            "dataset_path": self.dataset_path,
            "val_dataset_path": self.val_dataset_path,
            "output_dir": self.output_dir,
            "quality_preset": self.quality_preset,
            "target_runtime": self.target_runtime,
            "compute_mode": self.compute_mode,
            "compute_spec": self.compute_spec.to_dict(),
            "engine_overrides": dict(self.engine_overrides),
            "stage_compute_overrides": dict(self.stage_compute_overrides),
            "dataset_recipe": self.dataset_recipe.to_dict() if self.dataset_recipe else None,
            "stage_results": [r.to_dict() for r in self.stage_results],
            "eval_report": self.eval_report.to_dict() if self.eval_report else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "project_file": self.project_file,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectConfig":
        cs = ComputeSpec.from_dict(data.get("compute_spec") or {})
        dr_raw = data.get("dataset_recipe")
        dr = DatasetRecipeConfig.from_dict(dr_raw) if dr_raw else None
        sr = [StageResult.from_dict(r) for r in data.get("stage_results", [])]
        er_raw = data.get("eval_report")
        er = EvalReport.from_dict(er_raw) if er_raw else None
        return cls(
            name=data.get("name", "My Custom SmallerLM"),
            goal_id=data.get("goal_id", "teach_data"),
            base_model_id=data.get("base_model_id", "Qwen/Qwen3-4B"),
            dataset_path=data.get("dataset_path", ""),
            val_dataset_path=data.get("val_dataset_path", ""),
            output_dir=data.get("output_dir", ""),
            quality_preset=data.get("quality_preset", "max_quality"),
            target_runtime=data.get("target_runtime", "GGUF / Ollama"),
            compute_mode=data.get("compute_mode", "auto"),
            compute_spec=cs,
            engine_overrides=dict(data.get("engine_overrides") or {}),
            stage_compute_overrides=dict(data.get("stage_compute_overrides") or {}),
            dataset_recipe=dr,
            stage_results=sr,
            eval_report=er,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            project_file=data.get("project_file", ""),
        )


@dataclass
class RecipeBundle:
    schema_version: str = "1.0"
    app: str = "smallerlm"
    name: str = ""
    goal_id: str = "teach_data"
    base_model_id: str = "Qwen/Qwen3-4B"
    quality_preset: str = "max_quality"
    target_runtime: str = "GGUF / Ollama"
    adapters: List[str] = field(default_factory=list)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    dataset_recipe: Optional[DatasetRecipeConfig] = None
    eval_summary: Optional[Dict[str, Any]] = None
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "app": self.app,
            "name": self.name,
            "goal_id": self.goal_id,
            "base_model_id": self.base_model_id,
            "quality_preset": self.quality_preset,
            "target_runtime": self.target_runtime,
            "adapters": list(self.adapters),
            "hyperparameters": dict(self.hyperparameters),
            "dataset_recipe": self.dataset_recipe.to_dict() if self.dataset_recipe else None,
            "eval_summary": dict(self.eval_summary) if self.eval_summary else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RecipeBundle":
        dr_raw = data.get("dataset_recipe")
        dr = DatasetRecipeConfig.from_dict(dr_raw) if dr_raw else None
        return cls(
            schema_version=data.get("schema_version", "1.0"),
            app=data.get("app", "smallerlm"),
            name=data.get("name", "Shared SmallerLM Recipe"),
            goal_id=data.get("goal_id", "teach_data"),
            base_model_id=data.get("base_model_id", "Qwen/Qwen3-4B"),
            quality_preset=data.get("quality_preset", "max_quality"),
            target_runtime=data.get("target_runtime", "GGUF / Ollama"),
            adapters=list(data.get("adapters") or []),
            hyperparameters=dict(data.get("hyperparameters") or {}),
            dataset_recipe=dr,
            eval_summary=dict(data["eval_summary"]) if data.get("eval_summary") else None,
            created_at=data.get("created_at", ""),
        )

"""MCP-Compatible Streamable HTTP (JSON-RPC 2.0) API for SmallerLanguageModel Daemon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle
from smallerlm.core.daemon.job_manager import DaemonJobManager
from smallerlm.core.daemon.registry import RemoteDaemonStore
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.env_manager import get_all_env_specs
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.recipes_io import apply_recipe_to_project, export_recipe, import_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.state import AppState


MCP_PROTOCOL_VERSION = "2025-03-26"


MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_daemon_status",
        "description": "Return daemon health, mock mode, active serving URL, and job summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_hardware",
        "description": "Return detected CPU, RAM, disk, GPU/VRAM, and runtime capabilities on this node.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_drivers",
        "description": "List available operation, compute, and serving drivers.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_environments",
        "description": "List isolated Python environments and their installation status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_models",
        "description": "List curated starter models and locally built models.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_hf_models",
        "description": "Search Hugging Face Hub models by query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (e.g. 'Qwen3')"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_project",
        "description": "Get the active ProjectConfig JSON.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "update_project",
        "description": "Update fields on the active ProjectConfig (goal_id, base_model_id, dataset_path, quality_preset, compute_mode, compute_spec, stage_compute_overrides, etc.).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "updates": {"type": "object", "description": "Key/value updates for ProjectConfig"},
            },
            "required": ["updates"],
        },
    },
    {
        "name": "export_recipe",
        "description": "Export a secret-free .smallerlm.json recipe from the active project.",
        "inputSchema": {
            "type": "object",
            "properties": {"dest_path": {"type": "string"}},
            "required": ["dest_path"],
        },
    },
    {
        "name": "load_recipe",
        "description": "Load a .smallerlm.json recipe into the active project.",
        "inputSchema": {
            "type": "object",
            "properties": {"recipe_path": {"type": "string"}},
            "required": ["recipe_path"],
        },
    },
    {
        "name": "list_remote_daemons",
        "description": "List all registered remote daemon runner nodes.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "register_remote_daemon",
        "description": "Register or update a remote smallerlm daemon runner node.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "url": {"type": "string", "description": "e.g. http://192.168.1.50:8765"},
                "api_key": {"type": "string", "description": "Optional API key stored in SecretStore"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "url"],
        },
    },
    {
        "name": "check_remote_daemon",
        "description": "Ping a remote daemon node and refresh its online status & hardware profile.",
        "inputSchema": {
            "type": "object",
            "properties": {"node_id": {"type": "string"}},
            "required": ["node_id"],
        },
    },
    {
        "name": "plan_pipeline",
        "description": "Build a multi-stage PipelinePlan for the active (or provided) ProjectConfig.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "object", "description": "Optional ProjectConfig override"},
            },
        },
    },
    {
        "name": "run_pipeline",
        "description": "Asynchronously start a full multi-stage pipeline job across configured local/remote/cloud runners.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "object", "description": "Optional ProjectConfig override"},
            },
        },
    },
    {
        "name": "run_stage",
        "description": "Submit a single StageBundle to run asynchronously on this daemon.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle": {"type": "object"},
                "compute_spec": {"type": "object"},
            },
            "required": ["bundle"],
        },
    },
    {
        "name": "list_jobs",
        "description": "List all daemon jobs (queued, running, completed, failed, cancelled).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_job_status",
        "description": "Get status, result, and output_path for a daemon job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "get_job_logs",
        "description": "Read incremental log lines for a daemon job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "offset": {"type": "integer", "default": 0},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "cancel_job",
        "description": "Cancel a running or queued daemon job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "generate_synthetic_dataset",
        "description": "Generate, PII-scrub, audit, and 90/10 split a synthetic dataset using Dataset Studio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "DatasetRecipeConfig fields"},
                "out_dir": {"type": "string"},
            },
            "required": ["recipe"],
        },
    },
    {
        "name": "run_evaluation",
        "description": "Run Before vs. After evaluation scorecard between teacher and student models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "teacher_model": {"type": "string"},
                "student_model": {"type": "string"},
                "val_jsonl_path": {"type": "string"},
            },
            "required": ["teacher_model", "student_model"],
        },
    },
    {
        "name": "start_model_server",
        "description": "Start a local OpenAI-compatible serving backend (_mock, ollama, llama_server, vllm).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend_id": {"type": "string", "default": "_mock"},
                "model_id": {"type": "string", "default": "Qwen/Qwen3-4B"},
                "port": {"type": "integer"},
            },
        },
    },
    {
        "name": "stop_model_server",
        "description": "Stop the currently active local model serving backend.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "chat_with_model",
        "description": "Send a chat turn to the active serving backend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "model": {"type": "string"},
                "thinking_mode": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
]


class MCPApiRouter:
    """Handles MCP JSON-RPC 2.0 requests for the SmallerLanguageModel daemon."""

    def __init__(
        self,
        state: AppState,
        jobs: DaemonJobManager,
        registry: RemoteDaemonStore,
        server_mgr: LocalServerManager,
    ) -> None:
        self.state = state
        self.jobs = jobs
        self.registry = registry
        self.server_mgr = server_mgr
        self._env_mgr = EnvManager()

    def _tool_handlers(self) -> Dict[str, Callable[[Dict[str, Any]], Any]]:
        return {
            "get_daemon_status": lambda _a: {
                "status": "ok",
                "mock_mode": self.state.mock_mode,
                "active_inference_url": self.server_mgr.active_url or self.state.active_inference_url,
                "active_inference_backend": self.server_mgr.backend,
                "job_count": len(self.jobs.list_jobs()),
            },
            "get_hardware": lambda _a: self.state.hardware.to_dict(),
            "list_drivers": lambda _a: {
                "operations": [m.id for m in OPERATION_FACTORY.manifests(include_mock=self.state.mock_mode)],
                "compute": [m.id for m in COMPUTE_FACTORY.manifests(include_mock=self.state.mock_mode)],
                "serving": [m.id for m in SERVING_FACTORY.manifests(include_mock=self.state.mock_mode)],
            },
            "list_environments": lambda _a: [
                {
                    "name": s.name,
                    "tier": s.tier,
                    "installed": self._env_mgr.probe_env(s.name).get("status") == "installed",
                }
                for s in get_all_env_specs().values()
            ],
            "list_models": lambda _a: {
                "starter_models": [m.to_dict() for m in self.state.models],
                "local_models": list(self.state.local_models),
            },
            "search_hf_models": lambda a: HFHubClient().search_models(
                str(a["query"]),
                limit=int(a.get("limit", 10)),
                mock=self.state.mock_mode,
            ),
            "get_project": lambda _a: self.state.project.to_dict(),
            "update_project": self._handle_update_project,
            "export_recipe": lambda a: {
                "recipe_path": str(export_recipe(self.state.project, a["dest_path"]))
            },
            "load_recipe": self._handle_load_recipe,
            "list_remote_daemons": lambda _a: [n.to_dict() for n in self.registry.list_nodes()],
            "register_remote_daemon": lambda a: self.registry.upsert_node(
                name=str(a["name"]),
                url=str(a["url"]),
                api_key=a.get("api_key"),
                tags=a.get("tags"),
            ).to_dict(),
            "check_remote_daemon": lambda a: self.registry.ping_node(str(a["node_id"])).to_dict(),
            "plan_pipeline": self._handle_plan_pipeline,
            "run_pipeline": self._handle_run_pipeline,
            "run_stage": self._handle_run_stage,
            "list_jobs": lambda _a: self.jobs.list_jobs(),
            "get_job_status": self._handle_get_job_status,
            "get_job_logs": lambda a: self.jobs.get_logs(str(a["job_id"]), int(a.get("offset", 0))),
            "cancel_job": lambda a: self.jobs.cancel_job(str(a["job_id"])),
            "generate_synthetic_dataset": lambda a: self.jobs.run_datagen_sync(
                dict(a["recipe"]),
                out_dir=a.get("out_dir"),
            ),
            "run_evaluation": lambda a: self.jobs.run_eval_sync(
                teacher_model=str(a["teacher_model"]),
                student_model=str(a["student_model"]),
                val_jsonl_path=str(a.get("val_jsonl_path", "")),
                teacher_url=str(a.get("teacher_url", "")),
                student_url=str(a.get("student_url", "")),
            ),
            "start_model_server": self._handle_start_server,
            "stop_model_server": self._handle_stop_server,
            "chat_with_model": self._handle_chat,
        }

    def _handle_update_project(self, args: Dict[str, Any]) -> Dict[str, Any]:
        updates = dict(args.get("updates") or {})
        if "compute_spec" in updates and isinstance(updates["compute_spec"], dict):
            updates["compute_spec"] = ComputeSpec.from_dict(updates["compute_spec"])
        proj = self.state.update_project(**updates)
        return proj.to_dict()

    def _handle_load_recipe(self, args: Dict[str, Any]) -> Dict[str, Any]:
        recipe = import_recipe(Path(str(args["recipe_path"])))
        proj = apply_recipe_to_project(recipe, self.state.project)
        self.state.set_project(proj)
        return proj.to_dict()

    def _handle_plan_pipeline(self, args: Dict[str, Any]) -> Dict[str, Any]:
        proj_data = args.get("project")
        proj = ProjectConfig.from_dict(proj_data) if isinstance(proj_data, dict) else self.state.project
        plan = build_pipeline_plan(proj, self.state.hardware, self.state.get_model_entry(proj.base_model_id))
        return {
            "compute_summary": plan.compute_summary,
            "total_estimated_cost_usd": plan.total_estimated_cost_usd,
            "total_estimated_minutes": plan.total_estimated_minutes,
            "max_min_vram_gb": plan.max_min_vram_gb,
            "recommended_gpu_tier": plan.recommended_gpu_tier,
            "warnings": plan.warnings,
            "stages": [
                {
                    "stage_id": s.bundle.stage_id,
                    "stage_name": s.bundle.stage_name,
                    "adapter": s.adapter.name,
                    "provider": s.provider.name,
                    "daemon_id": s.compute_spec.daemon_id,
                    "estimated_minutes": s.bundle.estimated_minutes,
                    "min_vram_gb": s.bundle.min_vram_gb,
                    "estimated_cost_usd": s.estimated_cost_usd,
                }
                for s in plan.stages
            ],
        }

    def _handle_run_pipeline(self, args: Dict[str, Any]) -> Dict[str, Any]:
        proj_data = args.get("project")
        proj = ProjectConfig.from_dict(proj_data) if isinstance(proj_data, dict) else self.state.project
        job = self.jobs.submit_pipeline(proj)
        return job.to_dict(include_logs=False)

    def _handle_run_stage(self, args: Dict[str, Any]) -> Dict[str, Any]:
        bundle = StageBundle.from_dict(dict(args["bundle"]))
        spec_data = args.get("compute_spec")
        spec = ComputeSpec.from_dict(spec_data) if isinstance(spec_data, dict) else None
        job = self.jobs.submit_stage(bundle, spec=spec)
        return job.to_dict(include_logs=False)

    def _handle_get_job_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        job = self.jobs.get_job(str(args["job_id"]))
        if job is None:
            raise KeyError(f"Unknown job '{args['job_id']}'")
        return job.to_dict(include_logs=False)

    def _handle_start_server(self, args: Dict[str, Any]) -> Dict[str, Any]:
        backend = str(args.get("backend_id") or ("_mock" if self.state.mock_mode else "ollama"))
        model_id = str(args.get("model_id") or self.state.project.base_model_id)
        port = int(args["port"]) if args.get("port") else None
        url = self.server_mgr.start_backend(backend, model_id, port=port)
        self.state.active_inference_url = url
        self.state.active_inference_model = model_id
        return {"url": url, "backend": backend, "model_id": model_id}

    def _handle_stop_server(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        self.server_mgr.stop()
        self.state.active_inference_url = ""
        return {"stopped": True}

    def _handle_chat(self, args: Dict[str, Any]) -> Dict[str, Any]:
        url = self.server_mgr.active_url or self.state.active_inference_url
        if not url:
            backend = "_mock" if self.state.mock_mode else "ollama"
            url = self.server_mgr.start_backend(backend, self.state.project.base_model_id)
            self.state.active_inference_url = url
        model = str(args.get("model") or self.state.active_inference_model or self.state.project.base_model_id)
        resp = run_chat_turn(
            base_url=url,
            model=model,
            messages=[{"role": "user", "content": str(args["prompt"])}],
            thinking_mode=bool(args.get("thinking_mode", False)),
        )
        return {
            "content": resp.content,
            "tokens_per_sec": resp.tokens_per_sec,
            "ttft_ms": resp.ttft_ms,
        }

    def handle_jsonrpc(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {"name": "smallerlm-daemon", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            handlers = self._tool_handlers()
            if name not in handlers:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            try:
                out = handlers[name](args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Error executing '{name}': {exc}"}],
                    },
                }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {"uri": "smallerlm://project/current", "name": "Current Project", "mimeType": "application/json"},
                        {"uri": "smallerlm://hardware", "name": "Node Hardware Profile", "mimeType": "application/json"},
                        {"uri": "smallerlm://daemons", "name": "Registered Remote Daemons", "mimeType": "application/json"},
                        {"uri": "smallerlm://jobs", "name": "Daemon Jobs", "mimeType": "application/json"},
                    ]
                },
            }

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            resource_map = {
                "smallerlm://project/current": lambda: self.state.project.to_dict(),
                "smallerlm://hardware": lambda: self.state.hardware.to_dict(),
                "smallerlm://daemons": lambda: [n.to_dict() for n in self.registry.list_nodes()],
                "smallerlm://jobs": lambda: self.jobs.list_jobs(),
            }
            if uri not in resource_map:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(resource_map[uri](), indent=2),
                        }
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

"""Stdlib-only CLI for SmallerLanguageModel (`smallerlm`) exposing all drivers and workflows."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import ComputeSpec, DatasetRecipeConfig, ProjectConfig
from smallerlm.core.daemon.registry import RemoteDaemonStore
from smallerlm.core.daemon.server import DaemonConfig, DaemonServer, resolve_daemon_auth
from smallerlm.core.dataset_studio.auditor import audit_and_filter_rows
from smallerlm.core.dataset_studio.formatter import split_and_export
from smallerlm.core.dataset_studio.litellm_worker import generate_dataset
from smallerlm.core.drivers import (
    COMPUTE_FACTORY,
    DriverManifest,
    OPERATION_FACTORY,
    SERVING_FACTORY,
)
from smallerlm.core.env_manager import EnvManager, get_all_env_specs
from smallerlm.core.eval.evaluator import render_scorecard_markdown, run_evaluation
from smallerlm.core.hardware import detect_hardware
from smallerlm.core.hf_hub import HFHubClient
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.mcp.client import MCPClient
from smallerlm.core.mcp.config_store import MCPConfigStore
from smallerlm.core.recipes_io import apply_recipe_to_project, export_recipe, import_recipe
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.runner import PipelineRunner
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState, get_app_home, load_defaults


def _emit(data: Any, as_json: bool, human_fn: Optional[Callable[[Any], None]] = None) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str), flush=True)
    elif human_fn is not None:
        human_fn(data)
    else:
        print(json.dumps(data, indent=2, default=str), flush=True)


def _emit_error(message: str, as_json: bool, code: int = 1) -> int:
    if as_json:
        print(json.dumps({"error": message}, indent=2), file=sys.stdout, flush=True)
    else:
        print(f"Error: {message}", file=sys.stderr, flush=True)
    return code


def _log_stream(as_json: bool) -> Callable[[str], None]:
    stream = sys.stderr if as_json else sys.stdout
    return lambda msg: print(msg, file=stream, flush=True)


def _mcp_call(daemon_url: str, api_key: str, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
    url = daemon_url.rstrip("/") + "/mcp"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments or {}},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Daemon HTTP {exc.code}: {detail}") from exc
    if "error" in body:
        err = body["error"]
        raise RuntimeError(f"Daemon RPC error: {err.get('message', err)}")
    result = body.get("result", {})
    content = result.get("content", [])
    text_val: Optional[str] = None
    if content and isinstance(content, list) and isinstance(content[0], dict) and "text" in content[0]:
        text_val = str(content[0]["text"])
    if isinstance(result, dict) and result.get("isError"):
        raise RuntimeError(text_val or f"Daemon tool '{tool_name}' returned an error.")
    if text_val is not None:
        try:
            return json.loads(text_val)
        except json.JSONDecodeError:
            return text_val
    return result


def _normalize_preset(preset: str) -> str:
    aliases = {"fast": "fast_draft", "quality": "max_quality"}
    return aliases.get(preset, preset)


def _load_state(args: argparse.Namespace, *, allow_missing: bool = False) -> AppState:
    state = AppState(mock_mode=bool(getattr(args, "mock", False)))
    state.set_hardware(detect_hardware(mock=state.mock_mode))
    proj_path = getattr(args, "project", "") or ""
    if proj_path:
        p = Path(proj_path)
        if p.exists():
            state.load_project(p)
        elif not allow_missing:
            raise FileNotFoundError(f"Project file not found: {proj_path}")
    return state


def _save_project_if_set(state: AppState, args: argparse.Namespace) -> None:
    proj_path = getattr(args, "project", "") or state.project.project_file or ""
    if proj_path:
        state.save_project(proj_path)


def _manifest_to_dict(m: DriverManifest) -> Dict[str, Any]:
    return {
        "id": m.id,
        "display_name": m.display_name,
        "category": m.category,
        "description": m.description,
        "experimental": m.experimental,
        "priority": m.priority,
        "stage_order": m.stage_order,
        "mock_only": m.mock_only,
        "operations": m.operations,
        "supported_goals": m.supported_goals,
        "requires_dense_arch": m.requires_dense_arch,
        "requires_gpu": m.requires_gpu,
        "supports_gguf_export": m.supports_gguf_export,
        "docker_image": m.docker_image,
        "env_name": m.env_name,
        "env_tier": m.env_tier,
        "env_packages": m.env_packages,
        "cli_binary": m.cli_binary,
        "probe_import": m.probe_import,
        "auth_env_vars": m.auth_env_vars,
        "gpu_tiers": m.gpu_tiers,
        "supports_gguf": m.supports_gguf,
        "supports_safetensors": m.supports_safetensors,
        "supports_tool_calling": m.supports_tool_calling,
        "default_port": m.default_port,
    }


def _find_driver_manifest(driver_id: str, category: str = "", include_mock: bool = False) -> DriverManifest:
    factories = {
        "operations": OPERATION_FACTORY,
        "compute": COMPUTE_FACTORY,
        "serving": SERVING_FACTORY,
    }
    search_cats = [category] if category in factories else ["operations", "compute", "serving"]
    for cat in search_cats:
        factories[cat].discover()
        m = factories[cat].get_manifest(driver_id)
        if m is not None and (include_mock or not m.mock_only):
            return m
    raise KeyError(f"Unknown driver '{driver_id}'" + (f" in category '{category}'" if category else ""))


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _cmd_hardware(args: argparse.Namespace) -> int:
    if args.daemon_url:
        data = _mcp_call(args.daemon_url, args.api_key, "get_hardware")
    else:
        data = detect_hardware(mock=args.mock).to_dict()

    def _human(d: Dict[str, Any]) -> None:
        print(f"OS / Arch  : {d.get('os_name')} ({d.get('arch')})")
        print(f"CPU / RAM  : {d.get('cpu_cores')} cores | {d.get('ram_gb', 0):.1f} GB RAM | {d.get('disk_free_gb', 0):.1f} GB disk free")
        gpus = d.get("gpus") or []
        if gpus:
            for g in gpus:
                print(f"GPU        : {g.get('name', 'GPU')} ({g.get('vram_gb', 0)} GB VRAM)")
        else:
            print("GPU        : None detected")
        tools = [
            k.replace("has_", "")
            for k in ("has_uv", "has_docker", "has_hf_cli", "has_ollama", "has_llama_server", "has_vllm")
            if d.get(k)
        ]
        print(f"Runtimes   : {', '.join(tools) if tools else 'none detected'}")

    _emit(data, args.json, _human)
    return 0


def _cmd_drivers(args: argparse.Namespace) -> int:
    sub = args.drivers_cmd
    include_mock = bool(args.mock)

    if sub == "list":
        if args.daemon_url:
            data = _mcp_call(args.daemon_url, args.api_key, "list_drivers")
            _emit(data, args.json)
            return 0
        cats = [args.category] if args.category else ["operations", "compute", "serving"]
        factory_map = {
            "operations": OPERATION_FACTORY,
            "compute": COMPUTE_FACTORY,
            "serving": SERVING_FACTORY,
        }
        out: Dict[str, List[Dict[str, Any]]] = {}
        for cat in cats:
            manifests = factory_map[cat].manifests(include_mock=include_mock)
            if args.goal and cat == "operations":
                manifests = [m for m in manifests if args.goal in m.supported_goals]
            out[cat] = [_manifest_to_dict(m) for m in manifests]

        def _human(d: Dict[str, List[Dict[str, Any]]]) -> None:
            for cat, items in d.items():
                print(f"\n[{cat.upper()}] ({len(items)})")
                for m in items:
                    extra = ""
                    if cat == "operations":
                        extra = f"goals={','.join(m['supported_goals']) or '-'} gpu={m['requires_gpu']}"
                    elif cat == "compute":
                        tiers = ",".join((m.get("gpu_tiers") or {}).keys())
                        extra = f"tiers={tiers or 'local'}"
                    elif cat == "serving":
                        extra = f"gguf={m['supports_gguf']} safetensors={m['supports_safetensors']} port={m['default_port']}"
                    print(f"  {m['id']:<16} {m['display_name']:<32} {extra}")

        _emit(out, args.json, _human)
        return 0

    if sub == "info":
        m = _find_driver_manifest(args.driver_id, category=args.category or "", include_mock=True)
        data = _manifest_to_dict(m)
        _emit(data, args.json)
        return 0

    if sub == "check":
        m = _find_driver_manifest(args.driver_id, category=args.category or "", include_mock=True)
        if m.category == "compute":
            drv = COMPUTE_FACTORY.create(m.id)
            res = {"driver": m.id, "category": m.category, **drv.check_auth()}
        elif m.category == "serving":
            drv = SERVING_FACTORY.create(m.id)
            ok = drv.detect()
            res = {"driver": m.id, "category": m.category, "available": ok, "healthy": drv.health_check() if ok else False}
        else:
            env_mgr = EnvManager()
            if m.env_name:
                probe = env_mgr.probe_env(m.env_name)
                res = {"driver": m.id, "category": m.category, "env_name": m.env_name, **probe}
            else:
                res = {"driver": m.id, "category": m.category, "status": "ready"}
        _emit(res, args.json)
        return 0

    return _emit_error(f"Unknown drivers subcommand: {sub}", args.json)


def _cmd_env(args: argparse.Namespace) -> int:
    sub = args.env_cmd
    if args.daemon_url and sub == "list":
        data = _mcp_call(args.daemon_url, args.api_key, "list_environments")
        _emit(data, args.json)
        return 0

    env_mgr = EnvManager()
    if sub == "list":
        specs = get_all_env_specs()
        items = [
            {
                "name": s.name,
                "tier": s.tier,
                "installed": env_mgr.probe_env(s.name).get("status") == "installed",
                "packages": s.packages,
                "cli_binary": s.cli_binary,
            }
            for s in specs.values()
        ]

        def _human(rows: List[Dict[str, Any]]) -> None:
            for r in rows:
                status = "INSTALLED" if r["installed"] else "missing"
                print(f"  {r['name']:<22} [{status:<9}] {r['tier']} — {', '.join(r['packages'][:4])}")

        _emit(items, args.json, _human)
        return 0

    if sub == "probe":
        res = {"name": args.env_name, **env_mgr.probe_env(args.env_name)}
        _emit(res, args.json)
        return 0
    if sub == "uninstall":
        res = env_mgr.uninstall_env(args.env_name)
        _emit(res, args.json, lambda d: print(f"{'Removed' if d.get('removed') else 'Not installed'}: {d.get('env')}"))
        return 0 if res.get("ok") else 1

    if sub == "install":
        log_cb = _log_stream(args.json)
        if args.mock:
            log_cb(f"[Mock] Installed {args.env_name}")
            ok = True
        else:
            ok = env_mgr.create_and_install(args.env_name, log_cb=log_cb)
        res = {"name": args.env_name, "installed": ok}
        _emit(res, args.json)
        return 0 if ok else 1

    return _emit_error(f"Unknown env subcommand: {sub}", args.json)


def _cmd_secrets(args: argparse.Namespace) -> int:
    store = SecretStore()
    sub = args.secrets_cmd
    if sub == "list":
        keys = store.list_configured_keys()
        _emit({"keys": keys}, args.json, lambda d: print("\n".join(d["keys"]) if d["keys"] else "(no secrets stored)"))
        return 0
    if sub == "set":
        val = sys.stdin.read().strip() if args.stdin else (args.value or "")
        if not val:
            return _emit_error("Provide a secret value or --stdin.", args.json)
        store.set(args.key, val)
        _emit({"key": args.key, "status": "saved"}, args.json)
        return 0
    if sub == "delete":
        store.delete(args.key)
        _emit({"key": args.key, "status": "deleted"}, args.json)
        return 0
    if sub == "check-hf":
        _emit(store.probe_hf_auth(), args.json)
        return 0
    return _emit_error(f"Unknown secrets subcommand: {sub}", args.json)


def _cmd_models(args: argparse.Namespace) -> int:
    sub = args.models_cmd
    hub = HFHubClient()
    if sub == "list":
        if args.daemon_url:
            data = _mcp_call(args.daemon_url, args.api_key, "list_models")
        else:
            state = _load_state(args)
            data = {
                "starter_models": [m.to_dict() for m in state.models],
                "local_models": list(state.local_models),
            }

        def _human(d: Dict[str, Any]) -> None:
            print("Starter Models:")
            for m in d.get("starter_models", []):
                print(f"  {m['id']:<34} {m.get('params_b', '?')}B  vram>={m.get('vram_qlora_gb', '?')}GB  {m.get('arch_type', '')}")
            local = d.get("local_models") or []
            if local:
                print("\nLocal Models:")
                for lm in local:
                    print(f"  {lm.get('name', '?')} -> {lm.get('path', '')}")

        _emit(data, args.json, _human)
        return 0

    if sub == "search":
        if args.daemon_url:
            rows = _mcp_call(args.daemon_url, args.api_key, "search_hf_models", {"query": args.query, "limit": args.limit})
        else:
            rows = hub.search_models(args.query, limit=args.limit, mock=args.mock)
        _emit(rows, args.json)
        return 0

    if sub == "download":
        res = hub.download_model(args.model_id, local_dir=args.dest or None, log_cb=_log_stream(args.json), mock=args.mock)
        _emit(res, args.json)
        return 0 if res.get("ok") else 1

    if sub == "upload":
        res = hub.publish_folder(args.local_dir, repo_id=args.repo_id, private=args.private, mock=args.mock)
        _emit(res, args.json)
        return 0 if res.get("ok") else 1

    return _emit_error(f"Unknown models subcommand: {sub}", args.json)


def _cmd_dataset(args: argparse.Namespace) -> int:
    sub = args.dataset_cmd
    if sub == "generate":
        for src_file in args.source or []:
            if not Path(src_file).exists():
                raise FileNotFoundError(f"Source file not found: {src_file}")
        recipe_dict = {
            "recipe_type": args.recipe_type,
            "domain_description": args.domain or "",
            "source_files": list(args.source or []),
            "target_rows": args.rows,
            "generator_model": args.generator,
            "judge_model": args.judge,
            "enable_judge": not args.no_judge,
            "scrub_pii": not args.no_pii_scrub,
            "hard_budget_usd": args.budget,
            "output_format": args.format,
        }
        if args.daemon_url:
            res = _mcp_call(
                args.daemon_url,
                args.api_key,
                "generate_synthetic_dataset",
                {"recipe": recipe_dict, "out_dir": args.out or None},
            )
            _emit(res, args.json)
            return 0

        cfg = DatasetRecipeConfig.from_dict(recipe_dict)
        out_dir = Path(args.out or (Path.home() / ".smallerlm" / "datasets" / cfg.recipe_type))
        gen = generate_dataset(cfg, out_dir / "studio", mock=args.mock)
        kept, audit_stats = audit_and_filter_rows(
            gen["rows"],
            min_judge_score=cfg.min_judge_score if cfg.enable_judge else 0.0,
        )
        split = split_and_export(kept, out_dir, fmt=cfg.output_format)
        res = {
            "generated_rows": len(gen["rows"]),
            "kept_rows": len(kept),
            "redactions": gen.get("redactions", 0),
            "spent_usd": gen.get("spent_usd", 0.0),
            "audit": audit_stats,
            "train_path": split["train_path"],
            "val_path": split["val_path"],
        }
        _emit(res, args.json)
        return 0

    if sub == "split":
        src = Path(args.input_jsonl)
        if not src.exists():
            return _emit_error(f"Input file not found: {src}", args.json)
        rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
        kept, audit_stats = audit_and_filter_rows(rows, min_judge_score=0.0)
        out_dir = Path(args.out or src.parent / "split")
        split = split_and_export(kept, out_dir, fmt=args.format)
        _emit({"kept_rows": len(kept), "audit": audit_stats, **split}, args.json)
        return 0

    return _emit_error(f"Unknown dataset subcommand: {sub}", args.json)


def _validate_provider(provider: str) -> str:
    valid = {m.id for m in COMPUTE_FACTORY.manifests(include_mock=True)}
    if provider not in valid:
        raise ValueError(f"Unknown compute provider '{provider}'. Valid providers: {', '.join(sorted(valid))}")
    return provider


def _apply_project_flags(proj: ProjectConfig, args: argparse.Namespace) -> None:
    if getattr(args, "name", None):
        proj.name = args.name
    if getattr(args, "goal", None):
        proj.goal_id = args.goal
    if getattr(args, "base_model", None):
        proj.base_model_id = args.base_model
    if getattr(args, "dataset", None) is not None:
        proj.dataset_path = args.dataset
    if getattr(args, "val_dataset", None) is not None:
        proj.val_dataset_path = args.val_dataset
    if getattr(args, "out", None):
        proj.output_dir = args.out
    if getattr(args, "preset", None):
        proj.quality_preset = _normalize_preset(args.preset)
    if getattr(args, "runtime", None):
        proj.target_runtime = args.runtime
    if getattr(args, "compute_mode", None):
        proj.compute_mode = args.compute_mode
    if getattr(args, "provider", None):
        proj.compute_spec.provider = _validate_provider(args.provider)
    if getattr(args, "gpu_tier", None):
        proj.compute_spec.gpu_tier = args.gpu_tier
    for item in getattr(args, "engine_override", None) or []:
        if "=" in item:
            k, v = item.split("=", 1)
            proj.engine_overrides[k.strip()] = v.strip()
    for item in getattr(args, "stage_compute", None) or []:
        if "=" in item:
            k, v = item.split("=", 1)
            proj.stage_compute_overrides[k.strip()] = v.strip()


def _extract_project_updates(args: argparse.Namespace) -> Dict[str, Any]:
    """Build a sparse updates dict containing only flags explicitly provided to `project set`."""
    updates: Dict[str, Any] = {}
    if getattr(args, "name", None):
        updates["name"] = args.name
    if getattr(args, "goal", None):
        updates["goal_id"] = args.goal
    if getattr(args, "base_model", None):
        updates["base_model_id"] = args.base_model
    if getattr(args, "dataset", None) is not None:
        updates["dataset_path"] = args.dataset
    if getattr(args, "val_dataset", None) is not None:
        updates["val_dataset_path"] = args.val_dataset
    if getattr(args, "out", None):
        updates["output_dir"] = args.out
    if getattr(args, "preset", None):
        updates["quality_preset"] = _normalize_preset(args.preset)
    if getattr(args, "runtime", None):
        updates["target_runtime"] = args.runtime
    if getattr(args, "compute_mode", None):
        updates["compute_mode"] = args.compute_mode
    if getattr(args, "provider", None) or getattr(args, "gpu_tier", None):
        cs: Dict[str, Any] = {}
        if getattr(args, "provider", None):
            cs["provider"] = _validate_provider(args.provider)
        if getattr(args, "gpu_tier", None):
            cs["gpu_tier"] = args.gpu_tier
        updates["compute_spec"] = cs
    if getattr(args, "engine_override", None):
        eo: Dict[str, str] = {}
        for item in args.engine_override:
            if "=" in item:
                k, v = item.split("=", 1)
                eo[k.strip()] = v.strip()
        if eo:
            updates["engine_overrides"] = eo
    if getattr(args, "stage_compute", None):
        sco: Dict[str, str] = {}
        for item in args.stage_compute:
            if "=" in item:
                k, v = item.split("=", 1)
                sco[k.strip()] = v.strip()
        if sco:
            updates["stage_compute_overrides"] = sco
    return updates


def _cmd_project(args: argparse.Namespace) -> int:
    sub = args.project_cmd
    state = _load_state(args, allow_missing=(sub in ("init", "set")))

    if sub == "init":
        proj = ProjectConfig()
        _apply_project_flags(proj, args)
        state.set_project(proj)
        save_target = args.save or args.project
        if save_target:
            state.save_project(save_target)
        _emit(state.project.to_dict(), args.json)
        return 0

    if sub == "show":
        if args.daemon_url:
            _emit(_mcp_call(args.daemon_url, args.api_key, "get_project"), args.json)
        else:
            _emit(state.project.to_dict(), args.json)
        return 0

    if sub == "set":
        if args.daemon_url:
            updates = _extract_project_updates(args)
            if "compute_spec" in updates:
                remote_proj = _mcp_call(args.daemon_url, args.api_key, "get_project")
                merged_cs = dict(remote_proj.get("compute_spec") or {}) if isinstance(remote_proj, dict) else {}
                merged_cs.update(updates["compute_spec"])
                updates["compute_spec"] = merged_cs
            res = _mcp_call(args.daemon_url, args.api_key, "update_project", {"updates": updates})
            _emit(res, args.json)
            return 0
        _apply_project_flags(state.project, args)
        _save_project_if_set(state, args)
        _emit(state.project.to_dict(), args.json)
        return 0

    if sub == "export-recipe":
        out = export_recipe(state.project, args.dest_path)
        _emit({"recipe_path": str(out)}, args.json)
        return 0

    if sub == "load-recipe":
        recipe = import_recipe(Path(args.recipe_path))
        proj = apply_recipe_to_project(recipe, state.project)
        state.set_project(proj)
        _save_project_if_set(state, args)
        _emit(state.project.to_dict(), args.json)
        return 0

    return _emit_error(f"Unknown project subcommand: {sub}", args.json)


def _plan_to_dict(plan: Any) -> Dict[str, Any]:
    return {
        "compute_summary": plan.compute_summary,
        "total_estimated_cost_usd": plan.total_estimated_cost_usd,
        "total_estimated_minutes": plan.total_estimated_minutes,
        "max_min_vram_gb": plan.max_min_vram_gb,
        "recommended_gpu_tier": plan.recommended_gpu_tier,
        "warnings": list(plan.warnings),
        "stages": [
            {
                "stage_id": s.bundle.stage_id,
                "stage_name": s.bundle.stage_name,
                "adapter": s.adapter.name,
                "provider": s.provider.name,
                "gpu_tier": s.compute_spec.gpu_tier,
                "daemon_id": s.compute_spec.daemon_id,
                "env_name": s.bundle.env_name,
                "estimated_minutes": s.bundle.estimated_minutes,
                "min_vram_gb": s.bundle.min_vram_gb,
                "estimated_cost_usd": s.estimated_cost_usd,
            }
            for s in plan.stages
        ],
    }


def _cmd_plan(args: argparse.Namespace) -> int:
    state = _load_state(args)
    if args.daemon_url:
        data = _mcp_call(args.daemon_url, args.api_key, "plan_pipeline", {"project": state.project.to_dict()})
    else:
        plan = build_pipeline_plan(state.project, state.hardware, state.get_model_entry(state.project.base_model_id))
        data = _plan_to_dict(plan)

    def _human(d: Dict[str, Any]) -> None:
        print(f"Summary : {d['compute_summary']}")
        print(f"Min VRAM: ~{d.get('max_min_vram_gb', 0.0):.1f} GB")
        print(f"Est Time: ~{d.get('total_estimated_minutes', 0)} min")
        print(f"Est Cost: ${d['total_estimated_cost_usd']:.2f}")
        for w in d.get("warnings") or []:
            print(f"Warning : {w}")
        for s in d.get("stages", []):
            print(
                f"  - {s['stage_id']}: {s['stage_name']} [{s['adapter']} -> {s['provider']}] "
                f"(~{s.get('min_vram_gb', 0.0):.1f} GB VRAM, ~{s.get('estimated_minutes', 0)}m, ${s['estimated_cost_usd']:.2f})"
            )

    _emit(data, args.json, _human)
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    state = _load_state(args)
    plan = build_pipeline_plan(state.project, state.hardware, state.get_model_entry(state.project.base_model_id))
    runner = PipelineRunner(state)
    dest = Path(args.out) if args.out else None
    paths = runner.export_dry_run(plan, dest_root=dest)
    data = {"files": [str(p) for p in paths]}
    _emit(data, args.json, lambda d: print("\n".join(d["files"])))
    return 0


def _execute_plan_sync(state: AppState, plan: Any, log_cb: Callable[[str], None], stage_only: str = "") -> List[Dict[str, Any]]:
    from smallerlm.core.estimator import record_run_benchmark

    base_workdir = Path(state.project.output_dir or (Path.home() / ".smallerlm" / "runs"))
    base_workdir.mkdir(parents=True, exist_ok=True)
    stage_objs: List[Any] = []
    results: List[Dict[str, Any]] = []
    for ps in plan.stages:
        if stage_only and ps.bundle.stage_id != stage_only and ps.adapter.name != stage_only:
            continue
        stage_workdir = base_workdir / "work" / ps.bundle.stage_id
        stage_workdir.mkdir(parents=True, exist_ok=True)
        res = ps.provider.run_stage(
            bundle=ps.bundle,
            spec=ps.compute_spec,
            workdir=stage_workdir,
            log_cb=log_cb,
            mock=state.mock_mode,
        )
        stage_objs.append(res)
        results.append(res.to_dict())
        if not state.mock_mode and res.status == "completed":
            try:
                record_run_benchmark(
                    adapter_name=ps.adapter.name,
                    provider_name=ps.provider.name,
                    gpu_tier=ps.compute_spec.gpu_tier,
                    params_b=float(ps.bundle.metadata.get("params_b", 4.0)),
                    estimated_tokens=int(ps.bundle.metadata.get("estimated_tokens", 0)),
                    elapsed_seconds=res.elapsed_seconds,
                )
            except Exception:
                pass
        if res.status != "completed":
            break
    state.update_project(stage_results=stage_objs)
    if stage_objs and stage_objs[-1].status == "completed":
        state.local_models.append({
            "name": state.project.name,
            "path": stage_objs[-1].output_path or state.project.output_dir,
            "base_model": state.project.base_model_id,
            "runtime": state.project.target_runtime,
        })
    return results


def _cmd_run(args: argparse.Namespace) -> int:
    state = _load_state(args)
    if args.smoke_test:
        state.project.compute_spec.smoke_test = True

    if args.daemon_url:
        job = _mcp_call(args.daemon_url, args.api_key, "run_pipeline", {"project": state.project.to_dict()})
        job_id = job["job_id"]
        if args.no_wait:
            _emit(job, args.json)
            return 0
        offset = 0
        log_cb = _log_stream(args.json)
        while True:
            logs = _mcp_call(args.daemon_url, args.api_key, "get_job_logs", {"job_id": job_id, "offset": offset})
            for line in logs.get("lines", []):
                log_cb(line)
            offset = logs.get("next_offset", offset)
            status = _mcp_call(args.daemon_url, args.api_key, "get_job_status", {"job_id": job_id})
            if status.get("status") in ("completed", "failed", "cancelled"):
                _emit(status, args.json)
                return 0 if status.get("status") == "completed" else 1
            time.sleep(0.5)

    plan = build_pipeline_plan(state.project, state.hardware, state.get_model_entry(state.project.base_model_id))
    results = _execute_plan_sync(state, plan, _log_stream(args.json), stage_only=args.stage_only or "")
    _save_project_if_set(state, args)
    ok = bool(results) and all(r.get("status") == "completed" for r in results)
    _emit({"ok": ok, "stages": results}, args.json)
    return 0 if ok else 1


def _cmd_op(args: argparse.Namespace) -> int:
    state = _load_state(args)
    defaults = load_defaults()
    norm_preset = _normalize_preset(args.preset)
    preset_cfg = next(
        (p for p in defaults.get("quality_presets", []) if p["id"] == norm_preset),
        {"id": "balanced", "epochs": 3, "lora_r": 64, "max_seq_len": 8192, "quant_bits": "Q4_K_M"},
    )
    proj = state.project
    proj.base_model_id = args.input_model
    if args.dataset:
        proj.dataset_path = args.dataset
    if args.runtime:
        proj.target_runtime = args.runtime
    proj.quality_preset = norm_preset

    adapter = OPERATION_FACTORY.create(args.driver_id)
    out_dir = str(Path(args.out or (Path.home() / ".smallerlm" / "outputs" / f"op_{args.driver_id}")))
    bundle = adapter.build_stage_bundle(
        project=proj,
        stage_id=f"op_{args.driver_id}",
        input_model=args.input_model,
        output_dir=out_dir,
        preset_cfg=preset_cfg,
        smoke_test=args.smoke_test,
    )

    provider_id = "_mock" if args.mock else args.compute
    provider = COMPUTE_FACTORY.create(provider_id)
    spec = ComputeSpec(provider=provider_id, gpu_tier=args.gpu_tier, smoke_test=args.smoke_test)

    if args.dry_run:
        dest = Path(out_dir) / "dry_run"
        files = provider.export_dry_run(bundle, spec, dest)
        _emit({"stage_id": bundle.stage_id, "driver": args.driver_id, "files": {k: str(v) for k, v in files.items()}}, args.json)
        return 0

    workdir = Path(out_dir) / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    res = provider.run_stage(bundle=bundle, spec=spec, workdir=workdir, log_cb=_log_stream(args.json), mock=args.mock)
    _emit(res.to_dict(), args.json)
    return 0 if res.status == "completed" else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    sub = args.serve_cmd
    if sub == "health":
        if args.backend:
            drv = SERVING_FACTORY.create(args.backend)
            ok = drv.detect()
            _emit({"backend": args.backend, "available": ok, "healthy": drv.health_check() if ok else False}, args.json)
            return 0 if ok else 1
        mgr = LocalServerManager()
        _emit({"backends": mgr.detect_backends(include_mock=args.mock)}, args.json)
        return 0

    if sub == "stop":
        if args.daemon_url:
            _emit(_mcp_call(args.daemon_url, args.api_key, "stop_model_server"), args.json)
            return 0
        backend = args.backend or ("_mock" if args.mock else "llama_server")
        pid_file = get_app_home() / "run" / f"serve_{backend}.json"
        stopped_pid = None
        if pid_file.exists():
            try:
                info = json.loads(pid_file.read_text(encoding="utf-8"))
                pid = int(info.get("pid", 0))
                if pid > 0:
                    try:
                        os.kill(pid, signal.SIGTERM)
                        stopped_pid = pid
                    except OSError:
                        pass
            except Exception:
                pass
            pid_file.unlink(missing_ok=True)
        SERVING_FACTORY.create(backend).stop()
        _emit({"stopped": backend, "pid": stopped_pid}, args.json)
        return 0

    if sub == "start":
        if args.daemon_url:
            res = _mcp_call(
                args.daemon_url,
                args.api_key,
                "start_model_server",
                {"backend_id": args.backend or "", "model_id": args.model, "port": args.port},
            )
            _emit(res, args.json)
            return 0
        backend = args.backend or ("_mock" if args.mock else "llama_server")
        mgr = LocalServerManager()
        url = mgr.start_backend(backend, args.model, port=args.port)
        drv = mgr.driver
        proc = getattr(drv, "_proc", None) if drv is not None else None
        pid_file = get_app_home() / "run" / f"serve_{backend}.json"
        if not args.foreground and proc is not None and getattr(proc, "pid", None):
            # Mark detached so atexit does not immediately terminate the background server.
            if hasattr(drv, "_detached"):
                drv._detached = True
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(
                json.dumps({"backend": backend, "pid": proc.pid, "url": url, "model": args.model}, indent=2),
                encoding="utf-8",
            )
        _emit({"url": url, "backend": backend, "model": args.model, "pid": getattr(proc, "pid", None)}, args.json)
        if args.foreground:
            stop_requested = False

            def _on_sig(_s: int, _f: object) -> None:
                nonlocal stop_requested
                stop_requested = True

            signal.signal(signal.SIGINT, _on_sig)
            try:
                while not stop_requested:
                    time.sleep(0.25)
            finally:
                mgr.stop()
        return 0

    return _emit_error(f"Unknown serve subcommand: {sub}", args.json)


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.daemon_url:
        res = _mcp_call(
            args.daemon_url,
            args.api_key,
            "run_evaluation",
            {
                "teacher_model": args.teacher,
                "student_model": args.student,
                "val_jsonl_path": args.val or "",
                "teacher_url": args.teacher_url or "",
                "student_url": args.student_url or "",
            },
        )
        _emit(res, args.json)
        return 0

    report = run_evaluation(
        teacher_model=args.teacher,
        student_model=args.student,
        val_jsonl_path=args.val or None,
        teacher_url=args.teacher_url or "",
        student_url=args.student_url or "",
        mock=args.mock,
    )
    md = render_scorecard_markdown(report)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    data = {**report.to_dict(), "markdown": md}
    _emit(data, args.json, lambda d: print(d["markdown"]))
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    if args.daemon_url:
        res = _mcp_call(
            args.daemon_url,
            args.api_key,
            "chat_with_model",
            {"prompt": args.prompt, "model": args.model or "", "thinking_mode": args.thinking},
        )
        _emit(res, args.json, lambda d: print(d.get("content", "")))
        return 0

    mcp_clients: List[MCPClient] = []
    if args.mcp_config:
        store = MCPConfigStore(Path(args.mcp_config))
        for cfg in store.get_enabled_servers():
            client = MCPClient(cfg)
            client.connect()
            mcp_clients.append(client)
    try:
        turn = run_chat_turn(
            base_url=args.url or "http://127.0.0.1:8080/v1",
            model=args.model or "Qwen/Qwen3-4B",
            messages=[{"role": "user", "content": args.prompt}],
            thinking_mode=args.thinking,
            mcp_clients=mcp_clients or None,
            mock=args.mock,
        )
        _emit(asdict(turn), args.json, lambda d: print(d.get("content", "")))
        return 0
    finally:
        for client in mcp_clients:
            try:
                client.close()
            except Exception:
                pass


def _cmd_daemons(args: argparse.Namespace) -> int:
    sub = args.daemons_cmd
    reg = RemoteDaemonStore()
    if sub == "list":
        _emit([n.to_dict() for n in reg.list_nodes()], args.json)
        return 0
    if sub == "register":
        tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
        node = reg.upsert_node(name=args.name, url=args.url, api_key=args.node_api_key or None, tags=tags)
        _emit(node.to_dict(), args.json)
        return 0
    if sub == "check":
        node = reg.ping_node(args.node_id)
        _emit(node.to_dict(), args.json)
        return 0
    return _emit_error(f"Unknown daemons subcommand: {sub}", args.json)


def _cmd_daemon(args: argparse.Namespace) -> int:
    state = _load_state(args)
    req_flag: Optional[bool] = True if args.require_api_key else None
    enforce_auth, api_key, generated = resolve_daemon_auth(
        host=args.host,
        api_key=args.daemon_api_key,
        require_api_key=req_flag,
        no_auth=args.no_auth,
    )
    cfg = DaemonConfig(host=args.host, port=args.port, require_api_key=enforce_auth, api_key=api_key)
    srv = DaemonServer(state, config=cfg, log_cb=_log_stream(args.json))
    url = srv.start()
    startup_info = {
        "url": url,
        "explorer_url": f"{url}/explorer",
        "mcp_url": f"{url}/mcp",
        "require_api_key": enforce_auth,
        "generated_key": api_key if generated else "",
    }
    if args.json:
        _emit(startup_info, True)
    else:
        print(f"SmallerLanguageModel Daemon running at {url}", flush=True)
        print(f"  API Explorer : {url}/explorer", flush=True)
        print(f"  MCP Endpoint : {url}/mcp", flush=True)
        if enforce_auth:
            print("  API Key Auth : ENABLED (Bearer / X-API-Key)", flush=True)
            if generated:
                print(f"  Generated Key: {api_key} (saved to SecretStore)", flush=True)
        else:
            print("  API Key Auth : DISABLED", flush=True)

    stop_requested = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)
    try:
        while not stop_requested:
            time.sleep(0.25)
    finally:
        srv.stop()
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    import tkinter as tk
    from smallerlm.ui.app_shell import AppShell

    state = _load_state(args)
    root = tk.Tk()
    AppShell(root, state)
    root.mainloop()
    return 0


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------

def _build_common_parser(*, suppress_defaults: bool = True) -> argparse.ArgumentParser:
    dflt = argparse.SUPPRESS if suppress_defaults else None
    common = argparse.ArgumentParser(add_help=False)
    if suppress_defaults:
        common.add_argument("--json", action="store_true", default=dflt, help="Emit machine-readable JSON to stdout.")
        common.add_argument("--mock", action="store_true", default=dflt, help="Run in simulation mode (zero downloads, mocked builds).")
        common.add_argument("--project", type=str, default=dflt, help="Path to a project.smallerlm.json file.")
        common.add_argument("--daemon-url", type=str, default=dflt, help="Optional remote/local daemon URL.")
        common.add_argument("--api-key", type=str, default=dflt, help="API key for --daemon-url.")
    else:
        common.add_argument("--json", action="store_true", default=False, help="Emit machine-readable JSON to stdout.")
        common.add_argument("--mock", action="store_true", default=False, help="Run in simulation mode (zero downloads, mocked builds).")
        common.add_argument("--project", type=str, default="", help="Path to a project.smallerlm.json file.")
        common.add_argument("--daemon-url", type=str, default=os.environ.get("SMALLERLM_DAEMON_URL", ""), help="Optional remote/local daemon URL.")
        common.add_argument("--api-key", type=str, default=os.environ.get("SMALLERLM_DAEMON_API_KEY", ""), help="API key for --daemon-url.")
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _build_common_parser(suppress_defaults=True)

    parser = argparse.ArgumentParser(
        prog="smallerlm",
        parents=[common],
        description="SmallerLanguageModel — Zero-Dependency CLI, Daemon & GUI for Building Custom LLMs",
    )
    parser.set_defaults(
        json=False,
        mock=False,
        project="",
        daemon_url=os.environ.get("SMALLERLM_DAEMON_URL", ""),
        api_key=os.environ.get("SMALLERLM_DAEMON_API_KEY", ""),
    )
    sub = parser.add_subparsers(dest="command")

    # hardware
    p_hw = sub.add_parser("hardware", parents=[common], help="Inspect local CPU, RAM, disk, GPUs, and runtimes.")
    p_hw.set_defaults(func=_cmd_hardware)

    # drivers
    p_drv = sub.add_parser("drivers", parents=[common], help="Discover and inspect operation, compute, and serving drivers.")
    drv_sub = p_drv.add_subparsers(dest="drivers_cmd", required=True)
    p_drv_l = drv_sub.add_parser("list", parents=[common], help="List drivers.")
    p_drv_l.add_argument("--category", choices=["operations", "compute", "serving"], default="")
    p_drv_l.add_argument("--goal", default="", help="Filter operation drivers by goal_id.")
    p_drv_i = drv_sub.add_parser("info", parents=[common], help="Show full manifest metadata for a driver.")
    p_drv_i.add_argument("driver_id")
    p_drv_i.add_argument("--category", choices=["operations", "compute", "serving"], default="")
    p_drv_c = drv_sub.add_parser("check", parents=[common], help="Check driver readiness/auth/binary.")
    p_drv_c.add_argument("driver_id")
    p_drv_c.add_argument("--category", choices=["operations", "compute", "serving"], default="")
    p_drv.set_defaults(func=_cmd_drivers)

    # env
    p_env = sub.add_parser("env", parents=[common], help="Manage isolated Python environments under ~/.smallerlm/envs.")
    env_sub = p_env.add_subparsers(dest="env_cmd", required=True)
    env_sub.add_parser("list", parents=[common], help="List all environments.")
    p_env_p = env_sub.add_parser("probe", parents=[common], help="Probe an environment.")
    p_env_p.add_argument("env_name")
    p_env_i = env_sub.add_parser("install", parents=[common], help="Install/repair an environment.")
    p_env_i.add_argument("env_name")
    p_env_u = env_sub.add_parser("uninstall", parents=[common], help="Uninstall an isolated environment.")
    p_env_u.add_argument("env_name")
    p_env.set_defaults(func=_cmd_env)

    # secrets
    p_sec = sub.add_parser("secrets", parents=[common], help="Manage API keys and tokens in ~/.smallerlm/secrets.json.")
    sec_sub = p_sec.add_subparsers(dest="secrets_cmd", required=True)
    sec_sub.add_parser("list", parents=[common], help="List stored secret key names.")
    p_sec_s = sec_sub.add_parser("set", parents=[common], help="Store a secret.")
    p_sec_s.add_argument("key")
    p_sec_s.add_argument("value", nargs="?", default="")
    p_sec_s.add_argument("--stdin", action="store_true")
    p_sec_d = sec_sub.add_parser("delete", parents=[common], help="Delete a secret.")
    p_sec_d.add_argument("key")
    sec_sub.add_parser("check-hf", parents=[common], help="Probe Hugging Face auth.")
    p_sec.set_defaults(func=_cmd_secrets)

    # models
    p_mod = sub.add_parser("models", parents=[common], help="List starter models and search/download/upload on HF Hub.")
    mod_sub = p_mod.add_subparsers(dest="models_cmd", required=True)
    mod_sub.add_parser("list", parents=[common], help="List starter and local models.")
    p_mod_s = mod_sub.add_parser("search", parents=[common], help="Search HF Hub models.")
    p_mod_s.add_argument("query")
    p_mod_s.add_argument("--limit", type=int, default=10)
    p_mod_d = mod_sub.add_parser("download", parents=[common], help="Download a model from HF Hub.")
    p_mod_d.add_argument("model_id")
    p_mod_d.add_argument("--dest", default="")
    p_mod_u = mod_sub.add_parser("upload", parents=[common], help="Publish a local model folder to HF Hub.")
    p_mod_u.add_argument("local_dir")
    p_mod_u.add_argument("repo_id")
    p_mod_u.add_argument("--private", action="store_true")
    p_mod.set_defaults(func=_cmd_models)

    # dataset
    p_ds = sub.add_parser("dataset", parents=[common], help="Synthetic Dataset Studio generation and 90/10 splitting.")
    ds_sub = p_ds.add_subparsers(dest="dataset_cmd", required=True)
    p_ds_g = ds_sub.add_parser("generate", parents=[common], help="Generate, PII-scrub, audit, and split dataset.")
    p_ds_g.add_argument("--recipe-type", choices=["domain_series", "docs_to_qa", "dpo_pairs", "mcp_traces"], default="domain_series")
    p_ds_g.add_argument("--domain", default="")
    p_ds_g.add_argument("--source", nargs="*", default=[])
    p_ds_g.add_argument("--rows", type=int, default=50)
    p_ds_g.add_argument("--generator", default="openai/gpt-4o-mini")
    p_ds_g.add_argument("--judge", default="openai/gpt-4o-mini")
    p_ds_g.add_argument("--budget", type=float, default=5.0)
    p_ds_g.add_argument("--format", choices=["chatml", "sharegpt", "dpo", "nemo"], default="chatml")
    p_ds_g.add_argument("--out", default="")
    p_ds_g.add_argument("--no-pii-scrub", action="store_true")
    p_ds_g.add_argument("--no-judge", action="store_true")
    p_ds_s = ds_sub.add_parser("split", parents=[common], help="Audit and 90/10 split an existing JSONL file.")
    p_ds_s.add_argument("input_jsonl")
    p_ds_s.add_argument("--out", default="")
    p_ds_s.add_argument("--format", choices=["chatml", "sharegpt", "dpo", "nemo"], default="chatml")
    p_ds.set_defaults(func=_cmd_dataset)

    # project
    p_prj = sub.add_parser("project", parents=[common], help="Create, inspect, update, and export/import recipes.")
    prj_sub = p_prj.add_subparsers(dest="project_cmd", required=True)
    for cname in ("init", "set"):
        pc = prj_sub.add_parser(cname, parents=[common], help=f"{cname.capitalize()} project configuration.")
        pc.add_argument("--name", default=None)
        pc.add_argument("--goal", choices=["teach_data", "shrink_rebuild", "clone_brain", "smaller_faster"], default=None)
        pc.add_argument("--base-model", default=None)
        pc.add_argument("--dataset", default=None)
        pc.add_argument("--val-dataset", default=None)
        pc.add_argument("--out", default=None)
        pc.add_argument("--preset", choices=["fast_draft", "balanced", "max_quality", "fast", "quality"], default=None)
        pc.add_argument("--runtime", default=None)
        pc.add_argument("--compute-mode", choices=["auto", "local", "cloud", "hybrid", "remote_daemon"], default=None)
        pc.add_argument("--provider", default=None)
        pc.add_argument("--gpu-tier", choices=["starter", "pro", "powerhouse"], default=None)
        pc.add_argument("--engine-override", action="append", default=[], help="stage_0=driver_id")
        pc.add_argument("--stage-compute", action="append", default=[], help="stage_0=provider")
        if cname == "init":
            pc.add_argument("--save", default="", help="Destination path for project.smallerlm.json")
    prj_sub.add_parser("show", parents=[common], help="Show active ProjectConfig.")
    p_prj_er = prj_sub.add_parser("export-recipe", parents=[common], help="Export secret-free .smallerlm.json recipe.")
    p_prj_er.add_argument("dest_path")
    p_prj_lr = prj_sub.add_parser("load-recipe", parents=[common], help="Import a .smallerlm.json recipe.")
    p_prj_lr.add_argument("recipe_path")
    p_prj.set_defaults(func=_cmd_project)

    # plan / dry-run / run / op
    p_plan = sub.add_parser("plan", parents=[common], help="Build and inspect the routed PipelinePlan.")
    p_plan.set_defaults(func=_cmd_plan)

    p_dry = sub.add_parser("dry-run", parents=[common], help="Export secret-free runnable scripts for the plan.")
    p_dry.add_argument("--out", default="")
    p_dry.set_defaults(func=_cmd_dry_run)

    p_run = sub.add_parser("run", parents=[common], help="Execute the planned pipeline.")
    p_run.add_argument("--smoke-test", action="store_true")
    p_run.add_argument("--stage-only", default="")
    p_run.add_argument("--no-wait", action="store_true", help="When using --daemon-url, return job_id immediately.")
    p_run.set_defaults(func=_cmd_run)

    p_op = sub.add_parser("op", parents=[common], help="Directly invoke a single operation driver on a compute backend.")
    p_op.add_argument("driver_id")
    p_op.add_argument("--input-model", default="Qwen/Qwen3-4B")
    p_op.add_argument("--dataset", default="")
    p_op.add_argument("--out", default="")
    p_op.add_argument("--preset", choices=["fast_draft", "balanced", "max_quality", "fast", "quality"], default="balanced")
    p_op.add_argument("--runtime", default="GGUF / Ollama")
    p_op.add_argument("--compute", default="local", help="Compute driver ID (local, modal, hf_jobs, runpod, skypilot, ssh, remote_daemon).")
    p_op.add_argument("--gpu-tier", choices=["starter", "pro", "powerhouse"], default="starter")
    p_op.add_argument("--smoke-test", action="store_true")
    p_op.add_argument("--dry-run", action="store_true")
    p_op.set_defaults(func=_cmd_op)

    # serve
    p_srv = sub.add_parser("serve", parents=[common], help="Manage model serving drivers (llama_server, ollama, vllm).")
    srv_sub = p_srv.add_subparsers(dest="serve_cmd", required=True)
    p_srv_start = srv_sub.add_parser("start", parents=[common], help="Start a serving backend.")
    p_srv_start.add_argument("model")
    p_srv_start.add_argument("--backend", default="")
    p_srv_start.add_argument("--port", type=int, default=None)
    p_srv_start.add_argument("--foreground", action="store_true")
    p_srv_stop = srv_sub.add_parser("stop", parents=[common], help="Stop a serving backend.")
    p_srv_stop.add_argument("--backend", default="")
    p_srv_h = srv_sub.add_parser("health", parents=[common], help="Check serving backend availability.")
    p_srv_h.add_argument("--backend", default="")
    p_srv.set_defaults(func=_cmd_serve)

    # eval
    p_eval = sub.add_parser("eval", parents=[common], help="Run Before vs. After evaluation scorecard.")
    p_eval.add_argument("--teacher", required=True)
    p_eval.add_argument("--student", required=True)
    p_eval.add_argument("--val", default="")
    p_eval.add_argument("--teacher-url", default="")
    p_eval.add_argument("--student-url", default="")
    p_eval.add_argument("--out", default="")
    p_eval.set_defaults(func=_cmd_eval)

    # chat
    p_chat = sub.add_parser("chat", parents=[common], help="Send a prompt to an OpenAI-compatible serving endpoint.")
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--url", default="")
    p_chat.add_argument("--model", default="")
    p_chat.add_argument("--thinking", action="store_true")
    p_chat.add_argument("--mcp-config", default="")
    p_chat.set_defaults(func=_cmd_chat)

    # daemons
    p_dae = sub.add_parser("daemons", parents=[common], help="Manage registered remote daemon runner nodes.")
    dae_sub = p_dae.add_subparsers(dest="daemons_cmd", required=True)
    dae_sub.add_parser("list", parents=[common], help="List remote daemons.")
    p_dae_r = dae_sub.add_parser("register", parents=[common], help="Register a remote daemon.")
    p_dae_r.add_argument("name")
    p_dae_r.add_argument("url")
    p_dae_r.add_argument("--node-api-key", default="")
    p_dae_r.add_argument("--tags", default="")
    p_dae_c = dae_sub.add_parser("check", parents=[common], help="Ping a remote daemon.")
    p_dae_c.add_argument("node_id")
    p_dae.set_defaults(func=_cmd_daemons)

    # daemon & gui
    p_daemon = sub.add_parser("daemon", parents=[common], help="Run headless HTTP/REST/MCP daemon server.")
    p_daemon.add_argument("--host", default="127.0.0.1")
    p_daemon.add_argument("--port", type=int, default=8765)
    p_daemon.add_argument("--daemon-api-key", default="")
    p_daemon.add_argument("--require-api-key", action="store_true")
    p_daemon.add_argument("--no-auth", action="store_true")
    p_daemon.set_defaults(func=_cmd_daemon)

    p_gui = sub.add_parser("gui", parents=[common], help="Launch the Tkinter desktop GUI.")
    p_gui.set_defaults(func=_cmd_gui)

    return parser


def _normalize_legacy_argv(argv: List[str]) -> List[str]:
    """Map legacy `smallerlm --daemon ...` invocations to `smallerlm daemon ...`."""
    if "--daemon" in argv and (not argv or argv[0].startswith("-")):
        cleaned = [a for a in argv if a != "--daemon"]
        # Map legacy --api-key -> --daemon-api-key for the daemon subcommand
        mapped: List[str] = ["daemon"]
        for a in cleaned:
            mapped.append("--daemon-api-key" if a == "--api-key" else a)
        return mapped
    return argv


def run_cli(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized = _normalize_legacy_argv(raw)
    parser = build_parser()
    if not normalized:
        parser.print_help()
        return 0
    global_ns, _ = _build_common_parser(suppress_defaults=False).parse_known_args(normalized)
    try:
        args = parser.parse_args(normalized)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        if code != 0 and bool(getattr(global_ns, "json", False)):
            return _emit_error(f"Invalid CLI arguments (exit code {code}). Run with --help for usage.", True, code=code)
        raise
    for attr in ("json", "mock", "project", "daemon_url", "api_key"):
        setattr(args, attr, getattr(global_ns, attr))
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except Exception as exc:
        return _emit_error(str(exc), bool(getattr(args, "json", False)))

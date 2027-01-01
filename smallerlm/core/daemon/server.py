"""Zero-dependency HTTP, REST, MCP, and API Explorer Daemon Server."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets as py_secrets
import threading
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from smallerlm.config.schema import ComputeSpec, ProjectConfig, StageBundle
from smallerlm.core.daemon.explorer import REST_ENDPOINTS, render_explorer_html
from smallerlm.core.daemon.job_manager import DaemonJobManager
from smallerlm.core.daemon.mcp_api import MCP_TOOLS, MCPApiRouter
from smallerlm.core.daemon.registry import RemoteDaemonStore
from smallerlm.core.drivers import COMPUTE_FACTORY, OPERATION_FACTORY, SERVING_FACTORY
from smallerlm.core.env_manager import get_all_env_specs
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.inference.server_manager import LocalServerManager
from smallerlm.core.router import build_pipeline_plan
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import AppState


def _is_loopback(host: str) -> bool:
    return host.strip() in ("127.0.0.1", "localhost", "::1")


def resolve_daemon_auth(
    host: str = "127.0.0.1",
    api_key: str = "",
    require_api_key: Optional[bool] = None,
    no_auth: bool = False,
    secrets_store: Optional[SecretStore] = None,
) -> Tuple[bool, str, bool]:
    """Resolve (require_api_key, api_key, generated_new_key) for daemon startup."""
    if no_auth:
        return False, "", False

    store = secrets_store or SecretStore()
    key = api_key.strip() or os.environ.get("SMALLERLM_DAEMON_API_KEY", "").strip() or store.get("SMALLERLM_DAEMON_API_KEY")

    enforce = require_api_key if require_api_key is not None else (not _is_loopback(host) or bool(key))
    generated = False
    if enforce and not key:
        key = f"slm_{py_secrets.token_urlsafe(24)}"
        store.set("SMALLERLM_DAEMON_API_KEY", key)
        generated = True
    return enforce, key, generated


@dataclass
class DaemonConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    require_api_key: bool = False
    api_key: str = ""
    cors_origins: Tuple[str, ...] = ()
    max_body_bytes: int = 50 * 1024 * 1024


class DaemonServer:
    """Thread-safe HTTP/REST/MCP daemon server for SmallerLanguageModel."""

    def __init__(
        self,
        state: AppState,
        config: Optional[DaemonConfig] = None,
        registry: Optional[RemoteDaemonStore] = None,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.state = state
        self.config = config or DaemonConfig()
        self.registry = registry or RemoteDaemonStore()
        self.jobs = DaemonJobManager(state)
        self.server_mgr = LocalServerManager()
        self.mcp_router = MCPApiRouter(state, self.jobs, self.registry, self.server_mgr)
        self._env_mgr = EnvManager()
        self._log_cb = log_cb
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.config.port

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "::") else self.config.host
        return f"http://{host}:{self.bound_port}"

    def _log(self, msg: str) -> None:
        if self._log_cb:
            self._log_cb(msg)

    def _allowed_origin(self, headers: Any) -> Optional[str]:
        """Return the request Origin if explicitly allowed (same-origin or configured allowlist)."""
        origin = str(headers.get("Origin") or "").strip()
        if not origin:
            return None
        same_origins = {
            self.base_url,
            f"http://127.0.0.1:{self.bound_port}",
            f"http://localhost:{self.bound_port}",
            f"http://[::1]:{self.bound_port}",
        }
        if origin in same_origins or origin in self.config.cors_origins:
            return origin
        return None

    def _is_origin_allowed(self, headers: Any) -> bool:
        """Allow requests with no Origin header (CLI/SDK/same-origin) or an allowed Origin."""
        origin = str(headers.get("Origin") or "").strip()
        if not origin:
            return True
        return self._allowed_origin(headers) is not None

    def _check_auth(self, headers: Any) -> bool:
        if not self.config.require_api_key:
            return True
        expected = self.config.api_key
        if not expected:
            return False
        auth_hdr = str(headers.get("Authorization") or "")
        x_api_key = str(headers.get("X-API-Key") or "").strip()
        bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        candidate = bearer or x_api_key
        return bool(candidate) and hmac.compare_digest(candidate, expected)

    def _build_openapi_spec(self) -> Dict[str, Any]:
        paths: Dict[str, Any] = {}
        for ep in REST_ENDPOINTS:
            m = ep["method"].lower()
            paths.setdefault(ep["path"], {})[m] = {
                "summary": ep["summary"],
                "responses": {"200": {"description": "Success"}},
            }
        paths["/mcp"] = {
            "post": {
                "summary": "MCP Streamable HTTP JSON-RPC 2.0 endpoint",
                "description": f"Exposes {len(MCP_TOOLS)} MCP tools and 4 resources.",
                "responses": {"200": {"description": "JSON-RPC 2.0 response"}},
            }
        }
        return {
            "openapi": "3.0.3",
            "info": {"title": "SmallerLanguageModel Daemon API", "version": "0.1.0"},
            "paths": paths,
        }

    def start(self) -> str:
        if self.is_running:
            return self.base_url

        daemon = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                daemon._log(f"[HTTP] {self.address_string()} - {fmt % args}")

            def _send_cors_headers(self) -> None:
                allowed = daemon._allowed_origin(self.headers)
                if allowed:
                    self.send_header("Access-Control-Allow-Origin", allowed)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, indent=2).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if code >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)

            def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _read_body_bytes(self) -> bytes:
                raw_len = self.headers.get("Content-Length")
                if not raw_len:
                    return b""
                try:
                    length = int(raw_len)
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header") from exc
                if length < 0:
                    raise ValueError("Negative Content-Length header")
                if length > daemon.config.max_body_bytes:
                    raise OverflowError(f"Request body exceeds maximum size ({daemon.config.max_body_bytes} bytes)")
                return self.rfile.read(length) if length > 0 else b""

            def _read_json(self) -> Dict[str, Any]:
                raw = self._read_body_bytes()
                if not raw:
                    return {}
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}

            def do_OPTIONS(self) -> None:  # noqa: N802
                if not daemon._is_origin_allowed(self.headers):
                    self._send_json(403, {"error": "Cross-origin request blocked"})
                    return
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ("/", "/explorer"):
                    html = render_explorer_html(
                        require_api_key=daemon.config.require_api_key,
                        host_label=f"{daemon.config.host}:{daemon.bound_port}",
                    ).encode("utf-8")
                    self._send_bytes(200, "text/html; charset=utf-8", html)
                    return

                if path == "/api/v1/health":
                    self._send_json(200, {
                        "status": "ok",
                        "mock_mode": daemon.state.mock_mode,
                        "require_api_key": daemon.config.require_api_key,
                        "version": "0.1.0",
                    })
                    return

                if path == "/api/v1/openapi.json":
                    self._send_json(200, daemon._build_openapi_spec())
                    return

                if not daemon._check_auth(self.headers):
                    self._send_json(401, {"error": "Unauthorized: valid API key required via Authorization: Bearer or X-API-Key"})
                    return

                if path == "/api/v1/hardware":
                    self._send_json(200, {"hardware": daemon.state.hardware.to_dict()})
                    return

                if path == "/api/v1/models":
                    self._send_json(200, {
                        "starter_models": [m.to_dict() for m in daemon.state.models],
                        "local_models": list(daemon.state.local_models),
                    })
                    return

                if path == "/api/v1/drivers":
                    self._send_json(200, {
                        "operations": [m.id for m in OPERATION_FACTORY.manifests(include_mock=daemon.state.mock_mode)],
                        "compute": [m.id for m in COMPUTE_FACTORY.manifests(include_mock=daemon.state.mock_mode)],
                        "serving": [m.id for m in SERVING_FACTORY.manifests(include_mock=daemon.state.mock_mode)],
                    })
                    return

                if path == "/api/v1/envs":
                    self._send_json(200, {
                        "envs": [
                            {
                                "name": s.name,
                                "tier": s.tier,
                                "installed": daemon._env_mgr.probe_env(s.name).get("status") == "installed",
                            }
                            for s in get_all_env_specs().values()
                        ]
                    })
                    return

                if path == "/api/v1/project":
                    self._send_json(200, {"project": daemon.state.project.to_dict()})
                    return

                if path == "/api/v1/jobs":
                    self._send_json(200, {"jobs": daemon.jobs.list_jobs()})
                    return

                if path.startswith("/api/v1/jobs/"):
                    parts = [p for p in path.split("/") if p]
                    # ["api", "v1", "jobs", job_id, ...]
                    if len(parts) >= 4:
                        job_id = parts[3]
                        if len(parts) == 4:
                            job = daemon.jobs.get_job(job_id)
                            if job is None:
                                self._send_json(404, {"error": f"Unknown job '{job_id}'"})
                            else:
                                self._send_json(200, {"job": job.to_dict(include_logs=False)})
                            return
                        if len(parts) == 5 and parts[4] == "logs":
                            try:
                                offset = int(qs.get("offset", ["0"])[0])
                            except ValueError:
                                self._send_json(400, {"error": "Invalid 'offset' query parameter"})
                                return
                            try:
                                self._send_json(200, daemon.jobs.get_logs(job_id, offset=offset))
                            except KeyError as exc:
                                self._send_json(404, {"error": str(exc)})
                            return
                        if len(parts) == 5 and parts[4] == "artifacts":
                            try:
                                data = daemon.jobs.package_artifacts(job_id)
                                self._send_bytes(200, "application/gzip", data)
                            except KeyError as exc:
                                self._send_json(404, {"error": str(exc)})
                            return

                if path == "/api/v1/daemons":
                    self._send_json(200, {"daemons": [n.to_dict() for n in daemon.registry.list_nodes()]})
                    return

                self._send_json(404, {"error": f"Not found: {path}"})

            def do_PUT(self) -> None:  # noqa: N802
                if not daemon._is_origin_allowed(self.headers):
                    self._send_json(403, {"error": "Cross-origin request blocked"})
                    return
                if not daemon._check_auth(self.headers):
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                path = urlparse(self.path).path
                if path == "/api/v1/project":
                    try:
                        body = self._read_json()
                    except OverflowError as exc:
                        self._send_json(413, {"error": str(exc)})
                        return
                    except Exception as exc:
                        self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                        return
                    if "compute_spec" in body and isinstance(body["compute_spec"], dict):
                        body["compute_spec"] = ComputeSpec.from_dict(body["compute_spec"])
                    proj = daemon.state.update_project(**body)
                    self._send_json(200, {"project": proj.to_dict()})
                    return
                self._send_json(404, {"error": f"Not found: {path}"})

            def do_DELETE(self) -> None:  # noqa: N802
                if not daemon._is_origin_allowed(self.headers):
                    self._send_json(403, {"error": "Cross-origin request blocked"})
                    return
                if not daemon._check_auth(self.headers):
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                path = urlparse(self.path).path
                if path.startswith("/api/v1/daemons/"):
                    node_id = path.rsplit("/", 1)[-1]
                    ok = daemon.registry.remove_node(node_id)
                    self._send_json(200 if ok else 404, {"removed": ok, "id": node_id})
                    return
                self._send_json(404, {"error": f"Not found: {path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not daemon._is_origin_allowed(self.headers):
                    self._send_json(403, {"error": "Cross-origin request blocked"})
                    return
                if not daemon._check_auth(self.headers):
                    self._send_json(401, {"error": "Unauthorized: valid API key required"})
                    return
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/mcp":
                    try:
                        msg = self._read_json()
                    except OverflowError as exc:
                        self._send_json(413, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": str(exc)}})
                        return
                    except Exception as exc:
                        self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
                        return
                    resp = daemon.mcp_router.handle_jsonrpc(msg)
                    if resp is None:
                        self.send_response(202)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    else:
                        self._send_json(200, resp)
                    return

                if path == "/api/v1/artifacts/upload":
                    qs = parse_qs(parsed.query)
                    stage_id = qs.get("stage_id", ["uploaded"])[0]
                    try:
                        raw = self._read_body_bytes()
                        dest = daemon.jobs.save_uploaded_artifact(stage_id, raw)
                    except OverflowError as exc:
                        self._send_json(413, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    self._send_json(200, {"stage_id": stage_id, "extracted_path": str(dest)})
                    return

                try:
                    body = self._read_json()
                except OverflowError as exc:
                    self._send_json(413, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                    return

                if path == "/api/v1/pipeline/plan":
                    proj_data = body.get("project")
                    proj = ProjectConfig.from_dict(proj_data) if isinstance(proj_data, dict) else daemon.state.project
                    plan = build_pipeline_plan(proj, daemon.state.hardware, daemon.state.get_model_entry(proj.base_model_id))
                    self._send_json(200, {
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
                    })
                    return

                if path == "/api/v1/pipeline/run":
                    proj_data = body.get("project")
                    proj = ProjectConfig.from_dict(proj_data) if isinstance(proj_data, dict) else daemon.state.project
                    job = daemon.jobs.submit_pipeline(proj)
                    self._send_json(202, {"job": job.to_dict(include_logs=False)})
                    return

                if path == "/api/v1/jobs/stage":
                    bundle = StageBundle.from_dict(dict(body.get("bundle") or {}))
                    spec_raw = body.get("compute_spec")
                    spec = ComputeSpec.from_dict(spec_raw) if isinstance(spec_raw, dict) else None
                    mock_flag = body.get("mock")
                    try:
                        job = daemon.jobs.submit_stage(bundle, spec=spec, mock=mock_flag)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    self._send_json(202, {"job": job.to_dict(include_logs=False)})
                    return

                if path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
                    parts = [p for p in path.split("/") if p]
                    if len(parts) == 5:
                        try:
                            res = daemon.jobs.cancel_job(parts[3])
                            self._send_json(200, {"job": res})
                        except KeyError as exc:
                            self._send_json(404, {"error": str(exc)})
                        return

                if path == "/api/v1/daemons":
                    node = daemon.registry.upsert_node(
                        name=str(body.get("name", "Remote Node")),
                        url=str(body.get("url", "")),
                        node_id=body.get("id"),
                        api_key=body.get("api_key"),
                        tags=body.get("tags"),
                    )
                    self._send_json(201, {"daemon": node.to_dict()})
                    return

                if path.startswith("/api/v1/daemons/") and path.endswith("/ping"):
                    parts = [p for p in path.split("/") if p]
                    if len(parts) == 5:
                        try:
                            node = daemon.registry.ping_node(parts[3])
                            self._send_json(200, {"daemon": node.to_dict()})
                        except KeyError as exc:
                            self._send_json(404, {"error": str(exc)})
                        return

                if path == "/api/v1/dataset/generate":
                    res = daemon.jobs.run_datagen_sync(dict(body.get("recipe") or {}), out_dir=body.get("out_dir"))
                    self._send_json(200, res)
                    return

                if path == "/api/v1/eval/run":
                    res = daemon.jobs.run_eval_sync(
                        teacher_model=str(body.get("teacher_model") or daemon.state.project.base_model_id),
                        student_model=str(body.get("student_model") or daemon.state.project.name),
                        val_jsonl_path=str(body.get("val_jsonl_path") or ""),
                        teacher_url=str(body.get("teacher_url") or ""),
                        student_url=str(body.get("student_url") or ""),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/serve/start":
                    backend = str(body.get("backend_id") or ("_mock" if daemon.state.mock_mode else "ollama"))
                    model_id = str(body.get("model_id") or daemon.state.project.base_model_id)
                    port = int(body["port"]) if body.get("port") else None
                    url = daemon.server_mgr.start_backend(backend, model_id, port=port)
                    daemon.state.active_inference_url = url
                    daemon.state.active_inference_model = model_id
                    self._send_json(200, {"url": url, "backend": backend, "model_id": model_id})
                    return

                if path == "/api/v1/serve/stop":
                    daemon.server_mgr.stop()
                    daemon.state.active_inference_url = ""
                    self._send_json(200, {"stopped": True})
                    return

                if path == "/api/v1/chat":
                    url = daemon.server_mgr.active_url or daemon.state.active_inference_url
                    if not url:
                        backend = "_mock" if daemon.state.mock_mode else "ollama"
                        url = daemon.server_mgr.start_backend(backend, daemon.state.project.base_model_id)
                        daemon.state.active_inference_url = url
                    model = str(body.get("model") or daemon.state.active_inference_model or daemon.state.project.base_model_id)
                    resp = run_chat_turn(
                        base_url=url,
                        model=model,
                        messages=[{"role": "user", "content": str(body.get("prompt", ""))}],
                        thinking_mode=bool(body.get("thinking_mode", False)),
                    )
                    self._send_json(200, {
                        "content": resp.content,
                        "tokens_per_sec": resp.tokens_per_sec,
                        "ttft_ms": resp.ttft_ms,
                    })
                    return

                self._send_json(404, {"error": f"Not found: {path}"})

        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self._log(f"[Daemon] Listening on {self.base_url} (require_api_key={self.config.require_api_key})")
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        self._thread = None
        self.server_mgr.stop()
        self._log("[Daemon] Stopped.")

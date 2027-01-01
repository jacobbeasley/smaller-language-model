"""Remote Daemon Compute Driver — dispatches StageBundles to a remote smallerlm daemon."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Callable, Dict, Optional, Tuple
import urllib.error
import urllib.request

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.daemon.registry import RemoteDaemonStore, build_auth_headers
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()
        self._registry = RemoteDaemonStore(secrets=self._secrets)
        self._cancelled = False
        self._active_node_url: str = ""
        self._active_api_key: str = ""
        self._active_job_id: str = ""

    def _resolve_target(self, spec: ComputeSpec) -> Tuple[str, str, str]:
        """Return (node_label, base_url, api_key)."""
        if spec.daemon_url.strip():
            url = spec.daemon_url.strip().rstrip("/")
            if not url.startswith(("http://", "https://")):
                url = f"http://{url}"
            key = self._secrets.get("SMALLERLM_DAEMON_API_KEY")
            return (spec.daemon_id or url), url, key

        nodes = self._registry.list_nodes()
        if spec.daemon_id:
            node = self._registry.get_node(spec.daemon_id)
            if node is None:
                raise ValueError(f"Remote daemon '{spec.daemon_id}' not found in registry.")
            return node.name, node.url, self._registry.get_api_key(node)

        enabled = [n for n in nodes if n.enabled]
        if enabled:
            node = enabled[0]
            return node.name, node.url, self._registry.get_api_key(node)

        raise ValueError("No remote daemon configured. Add one in Daemon & API or set ComputeSpec.daemon_url.")

    def check_auth(self) -> Dict[str, str]:
        nodes = self._registry.list_nodes()
        if not nodes:
            return {"status": "disconnected", "detail": "No remote daemons registered"}
        online = [n for n in nodes if n.last_status == "online"]
        return {
            "status": "connected" if online else "ready",
            "detail": f"{len(nodes)} remote daemon(s) registered ({len(online)} online)",
        }

    def estimate_cost(self, bundle: StageBundle, spec: ComputeSpec) -> float:
        return 0.0

    def export_dry_run(self, bundle: StageBundle, spec: ComputeSpec, dest_dir: Path) -> Dict[str, Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for rel_path, content in bundle.files.items():
            p = dest_dir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self._secrets.redact_text(content), encoding="utf-8")
            written[rel_path] = p

        target_url = spec.daemon_url or f"<remote-daemon:{spec.daemon_id or 'default'}>"
        payload = {"bundle": bundle.to_dict(), "compute_spec": spec.to_dict()}
        payload_path = dest_dir / "stage_payload.json"
        payload_path.write_text(self._secrets.redact_text(json.dumps(payload, indent=2)), encoding="utf-8")
        written["stage_payload.json"] = payload_path

        sh_body = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"DAEMON_URL=\"${{DAEMON_URL:-{target_url}}}\"\n"
            "AUTH_ARGS=()\n"
            "if [ -n \"${SMALLERLM_DAEMON_API_KEY:-}\" ]; then\n"
            "  AUTH_ARGS=(-H \"Authorization: Bearer ${SMALLERLM_DAEMON_API_KEY}\")\n"
            "fi\n"
            "curl -sS -X POST \"${AUTH_ARGS[@]}\" -H \"Content-Type: application/json\" "
            "--data @stage_payload.json \"$DAEMON_URL/api/v1/jobs/stage\"\n"
        )
        sh_path = dest_dir / "remote_daemon_run.sh"
        sh_path.write_text(sh_body, encoding="utf-8")
        written["remote_daemon_run.sh"] = sh_path
        return written

    def run_stage(
        self,
        bundle: StageBundle,
        spec: ComputeSpec,
        workdir: Path,
        log_cb: Callable[[str], None],
        mock: bool = False,
    ) -> StageResult:
        self._cancelled = False
        self._active_job_id = ""
        t0 = time.monotonic()
        self.export_dry_run(bundle, spec, workdir)

        if mock and not spec.daemon_url and not spec.daemon_id:
            log_cb(f"[RemoteDaemon | {bundle.adapter_name}] Dispatched '{bundle.stage_name}' to simulated remote node.")
            time.sleep(0.15)
            out_dir = Path(bundle.output_dir) if bundle.output_dir else (workdir / "output")
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "remote_stage_stub.json").write_text(
                json.dumps({"adapter": bundle.adapter_name, "remote_mock": True}),
                encoding="utf-8",
            )
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="completed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                output_path=str(out_dir),
            )

        try:
            label, base_url, api_key = self._resolve_target(spec)
        except Exception as exc:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message=str(exc),
            )

        self._active_node_url = base_url
        self._active_api_key = api_key
        headers = build_auth_headers(api_key)
        log_cb(f"[RemoteDaemon | {label}] Submitting stage '{bundle.stage_name}' to {base_url}...")

        try:
            submit_payload = {
                "bundle": bundle.to_dict(),
                "compute_spec": spec.to_dict(),
                "mock": mock,
            }
            req = urllib.request.Request(
                f"{base_url}/api/v1/jobs/stage",
                data=json.dumps(submit_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                submit_res = json.loads(resp.read().decode("utf-8"))
            job_id = submit_res["job"]["job_id"]
            self._active_job_id = job_id
        except Exception as exc:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message=f"Failed to submit stage to {base_url}: {exc}",
            )

        log_offset = 0
        final_job: Dict[str, object] = {}
        timeout_sec = max(60.0, float(spec.timeout_minutes) * 60.0)
        cancel_sent = False
        consecutive_errors = 0
        while True:
            if self._cancelled and not cancel_sent:
                cancel_sent = True
                self.cancel()
            if time.monotonic() - t0 > timeout_sec:
                if not cancel_sent:
                    cancel_sent = True
                    self.cancel()
                return StageResult(
                    stage_id=bundle.stage_id,
                    stage_name=bundle.stage_name,
                    adapter_name=bundle.adapter_name,
                    provider_name=self.name,
                    status="failed",
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message=f"Remote stage timed out after {spec.timeout_minutes} minutes.",
                )
            try:
                log_req = urllib.request.Request(
                    f"{base_url}/api/v1/jobs/{job_id}/logs?offset={log_offset}",
                    headers=headers,
                    method="GET",
                )
                with urllib.request.urlopen(log_req, timeout=10) as resp:
                    log_data = json.loads(resp.read().decode("utf-8"))
                consecutive_errors = 0
                for line in log_data.get("lines", []):
                    log_cb(self._secrets.redact_text(f"[{label}] {line}"))
                log_offset = int(log_data.get("next_offset", log_offset))

                status = str(log_data.get("status", "running"))
                if status in ("completed", "failed", "cancelled"):
                    st_req = urllib.request.Request(
                        f"{base_url}/api/v1/jobs/{job_id}",
                        headers=headers,
                        method="GET",
                    )
                    with urllib.request.urlopen(st_req, timeout=10) as st_resp:
                        final_job = json.loads(st_resp.read().decode("utf-8")).get("job", {})
                    break
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    return StageResult(
                        stage_id=bundle.stage_id,
                        stage_name=bundle.stage_name,
                        adapter_name=bundle.adapter_name,
                        provider_name=self.name,
                        status="failed",
                        elapsed_seconds=round(time.monotonic() - t0, 2),
                        error_message=f"Lost connection to {base_url} after {consecutive_errors} retries: {exc}",
                    )
                time.sleep(min(2.0, 0.25 * consecutive_errors))
                continue
            time.sleep(0.15)

        res_dict = final_job.get("result") if isinstance(final_job.get("result"), dict) else {}
        return StageResult(
            stage_id=bundle.stage_id,
            stage_name=bundle.stage_name,
            adapter_name=bundle.adapter_name,
            provider_name=self.name,
            status=str(final_job.get("status", "failed")),
            elapsed_seconds=round(time.monotonic() - t0, 2),
            output_path=str(final_job.get("output_path") or res_dict.get("output_path") or ""),
            dashboard_url=f"{base_url}/explorer",
            error_message=str(final_job.get("error") or res_dict.get("error_message") or ""),
        )

    def cancel(self) -> None:
        self._cancelled = True
        if self._active_node_url and self._active_job_id:
            try:
                req = urllib.request.Request(
                    f"{self._active_node_url}/api/v1/jobs/{self._active_job_id}/cancel",
                    data=b"{}",
                    headers=build_auth_headers(self._active_api_key),
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=5).close()
            except Exception:
                pass

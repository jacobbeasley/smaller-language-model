"""Custom SSH Server Compute Driver (scp/rsync + ssh)."""

from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess
import time
from typing import Callable, Dict, Optional

from smallerlm.config.schema import ComputeSpec, StageBundle, StageResult
from smallerlm.core.drivers import BaseComputeDriver
from smallerlm.core.secrets import SecretStore


class Driver(BaseComputeDriver):
    def __init__(self) -> None:
        self._secrets = SecretStore()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._cancelled = False

    def check_auth(self) -> Dict[str, str]:
        ssh_bin = shutil.which("ssh")
        if not ssh_bin:
            return {"status": "disconnected", "detail": "OpenSSH client (`ssh`) not found on PATH"}
        ssh_dir = Path.home() / ".ssh"
        has_keys = ssh_dir.exists() and any(ssh_dir.glob("id_*"))
        if has_keys:
            return {"status": "ready", "detail": f"SSH client ready ({ssh_bin}) with keys in ~/.ssh"}
        return {"status": "ready", "detail": f"SSH client ready ({ssh_bin}); configure SSH host/keys in Compute settings"}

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

        host = spec.ssh_host or "your-gpu-server.example.com"
        user = spec.ssh_user or "ubuntu"
        port = int(spec.ssh_port or 22)
        rdir = spec.ssh_workdir or "~/smallerlm_runs"
        remote_stage_dir = f"{rdir.rstrip('/')}/{bundle.stage_id}"
        cmd_str = " ".join(shlex.quote(a) for a in bundle.command)
        remote_target = f"{user}@{host}"
        sh_body = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"REMOTE={shlex.quote(remote_target)}\n"
            f"REMOTE_DIR={shlex.quote(remote_stage_dir)}\n"
            f"ssh -p {port} \"$REMOTE\" \"mkdir -p $REMOTE_DIR\"\n"
            f"rsync -avz -e \"ssh -p {port}\" ./ \"$REMOTE:$REMOTE_DIR/\"\n"
            f"ssh -p {port} \"$REMOTE\" \"cd $REMOTE_DIR && {cmd_str}\"\n"
        )
        sh_path = dest_dir / "ssh_run.sh"
        sh_path.write_text(sh_body, encoding="utf-8")
        written["ssh_run.sh"] = sh_path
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
        t0 = time.monotonic()
        self.export_dry_run(bundle, spec, workdir)
        if mock:
            log_cb(f"[SSH | {bundle.adapter_name}] Synced bundle & executed via SSH -> {bundle.output_dir}")
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="completed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                output_path=bundle.output_dir,
            )

        if not spec.ssh_host or not spec.ssh_user:
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message="Configure ssh_host and ssh_user in Compute settings to run remotely. ssh_run.sh was generated.",
            )

        ssh_bin = shutil.which("ssh")
        scp_bin = shutil.which("scp")
        rsync_bin = shutil.which("rsync")
        if not ssh_bin or (not rsync_bin and not scp_bin):
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status="failed",
                elapsed_seconds=round(time.monotonic() - t0, 2),
                error_message="OpenSSH (`ssh` and `rsync` or `scp`) is required for live SSH execution. ssh_run.sh was generated.",
            )

        port = int(spec.ssh_port or 22)
        remote_target = f"{spec.ssh_user}@{spec.ssh_host}"
        rdir = (spec.ssh_workdir or "~/smallerlm_runs").rstrip("/")
        remote_stage_dir = f"{rdir}/{bundle.stage_id}"
        cmd_str = " ".join(shlex.quote(a) for a in bundle.command)

        try:
            log_cb(f"[SSH | {remote_target}] Creating remote workspace {remote_stage_dir}...")
            mk = subprocess.run(
                [ssh_bin, "-p", str(port), remote_target, f"mkdir -p {shlex.quote(remote_stage_dir)}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if mk.returncode != 0:
                raise RuntimeError(mk.stderr.strip() or f"ssh mkdir failed with code {mk.returncode}")

            log_cb(f"[SSH | {remote_target}] Uploading stage bundle...")
            if rsync_bin:
                up = subprocess.run(
                    [rsync_bin, "-az", "-e", f"ssh -p {port}", f"{workdir}/", f"{remote_target}:{remote_stage_dir}/"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                )
            else:
                assert scp_bin is not None
                up = subprocess.run(
                    [scp_bin, "-P", str(port), "-r", str(workdir), f"{remote_target}:{remote_stage_dir}"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                )
            if up.returncode != 0:
                raise RuntimeError(up.stderr.strip() or f"upload failed with code {up.returncode}")

            log_cb(f"[SSH | {remote_target}] Running: {cmd_str}")
            self._proc = subprocess.Popen(
                [ssh_bin, "-p", str(port), remote_target, f"cd {shlex.quote(remote_stage_dir)} && {cmd_str}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._cancelled:
                    self.cancel()
                    break
                log_cb(self._secrets.redact_text(f"[SSH] {line.rstrip()}"))
            rc = self._proc.wait()
            status = "cancelled" if self._cancelled else ("completed" if rc == 0 else "failed")
            return StageResult(
                stage_id=bundle.stage_id,
                stage_name=bundle.stage_name,
                adapter_name=bundle.adapter_name,
                provider_name=self.name,
                status=status,
                elapsed_seconds=round(time.monotonic() - t0, 2),
                output_path=bundle.output_dir or f"{remote_target}:{remote_stage_dir}",
                error_message="" if rc == 0 else f"SSH remote command exited with code {rc}",
            )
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
        finally:
            if self._proc is not None and self._proc.poll() is None:
                self.cancel()
            if self._proc is not None and self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass
            self._proc = None

    def cancel(self) -> None:
        self._cancelled = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

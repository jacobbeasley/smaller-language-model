"""Hugging Face Hub integration: search, download, upload/large-folder, cache, and Model Cards."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, List, Optional
import urllib.parse
import urllib.request

from smallerlm.config.schema import EvalReport, ModelEntry
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.secrets import SecretStore
from smallerlm.core.state import load_defaults


LARGE_FOLDER_THRESHOLD_BYTES = 1_500_000_000  # 1.5 GB


class HFHubClient:
    """Wraps modern `hf` CLI and Hugging Face REST API."""

    def __init__(self) -> None:
        self._env_mgr = EnvManager()
        self._secrets = SecretStore()

    def _hf_bin(self) -> str:
        return self._env_mgr.resolve_cli("env_cloud_hf", "hf")

    def _env_with_token(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        tok = self._secrets.get("HF_TOKEN")
        if tok:
            env["HF_TOKEN"] = tok
        return env

    def _run_hf(self, cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._env_with_token(),
                timeout=timeout,
            )
        except FileNotFoundError:
            return subprocess.CompletedProcess(
                cmd,
                returncode=127,
                stdout="",
                stderr=f"CLI '{cmd[0]}' not found. Install 'env_cloud_hf' or 'huggingface_hub'.",
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(
                cmd,
                returncode=124,
                stdout="",
                stderr=f"Command timed out after {timeout}s: {' '.join(cmd)}",
            )

    def get_starter_models(self) -> List[ModelEntry]:
        defaults = load_defaults()
        return [ModelEntry.from_dict(m) for m in defaults.get("models", [])]

    def search_models(self, query: str, limit: int = 12, mock: bool = False) -> List[Dict[str, Any]]:
        if mock:
            starters = [
                {
                    "id": m.id,
                    "likes": 1200,
                    "downloads": 85000,
                    "pipeline_tag": "text-generation",
                    "license": m.license,
                    "gated": m.gated,
                }
                for m in self.get_starter_models()
                if not query or query.lower() in m.id.lower() or query.lower() in m.description.lower()
            ]
            return starters[:limit]

        q = urllib.parse.quote(query.strip())
        url = f"https://huggingface.co/api/models?search={q}&limit={limit}&sort=downloads&direction=-1"
        req = urllib.request.Request(url, headers={"User-Agent": "SmallerLanguageModel/0.1"})
        tok = self._secrets.get("HF_TOKEN")
        if tok:
            req.add_header("Authorization", f"Bearer {tok}")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results: List[Dict[str, Any]] = []
        for item in data:
            results.append({
                "id": item.get("id", ""),
                "likes": item.get("likes", 0),
                "downloads": item.get("downloads", 0),
                "pipeline_tag": item.get("pipeline_tag", ""),
                "gated": bool(item.get("gated", False)),
            })
        return results

    def build_download_command(self, repo_id: str, local_dir: Optional[str] = None, include: Optional[str] = None) -> List[str]:
        cmd = [self._hf_bin(), "download", repo_id]
        if local_dir:
            cmd.extend(["--local-dir", local_dir])
        if include:
            cmd.extend(["--include", include])
        return cmd

    def download_model(
        self,
        repo_id: str,
        local_dir: Optional[str | Path] = None,
        include: Optional[str] = None,
        log_cb: Optional[Callable[[str], None]] = None,
        mock: bool = False,
    ) -> Dict[str, Any]:
        target_dir = Path(local_dir) if local_dir else (Path.home() / ".smallerlm" / "models" / repo_id.replace("/", "__"))
        target_dir.mkdir(parents=True, exist_ok=True)
        if mock:
            if log_cb:
                log_cb(f"[HF Mock] Downloaded {repo_id} -> {target_dir}")
            (target_dir / "config.json").write_text(json.dumps({"model_id": repo_id, "mock": True}, indent=2), encoding="utf-8")
            return {"ok": True, "local_dir": str(target_dir), "repo_id": repo_id}

        cmd = self.build_download_command(repo_id, local_dir=str(target_dir), include=include)
        proc = self._run_hf(cmd)
        if proc.returncode != 0:
            err = proc.stderr or proc.stdout
            if "401" in err or "403" in err or "gated" in err.lower():
                return {"ok": False, "error": f"Gated or private repo '{repo_id}'. Accept license on huggingface.co and set HF_TOKEN."}
            return {"ok": False, "error": err}
        if log_cb:
            log_cb(proc.stdout)
        return {"ok": True, "local_dir": str(target_dir), "repo_id": repo_id}

    def generate_model_card(
        self,
        repo_id: str,
        base_model_id: str,
        eval_report: Optional[EvalReport] = None,
        description: str = "",
    ) -> str:
        """Generate a Hugging Face README.md Model Card with optional Before vs. After Scorecard."""
        lines = [
            "---",
            "license: apache-2.0",
            "tags:",
            "- smallerlm",
            "- custom-llm",
            f"base_model: {base_model_id}",
            "---",
            "",
            f"# {repo_id}",
            "",
            "![Built with SmallerLanguageModel](https://img.shields.io/badge/Built%20with-SmallerLanguageModel-F97316?style=flat-square)",
            "",
            description or f"Custom model built from `{base_model_id}` using SmallerLanguageModel (`smallerlm`).",
            "",
        ]
        if eval_report is not None:
            lines.extend([
                "## Before vs. After Evaluation Scorecard",
                "",
                "| Metric | Original Teacher | New SmallerLanguageModel |",
                "|---|---|---|",
                f"| Model | `{eval_report.teacher_model}` | `{eval_report.student_model}` |",
                f"| Throughput | {eval_report.teacher_tok_s:.1f} tok/s | {eval_report.student_tok_s:.1f} tok/s ({eval_report.speedup_factor:.2f}x) |",
                f"| Time to First Token | {eval_report.teacher_ttft_ms:.0f} ms | {eval_report.student_ttft_ms:.0f} ms |",
                f"| Footprint | {eval_report.teacher_size_gb:.2f} GB | {eval_report.student_size_gb:.2f} GB |",
                f"| Quality Retention | 100.0% | **{eval_report.quality_retention_pct:.1f}%** |",
                "",
            ])
        lines.extend([
            "## Reproducibility",
            "",
            "Created with [SmallerLanguageModel](https://github.com/jacobbeasley) — Zero-Dependency Desktop GUI for Custom LLMs.",
            "",
        ])
        return "\n".join(lines)

    def build_upload_command(
        self,
        local_folder: str | Path,
        repo_id: str,
        repo_type: str = "model",
        private: bool = False,
        total_bytes: Optional[int] = None,
    ) -> List[str]:
        folder = Path(local_folder)
        if total_bytes is None and folder.exists():
            total_bytes = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        use_large = (total_bytes or 0) >= LARGE_FOLDER_THRESHOLD_BYTES
        subcmd = "upload-large-folder" if use_large else "upload"
        cmd = [self._hf_bin(), subcmd, repo_id, str(folder), "--repo-type", repo_type]
        if private:
            cmd.append("--private")
        return cmd

    def publish_folder(
        self,
        local_folder: str | Path,
        repo_id: str,
        repo_type: str = "model",
        private: bool = False,
        base_model_id: str = "Qwen/Qwen3-4B",
        eval_report: Optional[EvalReport] = None,
        mock: bool = False,
    ) -> Dict[str, Any]:
        folder = Path(local_folder)
        folder.mkdir(parents=True, exist_ok=True)
        readme = folder / "README.md"
        if repo_type == "model":
            readme.write_text(
                self.generate_model_card(repo_id=repo_id, base_model_id=base_model_id, eval_report=eval_report),
                encoding="utf-8",
            )
        cmd = self.build_upload_command(folder, repo_id=repo_id, repo_type=repo_type, private=private)
        if mock:
            return {
                "ok": True,
                "url": f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}",
                "command": " ".join(cmd),
                "readme_path": str(readme),
            }
        proc = self._run_hf(cmd)
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr or proc.stdout}
        return {
            "ok": True,
            "url": f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}",
            "command": " ".join(cmd),
        }

    def list_cache(self, mock: bool = False) -> str:
        if mock:
            return "REPO ID                SIZE     LAST ACCESSED\nQwen/Qwen3-4B          2.5 GB   just now\nQwen/Qwen3-0.6B        0.5 GB   today"
        proc = self._run_hf([self._hf_bin(), "cache", "list"])
        return proc.stdout if proc.returncode == 0 else (proc.stderr or "Unable to list HF cache.")

    def prune_cache(self, mock: bool = False) -> str:
        if mock:
            return "Pruned 0.0 GB of unused cache entries (mock)."
        proc = self._run_hf([self._hf_bin(), "cache", "prune", "--yes"])
        return proc.stdout if proc.returncode == 0 else (proc.stderr or "Cache prune failed.")

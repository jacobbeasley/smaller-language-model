"""Isolated LiteLLM synthetic data worker with budget cap & resumable draft.jsonl."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from smallerlm.config.schema import DatasetRecipeConfig
from smallerlm.core.dataset_studio.doc_chunker import chunk_text, extract_text_from_file
from smallerlm.core.dataset_studio.pii_scrubber import scrub_pii
from smallerlm.core.dataset_studio.recipes import build_prompt_chain
from smallerlm.core.env_manager import EnvManager
from smallerlm.core.secrets import SecretStore


def load_draft_rows(draft_path: Path) -> List[Dict[str, Any]]:
    if not draft_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in draft_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_draft_row(draft_path: Path, row: Dict[str, Any]) -> None:
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    with draft_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_dataset(
    cfg: DatasetRecipeConfig,
    workdir: Path,
    mock: bool = False,
    mcp_tools: Optional[List[Dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[int, int, float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Generate synthetic dataset rows with PII scrubbing, budget cap, and draft.jsonl checkpointing."""
    workdir.mkdir(parents=True, exist_ok=True)
    draft_path = workdir / "draft.jsonl"
    existing = load_draft_rows(draft_path)
    total_redactions = 0

    # Prepare context chunks if docs_to_qa
    context_chunks: List[str] = []
    for fpath in cfg.source_files:
        try:
            raw_txt = extract_text_from_file(fpath)
            if cfg.scrub_pii:
                res = scrub_pii(raw_txt)
                raw_txt = res.text
                total_redactions += res.total_redactions
            context_chunks.extend(chunk_text(raw_txt))
        except Exception as exc:
            if progress_cb:
                progress_cb(len(existing), cfg.target_rows, 0.0, f"Warning reading {fpath}: {exc}")

    domain_desc = cfg.domain_description
    if cfg.scrub_pii and domain_desc:
        res = scrub_pii(domain_desc)
        domain_desc = res.text
        total_redactions += res.total_redactions

    scrubbed_cfg = DatasetRecipeConfig.from_dict(cfg.to_dict())
    scrubbed_cfg.domain_description = domain_desc
    chain = build_prompt_chain(scrubbed_cfg, mcp_tools=mcp_tools)

    if mock:
        return _run_mock_generation(
            cfg=scrubbed_cfg,
            draft_path=draft_path,
            existing=existing,
            context_chunks=context_chunks,
            total_redactions=total_redactions,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )

    mgr = EnvManager()
    py = mgr.python_executable("env_datagen")
    if not py.exists():
        raise RuntimeError(
            "Dataset Studio requires 'env_datagen' (LiteLLM). Install it under Environments -> Dataset Studio, or use --mock mode."
        )

    job_spec = {
        "cfg": scrubbed_cfg.to_dict(),
        "chain": chain,
        "context_chunks": context_chunks,
        "draft_path": str(draft_path),
        "existing_count": len(existing),
    }
    spec_path = workdir / "datagen_job.json"
    spec_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update(SecretStore().export_env_dict())
    repo_root = str(Path(__file__).resolve().parents[3])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    proc = subprocess.Popen(
        [str(py), str(Path(__file__).resolve()), "--run-job", str(spec_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    spent_usd = 0.0
    stopped_budget = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_check and cancel_check():
                proc.terminate()
                break
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
                spent_usd = float(evt.get("spent_usd", spent_usd))
                if evt.get("budget_stopped"):
                    stopped_budget = True
                if progress_cb:
                    progress_cb(int(evt.get("count", 0)), cfg.target_rows, spent_usd, str(evt.get("msg", "")))
            except json.JSONDecodeError:
                if progress_cb:
                    progress_cb(len(existing), cfg.target_rows, spent_usd, line)

        rc = proc.wait()
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
    if rc != 0 and not (cancel_check and cancel_check()):
        raise RuntimeError(f"Dataset Studio worker exited with code {rc}")
    rows = load_draft_rows(draft_path)
    return {
        "rows": rows,
        "draft_path": str(draft_path),
        "spent_usd": round(spent_usd, 4),
        "redactions": total_redactions,
        "budget_stopped": stopped_budget,
    }


def _run_mock_generation(
    cfg: DatasetRecipeConfig,
    draft_path: Path,
    existing: List[Dict[str, Any]],
    context_chunks: List[str],
    total_redactions: int,
    progress_cb: Optional[Callable[[int, int, float, str], None]],
    cancel_check: Optional[Callable[[], bool]],
) -> Dict[str, Any]:
    spent_usd = round(len(existing) * 0.002, 4)
    budget_stopped = False
    est_cost_per_row = 0.002

    for i in range(len(existing), cfg.target_rows):
        if cancel_check and cancel_check():
            break
        if cfg.hard_budget_usd > 0 and (spent_usd + est_cost_per_row) > cfg.hard_budget_usd:
            budget_stopped = True
            if progress_cb:
                progress_cb(i, cfg.target_rows, spent_usd, f"Hard USD Budget Cap (${cfg.hard_budget_usd:.2f}) reached. Checkpointed {i} rows.")
            break

        domain = cfg.domain_description or "custom assistant"
        if cfg.recipe_type == "dpo_pairs":
            row: Dict[str, Any] = {
                "prompt": f"[{domain}] Explain step-by-step best practice #{i + 1}.",
                "chosen": f"Detailed, structured expert guidance for scenario #{i + 1} in {domain}.",
                "rejected": f"Short incomplete answer #{i + 1}.",
                "judge_score": 4.6,
            }
        elif cfg.recipe_type == "mcp_traces":
            row = {
                "messages": [
                    {"role": "system", "content": cfg.system_prompt},
                    {"role": "user", "content": f"Look up current details for {domain} topic #{i + 1}."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": f"{domain} topic {i + 1}", "max_results": 3})}}],
                    },
                    {"role": "tool", "tool_call_id": f"call_{i}", "content": f"Search result summary for {domain} #{i + 1}."},
                    {"role": "assistant", "content": f"Based on the search results, here is the verified answer for #{i + 1}."},
                ],
                "judge_score": 4.7,
            }
        elif cfg.recipe_type == "docs_to_qa" and context_chunks:
            chunk = context_chunks[i % len(context_chunks)]
            snippet = chunk[:120].replace("\n", " ")
            row = {
                "messages": [
                    {"role": "system", "content": cfg.system_prompt},
                    {"role": "user", "content": f"Based on the document excerpt ('{snippet}...'), what is key takeaway #{i + 1}?"},
                    {"role": "assistant", "content": f"According to the provided document, takeaway #{i + 1} focuses on: {snippet}."},
                ],
                "judge_score": 4.5,
            }
        else:
            row = {
                "messages": [
                    {"role": "system", "content": cfg.system_prompt},
                    {"role": "user", "content": f"Provide an example {domain} request #{i + 1}."},
                    {"role": "assistant", "content": f"Here is a thorough, accurate response for {domain} request #{i + 1}."},
                ],
                "judge_score": 4.4 + (i % 5) * 0.1,
            }

        append_draft_row(draft_path, row)
        spent_usd = round(spent_usd + est_cost_per_row, 4)
        if progress_cb:
            progress_cb(i + 1, cfg.target_rows, spent_usd, f"Generated row {i + 1}/{cfg.target_rows}")

    rows = load_draft_rows(draft_path)
    return {
        "rows": rows,
        "draft_path": str(draft_path),
        "spent_usd": round(spent_usd, 4),
        "redactions": total_redactions,
        "budget_stopped": budget_stopped,
    }


def _subprocess_main(spec_path: str) -> int:
    """Entry point executed inside isolated env_datagen with litellm installed."""
    import litellm  # type: ignore[import-not-found]

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    cfg = DatasetRecipeConfig.from_dict(spec["cfg"])
    chain = spec["chain"]
    chunks = spec.get("context_chunks", [])
    draft_path = Path(spec["draft_path"])
    existing_count = int(spec.get("existing_count", 0))
    spent_usd = 0.0

    for i in range(existing_count, cfg.target_rows):
        if cfg.hard_budget_usd > 0 and spent_usd >= cfg.hard_budget_usd:
            print(json.dumps({"count": i, "spent_usd": spent_usd, "budget_stopped": True, "msg": "Budget cap reached."}), flush=True)
            break

        ctx = chunks[i % len(chunks)] if chunks else ""
        step3 = chain.get("step3_responses", "")
        if cfg.recipe_type == "dpo_pairs":
            schema_hint = 'Return strict JSON: {"prompt": "...", "chosen": "...", "rejected": "..."}'
        else:
            schema_hint = 'Return strict JSON: {"user": "...", "assistant": "..."}'
        prompt = (
            f"{chain['step1_topics']}\n"
            f"{chain['step2_instructions']}\n"
            f"{step3}\n"
            f"{schema_hint}\n"
            f"Context:\n{ctx}\nRow index: {i + 1}"
        )
        resp = None
        for attempt in range(3):
            try:
                resp = litellm.completion(
                    model=cfg.generator_model,
                    messages=[
                        {"role": "system", "content": cfg.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )
                break
            except Exception:
                time.sleep(2**attempt)
        if resp is None:
            continue

        content = (resp.choices[0].message.content or "").strip()
        try:
            cost = float(litellm.completion_cost(completion_response=resp))
        except Exception:
            cost = 0.002
        spent_usd += cost

        parsed_obj: Dict[str, Any] = {}
        try:
            cleaned = content
            if cleaned.startswith("```"):
                cleaned = "\n".join(cleaned.splitlines()[1:-1]).strip()
            candidate = json.loads(cleaned)
            if isinstance(candidate, dict):
                parsed_obj = candidate
        except Exception:
            parsed_obj = {}

        if cfg.recipe_type == "dpo_pairs":
            row: Dict[str, Any] = {
                "prompt": str(parsed_obj.get("prompt") or f"Task #{i + 1}: {cfg.domain_description}"),
                "chosen": str(parsed_obj.get("chosen") or content),
                "rejected": str(parsed_obj.get("rejected") or ""),
            }
        else:
            user_text = str(parsed_obj.get("user") or f"Task #{i + 1}: {cfg.domain_description}")
            asst_text = str(parsed_obj.get("assistant") or content)
            row = {
                "messages": [
                    {"role": "system", "content": cfg.system_prompt},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": asst_text},
                ],
            }

        judge_score = 4.5
        if cfg.enable_judge and cfg.judge_model:
            try:
                j_resp = litellm.completion(
                    model=cfg.judge_model,
                    messages=[
                        {"role": "system", "content": "Rate this training example from 1.0 to 5.0 as a single number."},
                        {"role": "user", "content": json.dumps(row)},
                    ],
                    temperature=0.0,
                )
                j_txt = (j_resp.choices[0].message.content or "").strip()
                try:
                    spent_usd += float(litellm.completion_cost(completion_response=j_resp))
                except Exception:
                    spent_usd += 0.0005
                import re as _re
                m = _re.search(r"([1-5](?:\.\d+)?)", j_txt)
                if m:
                    judge_score = max(1.0, min(5.0, float(m.group(1))))
            except Exception:
                pass
        row["judge_score"] = judge_score
        append_draft_row(draft_path, row)
        print(json.dumps({"count": i + 1, "spent_usd": round(spent_usd, 4), "msg": f"Generated row {i + 1}/{cfg.target_rows}"}), flush=True)

    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-job":
        sys.exit(_subprocess_main(sys.argv[2]))

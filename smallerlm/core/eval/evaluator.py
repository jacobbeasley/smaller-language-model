"""Automated Before vs. After Evaluation Scorecard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from smallerlm.config.schema import EvalMetricRow, EvalReport
from smallerlm.core.inference.chat_loop import run_chat_turn
from smallerlm.core.state import utc_now_iso


def _token_overlap_score(expected: str, actual: str) -> float:
    exp_words = set(expected.lower().split())
    act_words = set(actual.lower().split())
    if not exp_words:
        return 100.0 if actual.strip() else 0.0
    return round(100.0 * len(exp_words & act_words) / len(exp_words), 1)


def run_evaluation(
    teacher_model: str,
    student_model: str,
    val_jsonl_path: Optional[str | Path] = None,
    teacher_url: str = "",
    student_url: str = "",
    teacher_size_gb: float = 8.0,
    student_size_gb: float = 2.5,
    max_samples: int = 10,
    mock: bool = False,
) -> EvalReport:
    samples: List[Dict[str, str]] = []
    if val_jsonl_path:
        val_p = Path(val_jsonl_path)
        if not val_p.exists():
            raise FileNotFoundError(f"Validation dataset not found: {val_p}")
        for line in val_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "messages" in obj:
                u = next((m.get("content", "") for m in obj["messages"] if m.get("role") == "user"), "")
                a = next((m.get("content", "") for m in obj["messages"] if m.get("role") == "assistant"), "")
                samples.append({"prompt": u, "expected": a})
            elif "prompt" in obj:
                samples.append({"prompt": str(obj["prompt"]), "expected": str(obj.get("chosen", ""))})
            if len(samples) >= max_samples:
                break

    if not mock:
        if not teacher_url or not student_url:
            raise ValueError(
                "Live evaluation requires both 'teacher_url' and 'student_url' "
                "(OpenAI-compatible /v1 endpoints), or pass mock=True."
            )

    if not samples:
        samples = [
            {"prompt": "Summarize key benefits of local model quantization.", "expected": "Lower VRAM usage and faster token generation."},
            {"prompt": "Explain when to use an MCP tool vs fine-tuning.", "expected": "Use MCP for live data and fine-tuning for style or domain reasoning."},
            {"prompt": "Return a JSON object with status='ok'.", "expected": '{"status": "ok"}'},
        ]

    rows: List[EvalMetricRow] = []
    for idx, s in enumerate(samples):
        if mock:
            t_tok = 22.0 + idx * 0.5
            s_tok = 68.0 + idx * 1.1
            t_ttft = 185.0
            s_ttft = 62.0
            t_out = s["expected"]
            s_out = s["expected"]
            ret = 96.5
        else:
            t_resp = run_chat_turn(teacher_url, teacher_model, [{"role": "user", "content": s["prompt"]}], mock=False)
            s_resp = run_chat_turn(student_url, student_model, [{"role": "user", "content": s["prompt"]}], mock=False)
            t_tok = t_resp.tokens_per_sec
            s_tok = s_resp.tokens_per_sec
            t_ttft = t_resp.ttft_ms
            s_ttft = s_resp.ttft_ms
            t_out = t_resp.content
            s_out = s_resp.content
            ret = _token_overlap_score(s["expected"] or t_out, s_out)

        rows.append(
            EvalMetricRow(
                prompt=s["prompt"],
                expected=s["expected"],
                teacher_output=t_out,
                student_output=s_out,
                teacher_tok_s=t_tok,
                student_tok_s=s_tok,
                teacher_ttft_ms=t_ttft,
                student_ttft_ms=s_ttft,
                retention_score=ret,
            )
        )

    n = max(1, len(rows))
    avg_t_tok = round(sum(r.teacher_tok_s for r in rows) / n, 1)
    avg_s_tok = round(sum(r.student_tok_s for r in rows) / n, 1)
    avg_t_ttft = round(sum(r.teacher_ttft_ms for r in rows) / n, 1)
    avg_s_ttft = round(sum(r.student_ttft_ms for r in rows) / n, 1)
    avg_ret = round(sum(r.retention_score for r in rows) / n, 1)
    speedup = round(avg_s_tok / max(0.1, avg_t_tok), 2)

    return EvalReport(
        teacher_model=teacher_model,
        student_model=student_model,
        num_samples=len(rows),
        teacher_tok_s=avg_t_tok,
        student_tok_s=avg_s_tok,
        speedup_factor=speedup,
        teacher_ttft_ms=avg_t_ttft,
        student_ttft_ms=avg_s_ttft,
        teacher_size_gb=teacher_size_gb,
        student_size_gb=student_size_gb,
        quality_retention_pct=avg_ret,
        created_at=utc_now_iso(),
        rows=rows,
    )


def render_scorecard_markdown(report: EvalReport) -> str:
    lines = [
        "# Before vs. After Evaluation Scorecard",
        "",
        "| Metric | Original Teacher | New SmallerLanguageModel |",
        "|---|---|---|",
        f"| Model | `{report.teacher_model}` | `{report.student_model}` |",
        f"| Throughput | {report.teacher_tok_s:.1f} tok/s | {report.student_tok_s:.1f} tok/s ({report.speedup_factor:.2f}x) |",
        f"| TTFT | {report.teacher_ttft_ms:.0f} ms | {report.student_ttft_ms:.0f} ms |",
        f"| Footprint | {report.teacher_size_gb:.2f} GB | {report.student_size_gb:.2f} GB |",
        f"| Quality Retention | 100.0% | **{report.quality_retention_pct:.1f}%** |",
    ]
    return "\n".join(lines)

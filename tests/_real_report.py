"""Structured Markdown + HTML report generator for real model-training/pruning tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MetricComparison:
    label: str
    before: str
    after: str
    delta: str = ""


@dataclass
class BeforeAfterComparison:
    question: str
    expected: str = ""
    before_answer: str = ""
    after_answer: str = ""
    before_metric: str = ""
    after_metric: str = ""
    passed: bool = True


@dataclass
class RealTestCaseReport:
    test_id: str
    title: str
    description: str
    status: str  # "PASS" | "FAIL"
    elapsed_seconds: float = 0.0
    base_model: str = ""
    output_model: str = ""
    process_steps: List[str] = field(default_factory=list)
    training_data: str = ""
    notes: str = ""
    driver_id: str = ""
    metrics: List[MetricComparison] = field(default_factory=list)
    comparisons: List[BeforeAfterComparison] = field(default_factory=list)


def default_report_dir() -> Path:
    env_dir = os.environ.get("SMALLERLM_REPORT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1] / "reports"


class RealTestReportCollector:
    """Collects RealTestCaseReport entries and renders Markdown + HTML reports."""

    def __init__(self, report_dir: Optional[Path] = None) -> None:
        self.report_dir = report_dir or default_report_dir()
        self.cases: Dict[str, RealTestCaseReport] = {}

    def record(self, case: RealTestCaseReport) -> None:
        self.cases[case.test_id] = case

    def write_reports(self) -> Dict[str, Path]:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        md_path = self.report_dir / "real_test_report.md"
        html_path = self.report_dir / "real_test_report.html"
        json_path = self.report_dir / "real_test_report.json"

        ordered = list(self.cases.values())
        json_path.write_text(
            json.dumps([asdict(c) for c in ordered], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        md_path.write_text(self.render_markdown(ordered), encoding="utf-8")
        html_path.write_text(self.render_html(ordered), encoding="utf-8")
        out: Dict[str, Path] = {"markdown": md_path, "html": html_path, "json": json_path}

        by_driver: Dict[str, List[RealTestCaseReport]] = {}
        for c in ordered:
            if c.driver_id:
                by_driver.setdefault(c.driver_id, []).append(c)
        for drv_id, drv_cases in by_driver.items():
            d_md = self.report_dir / f"driver_{drv_id}.md"
            d_html = self.report_dir / f"driver_{drv_id}.html"
            d_json = self.report_dir / f"driver_{drv_id}.json"
            d_json.write_text(json.dumps([asdict(c) for c in drv_cases], indent=2, ensure_ascii=False), encoding="utf-8")
            d_md.write_text(self.render_markdown(drv_cases, title_suffix=f"Driver: {drv_id}"), encoding="utf-8")
            d_html.write_text(self.render_html(drv_cases, title_suffix=f"Driver: {drv_id}"), encoding="utf-8")
            out[f"driver_{drv_id}_html"] = d_html
            out[f"driver_{drv_id}_md"] = d_md
        return out

    def render_markdown(self, cases: Optional[List[RealTestCaseReport]] = None, title_suffix: str = "") -> str:
        ordered = cases if cases is not None else list(self.cases.values())
        passed = sum(1 for c in ordered if c.status == "PASS")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        heading = "# SmallerLanguageModel — Real Model Training & Pruning Report"
        if title_suffix:
            heading += f" ({title_suffix})"
        lines: List[str] = [
            heading,
            "",
            f"- **Generated**: {now}",
            f"- **Tests Recorded**: {len(ordered)} ({passed} passed, {len(ordered) - passed} failed)",
            "",
            "## Executive Summary",
            "",
            "| Test | Status | Base Model | Output / Config | Duration |",
            "|---|---|---|---|---|",
        ]
        for c in ordered:
            badge = "PASS" if c.status == "PASS" else "FAIL"
            lines.append(
                f"| `{c.test_id}` — {c.title} | **{badge}** | `{c.base_model}` | `{c.output_model}` | {c.elapsed_seconds:.1f}s |"
            )

        for c in ordered:
            lines.extend(["", "---", "", f"## {c.title} (`{c.status}`)", ""])
            lines.append(f"**Test ID**: `{c.test_id}` · **Duration**: {c.elapsed_seconds:.1f}s  ")
            if c.base_model or c.output_model:
                lines.append(f"**Base Model**: `{c.base_model}` → **Result**: `{c.output_model}`")
            lines.extend(["", f"**Description**: {c.description}", ""])
            if c.process_steps:
                lines.append("### Process")
                for idx, step in enumerate(c.process_steps, 1):
                    lines.append(f"{idx}. {step}")
                lines.append("")
            if c.training_data:
                lines.extend(["### Training / Calibration Data", "", c.training_data, ""])
            if c.notes:
                lines.extend([f"> **Notes**: {c.notes}", ""])
            if c.metrics:
                lines.extend([
                    "### Model Size & Parameter Metrics",
                    "",
                    "| Metric | Before | After | Delta / Change |",
                    "|---|---|---|---|",
                ])
                for m in c.metrics:
                    lines.append(
                        f"| **{self._esc_md(m.label)}** | `{self._esc_md(m.before)}` | `{self._esc_md(m.after)}` | {self._esc_md(m.delta)} |"
                    )
                lines.append("")
            if c.comparisons:
                lines.extend([
                    "### Before vs. After Results (Same Questions)",
                    "",
                    "| Result | Question | Expected | Before (Base Model) | After (Trained / Pruned) |",
                    "|---|---|---|---|---|",
                ])
                for row in c.comparisons:
                    st = "PASS" if row.passed else "FAIL"
                    b_txt = self._md_cell(row.before_answer, row.before_metric)
                    a_txt = self._md_cell(row.after_answer, row.after_metric)
                    lines.append(
                        f"| **{st}** | {self._esc_md(row.question)} | {self._esc_md(row.expected)} | {b_txt} | {a_txt} |"
                    )
                lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _esc_md(text: str) -> str:
        return (text or "—").replace("\n", " ").replace("|", "\\|").strip()

    @classmethod
    def _md_cell(cls, answer: str, metric: str) -> str:
        ans = cls._esc_md(answer)
        if metric:
            return f"{ans}<br/>`{cls._esc_md(metric)}`"
        return ans

    def render_html(self, cases: Optional[List[RealTestCaseReport]] = None, title_suffix: str = "") -> str:
        ordered = cases if cases is not None else list(self.cases.values())
        passed = sum(1 for c in ordered if c.status == "PASS")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        h1_title = "SmallerLanguageModel — Real Model Training &amp; Pruning Report"
        if title_suffix:
            h1_title += f" ({html.escape(title_suffix)})"
        cards_html: List[str] = []
        for c in ordered:
            badge_cls = "pass" if c.status == "PASS" else "fail"
            steps_html = "".join(f"<li>{html.escape(s)}</li>" for s in c.process_steps)
            rows_html: List[str] = []
            for row in c.comparisons:
                r_cls = "pass" if row.passed else "fail"
                r_lbl = "PASS" if row.passed else "FAIL"
                b_met = f"<div class='metric'>{html.escape(row.before_metric)}</div>" if row.before_metric else ""
                a_met = f"<div class='metric'>{html.escape(row.after_metric)}</div>" if row.after_metric else ""
                rows_html.append(
                    f"<tr>"
                    f"<td><span class='badge {r_cls}'>{r_lbl}</span></td>"
                    f"<td class='q'>{html.escape(row.question)}<div class='exp'>Expected: {html.escape(row.expected or '—')}</div></td>"
                    f"<td>{html.escape(row.before_answer or '—')}{b_met}</td>"
                    f"<td>{html.escape(row.after_answer or '—')}{a_met}</td>"
                    f"</tr>"
                )
            table_html = (
                "<table><thead><tr><th>Status</th><th>Question</th><th>Before (Base Model)</th><th>After (Trained / Pruned)</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                if rows_html
                else ""
            )
            notes_html = f"<div class='notes'>{html.escape(c.notes)}</div>" if c.notes else ""
            data_html = f"<div class='meta-box'><strong>Training / Calibration Data:</strong> {html.escape(c.training_data)}</div>" if c.training_data else ""
            metrics_rows = "".join(
                f"<tr><td><strong>{html.escape(m.label)}</strong></td><td><code>{html.escape(m.before)}</code></td><td><code>{html.escape(m.after)}</code></td><td>{html.escape(m.delta or '—')}</td></tr>"
                for m in c.metrics
            )
            metrics_html = (
                "<table><thead><tr><th>Metric</th><th>Before</th><th>After</th><th>Delta / Change</th></tr></thead>"
                f"<tbody>{metrics_rows}</tbody></table>"
                if c.metrics
                else ""
            )
            cards_html.append(
                f"<section class='card'>"
                f"<div class='card-head'><div><h2>{html.escape(c.title)}</h2><div class='sub'>{html.escape(c.test_id)} · {c.elapsed_seconds:.1f}s · <code>{html.escape(c.base_model)}</code> → <code>{html.escape(c.output_model)}</code></div></div>"
                f"<span class='badge {badge_cls}'>{html.escape(c.status)}</span></div>"
                f"<p>{html.escape(c.description)}</p>"
                f"<div class='meta-box'><strong>Process:</strong><ol>{steps_html}</ol></div>"
                f"{data_html}{notes_html}{metrics_html}{table_html}"
                f"</section>"
            )

        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            "<title>SmallerLanguageModel — Real Model Test Report</title>"
            "<style>"
            "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:32px;line-height:1.55;}"
            ".wrap{max-width:1180px;margin:0 auto;}"
            "h1{margin:0 0 6px;font-size:1.75rem;color:#fff;} .hdr-sub{color:#94a3b8;margin-bottom:24px;font-size:.92rem;}"
            ".kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-bottom:24px;}"
            ".kpi{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;}"
            ".kpi .val{font-size:1.6rem;font-weight:700;color:#fff;} .kpi .lbl{font-size:.82rem;color:#94a3b8;}"
            ".card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:22px;margin-bottom:22px;}"
            ".card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:10px;}"
            ".card h2{margin:0;font-size:1.2rem;color:#f8fafc;} .sub{font-size:.82rem;color:#94a3b8;margin-top:3px;}"
            "code{background:#0f172a;padding:2px 6px;border-radius:4px;font-size:.82rem;color:#93c5fd;}"
            ".badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:.75rem;font-weight:700;}"
            ".badge.pass{background:#064e3b;color:#6ee7b7;} .badge.fail{background:#7f1d1d;color:#fca5a5;}"
            ".meta-box{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:12px 14px;margin:12px 0;font-size:.9rem;}"
            ".meta-box ol{margin:6px 0 0 18px;padding:0;}"
            ".notes{background:#172554;border-left:3px solid #3b82f6;padding:10px 14px;border-radius:6px;margin:10px 0;font-size:.88rem;color:#bfdbfe;}"
            "table{width:100%;border-collapse:collapse;margin-top:14px;font-size:.88rem;}"
            "th,td{border:1px solid #334155;padding:10px 12px;text-align:left;vertical-align:top;}"
            "th{background:#0f172a;color:#cbd5e1;font-weight:600;}"
            ".q{font-weight:600;color:#f8fafc;width:22%;} .exp{font-weight:400;font-size:.78rem;color:#94a3b8;margin-top:4px;}"
            ".metric{margin-top:6px;font-family:monospace;font-size:.78rem;color:#93c5fd;}"
            "</style></head><body><div class='wrap'>"
            "<h1>" + h1_title + "</h1>"
            f"<div class='hdr-sub'>Generated {html.escape(now)}</div>"
            "<div class='kpis'>"
            f"<div class='kpi'><div class='val'>{len(ordered)}</div><div class='lbl'>Model Tests Run</div></div>"
            f"<div class='kpi'><div class='val'>{passed}</div><div class='lbl'>Passed</div></div>"
            f"<div class='kpi'><div class='val'>{len(ordered) - passed}</div><div class='lbl'>Failed</div></div>"
            "</div>"
            f"{''.join(cards_html)}"
            "</div></body></html>"
        )

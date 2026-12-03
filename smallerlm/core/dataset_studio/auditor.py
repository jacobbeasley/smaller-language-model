"""Dataset Quality Auditor: schema validation, deduplication, and score filtering."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def _row_signature(row: Dict[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        text = " ".join(str(m.get("content", "")) for m in row["messages"])
    elif "prompt" in row:
        text = f"{row.get('prompt', '')} {row.get('chosen', '')}"
    else:
        text = str(row)
    return re.sub(r"\s+", " ", text.strip().lower())


def is_valid_row(row: Dict[str, Any]) -> bool:
    if "messages" in row and isinstance(row["messages"], list):
        return len(row["messages"]) >= 2 and any(
            m.get("role") == "assistant" and str(m.get("content", "")).strip()
            for m in row["messages"]
        )
    if "prompt" in row and "chosen" in row and "rejected" in row:
        return bool(str(row["prompt"]).strip() and str(row["chosen"]).strip())
    return False


def audit_and_filter_rows(
    rows: List[Dict[str, Any]],
    min_judge_score: float = 0.0,
    deduplicate: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Validate schema, filter by judge_score, and drop duplicates."""
    kept: List[Dict[str, Any]] = []
    seen: set[str] = set()
    stats = {"total": len(rows), "invalid": 0, "low_score": 0, "duplicates": 0, "kept": 0}

    for row in rows:
        if not is_valid_row(row):
            stats["invalid"] += 1
            continue
        score = float(row.get("judge_score", 5.0))
        if score < min_judge_score:
            stats["low_score"] += 1
            continue
        if deduplicate:
            sig = _row_signature(row)
            if sig in seen:
                stats["duplicates"] += 1
                continue
            seen.add(sig)
        kept.append(row)

    stats["kept"] = len(kept)
    return kept, stats

"""Zero-dependency dataset preparation: .txt/.csv -> .jsonl & LLaMA-Factory dataset_info.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    dataset_name: str = "custom_dataset",
) -> Dict[str, Any]:
    """Convert .txt, .csv, or .jsonl into normalized ChatML .jsonl + dataset_info.json."""
    src = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{dataset_name}.jsonl"

    rows: List[Dict[str, Any]] = []
    suffix = src.suffix.lower()

    if suffix == ".jsonl":
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(_normalize_record(obj))
    elif suffix == ".csv":
        with src.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(_normalize_record(row))
    elif suffix in (".txt", ".md"):
        paragraphs = [p.strip() for p in src.read_text(encoding="utf-8").split("\n\n") if p.strip()]
        for p in paragraphs:
            rows.append({
                "messages": [
                    {"role": "user", "content": "Summarize or continue the following domain note:"},
                    {"role": "assistant", "content": p},
                ]
            })
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .jsonl, .csv, .txt, or .md.")

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    info_path = out_dir / "dataset_info.json"
    info_payload = {
        dataset_name: {
            "file_name": out_jsonl.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        }
    }
    info_path.write_text(json.dumps(info_payload, indent=2), encoding="utf-8")
    return {"jsonl_path": str(out_jsonl), "dataset_info_path": str(info_path), "row_count": len(rows)}


def _normalize_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    if "messages" in obj and isinstance(obj["messages"], list):
        return obj
    if "conversations" in obj and isinstance(obj["conversations"], list):
        msgs = []
        for turn in obj["conversations"]:
            role = turn.get("from") or turn.get("role") or "user"
            if role == "human":
                role = "user"
            elif role == "gpt":
                role = "assistant"
            msgs.append({"role": role, "content": turn.get("value") or turn.get("content") or ""})
        return {"messages": msgs}
    instruction = obj.get("instruction") or obj.get("prompt") or obj.get("question") or ""
    inp = obj.get("input") or ""
    user_msg = f"{instruction}\n\n{inp}".strip() if inp else str(instruction)
    output = obj.get("output") or obj.get("response") or obj.get("answer") or ""
    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(output)},
        ]
    }

"""90/10 Train/Validation split and format conversion (ChatML, ShareGPT, DPO, NeMo)."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Dict, List


def convert_row_format(row: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    if fmt == "dpo":
        if "prompt" in row and "chosen" in row:
            return {"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row.get("rejected", "")}
        msgs = row.get("messages", [])
        user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        return {"prompt": user_msg, "chosen": asst_msg, "rejected": ""}

    if fmt == "sharegpt":
        convs = []
        msgs = row.get("messages", [])
        if msgs:
            for m in msgs:
                role = m.get("role", "user")
                frm = "human" if role == "user" else ("gpt" if role == "assistant" else role)
                convs.append({"from": frm, "value": m.get("content", "")})
        elif "prompt" in row or "chosen" in row:
            convs = [
                {"from": "human", "value": str(row.get("prompt", ""))},
                {"from": "gpt", "value": str(row.get("chosen", ""))},
            ]
        return {"conversations": convs}

    if fmt == "nemo":
        msgs = row.get("messages", [])
        if msgs:
            user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            asst_msg = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        else:
            user_msg = str(row.get("prompt", ""))
            asst_msg = str(row.get("chosen", ""))
        return {"input": user_msg, "output": asst_msg}

    # Default: chatml
    if "messages" in row:
        return {"messages": row["messages"]}
    return {
        "messages": [
            {"role": "user", "content": str(row.get("prompt", ""))},
            {"role": "assistant", "content": str(row.get("chosen", ""))},
        ]
    }


def split_and_export(
    rows: List[Dict[str, Any]],
    output_dir: str | Path,
    fmt: str = "chatml",
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    formatted = [convert_row_format(r, fmt) for r in rows]
    shuffled = list(formatted)
    random.Random(seed).shuffle(shuffled)

    if len(shuffled) <= 1:
        train_rows = shuffled
        val_rows: List[Dict[str, Any]] = []
    else:
        val_count = max(1, int(round(len(shuffled) * val_ratio)))
        val_rows = shuffled[:val_count]
        train_rows = shuffled[val_count:]

    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""), encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""), encoding="utf-8")

    return {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "format": fmt,
    }

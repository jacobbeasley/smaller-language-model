"""Document chunker for .txt, .md, .csv, .docx (stdlib), and .pdf (via env_datagen)."""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
from typing import List
import xml.etree.ElementTree as ET
import zipfile

from smallerlm.core.env_manager import EnvManager


def extract_text_from_file(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".txt", ".md"):
        return p.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        lines: List[str] = []
        with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                lines.append(" | ".join(row))
        return "\n".join(lines)
    if suffix == ".docx":
        return _extract_docx_stdlib(p)
    if suffix == ".pdf":
        return _extract_pdf_via_env(p)
    return p.read_text(encoding="utf-8", errors="replace")


def _extract_docx_stdlib(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n\n".join(paragraphs)


def _extract_pdf_via_env(path: Path) -> str:
    mgr = EnvManager()
    py = mgr.python_executable("env_datagen")
    if not py.exists():
        raise RuntimeError(
            "PDF extraction requires 'env_datagen' (pypdf). Install it under Environments -> Dataset Studio."
        )
    code = (
        "import sys; from pypdf import PdfReader; "
        "r = PdfReader(sys.argv[1]); "
        "print('\\n\\n'.join((p.extract_text() or '') for p in r.pages))"
    )
    proc = subprocess.run([str(py), "-c", code, str(path)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or "Failed to extract PDF text.")
    return proc.stdout


def chunk_text(text: str, chunk_chars: int = 1800, overlap_chars: int = 200) -> List[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean]
    chunks: List[str] = []
    start = 0
    step = max(200, chunk_chars - overlap_chars)
    while start < len(clean):
        end = min(len(clean), start + chunk_chars)
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start += step
    return chunks

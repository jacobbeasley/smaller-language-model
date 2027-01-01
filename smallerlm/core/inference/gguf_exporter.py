"""1-Click GGUF Quantization & Ollama Modelfile exporter."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict

from smallerlm.core.env_manager import EnvManager


def generate_ollama_modelfile(
    gguf_path: str | Path,
    system_prompt: str = "You are a helpful assistant.",
    thinking_mode: bool = False,
) -> str:
    """Create a tuned Ollama Modelfile respecting Qwen3 sampling defaults."""
    temp = 0.6 if thinking_mode else 0.7
    top_p = 0.95 if thinking_mode else 0.8
    safe_prompt = system_prompt.replace('"""', '\\"\\"\\"')
    return (
        f"FROM {Path(gguf_path).resolve()}\n"
        f"PARAMETER temperature {temp}\n"
        f"PARAMETER top_p {top_p}\n"
        "PARAMETER top_k 20\n"
        f"SYSTEM \"\"\"{safe_prompt}\"\"\"\n"
    )


def export_to_gguf(
    model_dir: str | Path,
    output_dir: str | Path,
    quant: str = "Q4_K_M",
    mock: bool = False,
) -> Dict[str, Any]:
    src = Path(model_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gguf_file = out / f"model-{quant}.gguf"

    if mock:
        gguf_file.write_bytes(b"GGUF_MOCK_HEADER")
        return {"ok": True, "gguf_path": str(gguf_file), "quant": quant}

    llama_quant = shutil.which("llama-quantize")
    if llama_quant and (out / "model-f16.gguf").exists():
        proc = subprocess.run([llama_quant, str(out / "model-f16.gguf"), str(gguf_file), quant], capture_output=True, text=True)
        if proc.returncode == 0:
            return {"ok": True, "gguf_path": str(gguf_file), "quant": quant}
        return {"ok": False, "error": proc.stderr or proc.stdout}

    py = EnvManager().python_executable("env_unsloth")
    if py.exists():
        code = (
            "import shutil; from pathlib import Path; "
            "from unsloth import FastLanguageModel; "
            f"out = Path({str(out)!r}); "
            f"m, t = FastLanguageModel.from_pretrained({str(src)!r}); "
            f"m.save_pretrained_gguf(str(out), t, quantization_method={quant.lower()!r}); "
            "sib = out.parent / f'{out.name}_gguf'; "
            "\nif sib.exists() and sib.is_dir():\n"
            "    for f in sib.iterdir():\n"
            "        if f.is_file(): shutil.move(str(f), str(out / f.name))\n"
            "    try: sib.rmdir()\n"
            "    except OSError: pass"
        )
        proc = subprocess.run(
            [str(py), "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        if proc.returncode == 0:
            ggufs = sorted(p for p in out.glob("*.gguf"))
            resolved = str(ggufs[0]) if ggufs else str(gguf_file)
            return {"ok": True, "gguf_path": resolved, "quant": quant}
        return {"ok": False, "error": proc.stderr or proc.stdout}

    return {"ok": False, "error": "Neither llama-quantize nor env_unsloth is installed."}


def send_to_ollama(
    gguf_path: str | Path,
    model_name: str,
    thinking_mode: bool = False,
    mock: bool = False,
) -> Dict[str, Any]:
    gguf = Path(gguf_path)
    modelfile_path = gguf.parent / "Modelfile"
    modelfile_path.write_text(
        generate_ollama_modelfile(gguf, thinking_mode=thinking_mode),
        encoding="utf-8",
    )
    if mock:
        return {"ok": True, "model_name": model_name, "modelfile": str(modelfile_path)}
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        return {"ok": False, "error": "Ollama CLI not found on PATH. Install Ollama from ollama.com."}
    try:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out_f:
            proc = subprocess.run(
                [ollama_bin, "create", model_name, "-f", str(modelfile_path)],
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=subprocess.STDOUT,
                timeout=60,
            )
            out_f.seek(0)
            output = out_f.read()
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ollama create timed out after 60s. Ensure Ollama is running and responsive."}
    if proc.returncode != 0:
        return {"ok": False, "error": output.strip() or f"ollama create exited with code {proc.returncode}"}
    return {"ok": True, "model_name": model_name, "modelfile": str(modelfile_path)}

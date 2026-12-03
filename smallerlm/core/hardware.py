"""Zero-dependency hardware, GPU, disk, and local runtime detection."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any, Dict, List

from smallerlm.config.schema import HardwareProfile


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass
    elif system == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
        except Exception:
            pass
    elif system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3)
            return round(int(out.strip()) / (1024**3), 1)
        except Exception:
            pass
    return 16.0


def _detect_nvidia_gpus() -> List[Dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return []
        gpus: List[Dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 1)
                except ValueError:
                    vram_gb = 0.0
                gpus.append({"name": parts[0], "vram_gb": vram_gb})
        return gpus
    except Exception:
        return []


def detect_hardware(mock: bool = False) -> HardwareProfile:
    if mock:
        return HardwareProfile(
            os_name=platform.system() or "Windows",
            arch=platform.machine() or "AMD64",
            cpu_cores=16,
            ram_gb=64.0,
            disk_free_gb=250.0,
            gpus=[{"name": "NVIDIA RTX 4090 (Mock)", "vram_gb": 24.0}],
            total_vram_gb=24.0,
            has_docker=True,
            has_uv=True,
            has_hf_cli=True,
            has_ollama=True,
            has_llama_server=True,
            has_vllm=False,
            is_mock=True,
        )

    gpus = _detect_nvidia_gpus()
    total_vram = round(sum(g.get("vram_gb", 0.0) for g in gpus), 1)
    try:
        usage = shutil.disk_usage(Path.home())
        disk_free = round(usage.free / (1024**3), 1)
    except Exception:
        disk_free = 50.0

    return HardwareProfile(
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_cores=os.cpu_count() or 1,
        ram_gb=_detect_ram_gb(),
        disk_free_gb=disk_free,
        gpus=gpus,
        total_vram_gb=total_vram,
        has_docker=bool(shutil.which("docker")),
        has_uv=bool(shutil.which("uv")),
        has_hf_cli=bool(shutil.which("hf")),
        has_ollama=bool(shutil.which("ollama")),
        has_llama_server=bool(shutil.which("llama-server")),
        has_vllm=bool(shutil.which("vllm")),
        is_mock=False,
    )

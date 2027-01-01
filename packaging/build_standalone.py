"""Optional PyInstaller build script for standalone .exe / .app bundles."""

from __future__ import annotations

from pathlib import Path
import platform
import subprocess
import sys


def build() -> int:
    root = Path(__file__).resolve().parent.parent
    sep = ";" if platform.system() == "Windows" else ":"
    defaults_json = root / "smallerlm" / "config" / "defaults.json"
    builtin_search = root / "smallerlm" / "core" / "mcp" / "builtin_search.py"
    drivers_dir = root / "smallerlm" / "drivers"
    entry = root / "packaging" / "gui_entry.py"

    hidden_imports = [
        "base64",
        "hmac",
        "http.server",
        "ipaddress",
        "shlex",
        "socket",
        "tarfile",
        "urllib.error",
        "urllib.parse",
        "urllib.request",
        "weakref",
        "smallerlm.core.mcp.builtin_search",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--name",
        "SmallerLanguageModel",
        "--add-data",
        f"{defaults_json}{sep}smallerlm/config",
        "--add-data",
        f"{builtin_search}{sep}smallerlm/core/mcp",
        "--add-data",
        f"{drivers_dir}{sep}smallerlm/drivers",
    ]
    for mod in hidden_imports:
        cmd.extend(["--hidden-import", mod])
    cmd.append(str(entry))
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    sys.exit(build())

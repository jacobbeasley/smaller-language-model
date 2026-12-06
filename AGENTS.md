# AI Coding Agent Instructions (`smallerlm`)

This repository is **SmallerLanguageModel (`smallerlm`)** — a zero-dependency toolkit for building, fine-tuning, pruning, distilling, quantizing, evaluating, and serving custom LLMs.

## Primary CLI & Agent Skill

- **Read `.agents/skills/smallerlm-cli/SKILL.md`** before building models or invoking drivers from the CLI.
- **Entry Point**: `python main.py <command>` (or `smallerlm <command>` if installed). Use `smallerlm gui` / `smallerlm-gui` for the desktop UI.
- **Machine-Readable Output**: Pass `--json` on any command for structured JSON on `stdout` (logs go to `stderr`).
- **Safe Dry Validation**: Pass `--mock` to test end-to-end flows with zero downloads, zero GPU usage, and zero API spend.

## Repository Rules

1. **Zero Third-Party Host Imports**: All Python modules under `smallerlm/` must import **only Python 3.10+ standard library or `smallerlm.*`**. Heavy ML/cloud packages are installed into isolated venvs under `~/.smallerlm/envs/` via `smallerlm env install <env_name>`.
2. **Driver Conformance**: Drivers live in self-contained folders under `smallerlm/drivers/{operations,compute,serving}/<driver_id>/` with `manifest.json`, `driver.py`, and `test_driver.py`.
3. **Run Tests After Edits**:
   ```powershell
   python -m unittest discover -s tests -v
   ```

# Changelog

All notable changes to **SmallerLanguageModel (`smallerlm`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running Tier 0 offline tests across Linux (`xvfb-run`), Windows, and macOS on Python 3.10–3.13 on `main` pushes, pull requests, and tags, plus native `coverage.svg` badge generation.
- Contributor guidelines (`CONTRIBUTING.md`), Code of Conduct (`CODE_OF_CONDUCT.md`), Security Policy (`SECURITY.md`), and GitHub Issue/PR templates.
- `README.md` badges, Prerequisites & Platform Notes, Experimental driver status indicators, and Acknowledgements.
- `pyproject.toml` keywords, classifiers, and project URLs.
- `experimental` driver manifest flag (surfaced in CLI `drivers list`/`info` and Step 3 pre-flight badges) for untested Linux-only and cloud/SSH drivers.
- Live execution implementations for `hf_jobs`, `modal`, `runpod`, `skypilot`, and `ssh` compute drivers, plus real KL+CE distillation in `nemo` (marked experimental pending live test-suite verification).
- Comprehensive regression test suite (`tests/test_usability_and_security_fixes.py`).

### Security
- Removed wildcard CORS (`Access-Control-Allow-Origin: *`) from `DaemonServer` and added Origin validation on state-mutating endpoints, plus request body size limits and structured HTTP 400/413 error handling.
- Hardened daemon artifact upload/stage path validation and `EnvManager` archive extraction against path traversal and ZipSlip/TarSlip.
- Restricted built-in MCP `fetch_webpage` to public `http`/`https` URLs (blocking `file://` and loopback/private IP SSRF).
- Atomic `0o600` creation for `secrets.json`, environment-variable secret redaction in `SecretStore.redact_text()`, scoped secret injection for local stages, and directory safety checks in `AppState.delete_project()`.

### Fixed
- **CLI & Daemon**: Aligned `--preset` choices with `defaults.json`, fail-fast validation for missing `--project`/`--source`/`--provider`, sparse updates for remote `project set`, `_mcp_call` `isError` propagation, detached PID management for `serve start`/`stop`, `smallerlm run` state/benchmark parity, monotonic daemon log streaming past 5,000 lines, `PipelineRunner` exception cleanup, and `/api/v1/envs` `"installed"` status.
- **Drivers & Core**: Fixed YAML quoting (`llamafactory`, `distillkit`), `pare` CPU `float32` + tied-embedding untying, real calibration datasets for `llmcompressor`/`modelopt`, UTF-8 decoding in generated scripts, `MCPClient` stderr draining & RPC ID matching, Dataset Studio judge/DPO support, and `vllm`/`llama_server`/`ollama` readiness, port conflict, and `atexit` cleanup.
- **Desktop GUI**: Marshaled MCP tool confirmation onto the Tk main thread, fixed `DaemonView.cleanup()`, added cleanup hooks for `LauncherView`/`DatasetStudioView`/`PipelineRunner`, unsubscribed `EventBus` listeners on destroy, moved blocking I/O off the UI thread, fixed cross-platform `ScrollableFrame` scrolling, and added wizard `commit()` hooks, pre-build validation, and destructive-action confirmations.

## [0.1.0] - 2026-12-05

### Added
- Zero-dependency Python 3.10+ host CLI (`smallerlm`) and Tkinter desktop GUI (`smallerlm-gui`).
- Plugin-based driver architecture (`smallerlm/drivers/`) with 9 ML operation drivers, 7 compute backends, and model serving runtimes.
- Synthetic Dataset Studio with LiteLLM recipes, local PII scrubber, USD budget cap, and 90/10 train/val split.
- Daemon mode (`smallerlm --daemon`), Web API Explorer (`/explorer`), and MCP-compatible API (`POST /mcp`).
- Local Playground, GGUF/Ollama export, Before vs. After Evaluation Scorecard, and built-in Web Search MCP server.
- Secret-free `.smallerlm.json` recipe export/import and `--mock` / `--json` offline automation support.

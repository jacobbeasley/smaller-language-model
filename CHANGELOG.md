# Changelog

All notable changes to **SmallerLanguageModel (`smallerlm`)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running Tier 0 offline tests across Linux (`xvfb-run`), Windows, and macOS on Python 3.10–3.13, plus native `coverage.svg` badge generation.
- Contributor guidelines (`CONTRIBUTING.md`), Code of Conduct (`CODE_OF_CONDUCT.md`), Security Policy (`SECURITY.md`), Dependabot config, and GitHub Issue/PR templates.
- `README.md` badges, Prerequisites & Platform Notes, and Acknowledgements.
- `pyproject.toml` keywords, classifiers, and project URLs.

## [0.1.0] - 2026-12-05

### Added
- Zero-dependency Python 3.10+ host CLI (`smallerlm`) and Tkinter desktop GUI (`smallerlm-gui`).
- Plugin-based driver architecture (`smallerlm/drivers/`) with 9 ML operation drivers, 7 compute backends, and model serving runtimes.
- Synthetic Dataset Studio with LiteLLM recipes, local PII scrubber, USD budget cap, and 90/10 train/val split.
- Daemon mode (`smallerlm --daemon`), Web API Explorer (`/explorer`), and MCP-compatible API (`POST /mcp`).
- Local Playground, GGUF/Ollama export, Before vs. After Evaluation Scorecard, and built-in Web Search MCP server.
- Secret-free `.smallerlm.json` recipe export/import and `--mock` / `--json` offline automation support.

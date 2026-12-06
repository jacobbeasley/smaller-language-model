# Contributing to SmallerLanguageModel (`smallerlm`)

Thank you for your interest in contributing to **SmallerLanguageModel (`smallerlm`)**! Whether you are fixing a bug, adding a new ML driver, improving documentation, or writing tests, your help is welcome.

Please note that this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## Ways to Contribute

- **Report bugs** or **request features / new drivers** using the [GitHub Issue Templates](https://github.com/jacobbeasley/smaller-language-model/issues/new/choose).
- **Add a Driver**: Contribute a self-contained ML operation, compute backend, or serving runtime by following [CONTRIBUTING_DRIVERS.md](CONTRIBUTING_DRIVERS.md).
- **Improve Core CLI / GUI / Docs**: Enhance the zero-dependency host application, Dataset Studio, evaluation tools, daemon/MCP API, or `docs/`.
- **Expand Tests**: Improve unit, conformance, and `--mock` end-to-end test coverage.

## Development Setup

1. **Fork & Clone** the repository:
   ```bash
   git clone https://github.com/<your-username>/smaller-language-model.git
   cd smaller-language-model
   git checkout -b feat/my-change
   ```
2. **Python 3.10+**: Ensure Python 3.10 or newer is installed. On Linux, install `python3-tk` if you plan to run the desktop GUI (`sudo apt install python3-tk`).
3. **Optional editable install**:
   ```bash
   uv tool install -e .
   # or
   pip install -e .
   ```
   No third-party packages are needed on the host to develop or run `smallerlm`.

## Core Architectural Rules

1. **Zero Third-Party Host Imports**:
   All Python modules under `smallerlm/` must import **only Python 3.10+ standard library or `smallerlm.*`**. Heavy ML, cloud, and API packages belong exclusively inside isolated driver virtual environments (`~/.smallerlm/envs/`) or driver subprocesses. This invariant is enforced automatically by `tests/test_mock_pipeline.py`.
2. **Self-Contained Drivers**:
   Every operation, compute, and serving driver lives in its own folder under `smallerlm/drivers/{operations,compute,serving}/<driver_id>/` with `manifest.json`, `driver.py`, and `test_driver.py`. See [CONTRIBUTING_DRIVERS.md](CONTRIBUTING_DRIVERS.md).
3. **CLI & `--mock` / `--json` Conventions**:
   - Commands should support `--json` (structured JSON on `stdout`, human-readable logs on `stderr`).
   - User-facing workflows should remain testable offline with `--mock` (zero downloads, zero GPU usage, zero API spend).

## Running Tests & Coverage

Run the fast offline suite before opening any pull request:

```powershell
# Tier 0: Fast offline unit, conformance, and --mock end-to-end suite
python -m unittest discover -s tests -v

# CLI mock smoke check
python main.py --mock hardware --json

# GUI simulation check
python main.py gui --mock
```

To check local test coverage (using `coverage` in a temporary/dev environment):

```powershell
coverage run --source=smallerlm -m unittest discover -s tests
coverage report -m
```

For opt-in real integration/driver tests (which download models or invoke real backends), see the `Running Tests` section in [README.md](README.md).

## Pull Request Process

1. Create a descriptive branch (`feat/...`, `fix/...`, `docs/...`, `driver/...`).
2. Keep changes focused and preserve existing docstrings/comments unrelated to your change.
3. Verify all Tier 0 tests pass (`python -m unittest discover -s tests -v`).
4. Update relevant documentation in `README.md` or `docs/` if behavior or CLI options changed.
5. Open a Pull Request and complete the PR checklist.

## License

By contributing to `smallerlm`, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).

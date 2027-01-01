# Contributing a Driver to SmallerLanguageModel (`smallerlm`)

Adding a new **ML Operation**, **Compute Backend**, or **Model Serving** driver requires creating a single self-contained folder—with **zero edits** to core registries, `defaults.json`, `env_manager.py`, or UI files.

## Folder Locations

- ML Operations (`shrink_rebuild`, `teach_data`, `clone_brain`, `smaller_faster`): `smallerlm/drivers/operations/<driver_id>/`
- Compute Execution Platforms (`local`, `modal`, `hf_jobs`, `runpod`, `skypilot`, `ssh`, etc.): `smallerlm/drivers/compute/<driver_id>/`
- Model Serving Runtimes (`llama_server`, `ollama`, `vllm`, etc.): `smallerlm/drivers/serving/<driver_id>/`

## Quick Start

1. Copy `smallerlm/drivers/_template/` to `smallerlm/drivers/<category>/<your_driver_id>/`.
2. Edit `manifest.json` with your driver's `id`, `display_name`, `category`, capabilities (`operations`, `supported_goals`, `env_packages`, `auth_env_vars`, `gpu_tiers`), and `priority`.
3. Implement `Driver` in `driver.py` subclassing `BaseOperationDriver`, `BaseComputeDriver`, or `BaseServingDriver`.
4. Add unit tests in `test_driver.py`.
5. Run the conformance & full test suite:
   ```powershell
   python -m unittest discover -s tests -v
   ```

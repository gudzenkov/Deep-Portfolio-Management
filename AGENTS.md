# Repository Guidelines

## Project Structure & Module Organization
Core portfolio logic lives in `agent.py`, `environment.py`, and `hrp_routines.py`, covering agents, backtesting scaffolds, and hierarchical risk-parity utilities. Shared helpers belong in `utils.py`. Datasets and experiment artifacts are stored under `data/`; keep large raw inputs out of Git by using links or README pointers. Notebooks (`*.ipynb`) illustrate research workflows—mirror their directory layout when adding new explorations. Reference setup notes and environment scripts in `setup/` before changing tooling assumptions.

## Build, Test, and Development Commands
Use uv for everything: `uv sync --dev` bootstraps the environment, while `uv run jupyter lab` opens the research workspace. Run experiments or scripts with `uv run python agent.py`. Enforce formatting via `uv run black .` and `uv run isort .`. Lint with `uv run flake8 .`. Execute the test suite using `uv run pytest`. Regenerate locks or refresh dependencies through `uv sync --upgrade`.

## Coding Style & Naming Conventions
Follow Black with 100-character lines and isort's Black profile; both are pre-configured in `pyproject.toml`. Use 4-space indentation and prefer explicit imports grouped by standard library, third-party, then local modules. Name modules and scripts with lowercase underscores, classes in PascalCase, functions in snake_case, and constants in UPPER_SNAKE_CASE. Annotate public functions with type hints when feasible and favor docstrings that summarize inputs, outputs, and any financial assumptions.

## Testing Guidelines
Pytest is the supported framework. Place tests in `tests/` (create if absent) and name files `test_<module>.py` with functions `test_<behavior>()` to satisfy the configured discovery rules. Mock external data pulls and prefer deterministic fixtures for market data slices. Add coverage that exercises portfolio weight calculations, numerical stability checks, and regression scenarios before introducing new strategies.

## Commit & Pull Request Guidelines
Write imperative, concise commit messages (e.g., `Add HRP allocation helper`) and bundle related changes together. For pull requests, include a summary of strategy impact, validation evidence (command output or notebook link), and any new configuration steps. Tag issues or discussions when available, and attach plots or tables for major performance changes to aid quick review.

## Environment & Hardware Notes
TensorFlow uses Metal acceleration by default on Apple Silicon; no separate GPU extras are required. Verify GPU availability with `uv run python -c "import tensorflow as tf; print(tf.config.list_physical_devices())"`. When targeting NVIDIA hardware, sync with `uv sync --extra gpu` and confirm compatibility before merging.

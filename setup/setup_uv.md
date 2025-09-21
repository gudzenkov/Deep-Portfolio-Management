# Setup with UV

This project is optimized to work with [uv](https://github.com/astral-sh/uv), a fast Python package installer and resolver.

## Installation

First, install `uv` if you haven't already:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Via pip
pip install uv
```

## Project Setup

1. **Sync project with uv (recommended approach):**
   ```bash
   # This creates venv, installs dependencies, and creates lock file
   uv sync

   # To include development dependencies (default behavior)
   uv sync --dev

   # To sync without dev dependencies
   uv sync --no-dev

   # To include GPU support (NVIDIA only - not needed on macOS)
   uv sync --extra gpu
   uv sync --extra all
   ```

2. **Activate the virtual environment:**
   ```bash
   # Activate the auto-created .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate

   # Or run commands directly with uv
   uv run python script.py
   uv run jupyter lab
   ```

3. **Install Jupyter kernel:**
   ```bash
   uv run python -m ipykernel install --user --name=deep-portfolio-management
   ```

## Running the Project

Start Jupyter (with activated environment):
```bash
jupyter lab
```

Or run directly with uv (no activation needed):
```bash
uv run jupyter lab
```

## Development Commands

```bash
# Format code (with activated env)
black .
isort .

# Or run directly with uv
uv run black .
uv run isort .

# Run linting
uv run flake8 .

# Run tests
uv run pytest

# Add new dependencies
uv add numpy  # adds to main dependencies
uv add --dev pytest  # adds to dev dependencies
uv add --optional gpu tensorflow-gpu  # adds to optional dependencies

# Update dependencies and lock file
uv sync --upgrade
```

## Quick Setup Commands (All-in-One)

```bash
# Clean setup from scratch
rm -rf .venv uv.lock
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
python -m ipykernel install --user --name=deep-portfolio-management
jupyter lab
```

## Alternative: Use UV Run (No Activation Needed)

```bash
# Run any command without activating environment
uv run python script.py
uv run jupyter lab
uv run pytest
uv run black .
```

## Why UV Sync?

- **Speed**: Up to 10-100x faster than pip
- **Automatic environment management**: Creates and manages .venv automatically
- **Lock file generation**: Creates uv.lock for reproducible installs
- **Better dependency resolution**: More reliable than pip
- **Simplified workflow**: One command (`uv sync`) handles everything
- **Direct command execution**: Use `uv run` without activating environments

## Commands Comparison

| Traditional Approach | UV Sync Approach |
|---------------------|------------------|
| `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"` | `uv sync --dev` |
| `source .venv/bin/activate && python script.py` | `uv run python script.py` |
| `source .venv/bin/activate && jupyter lab` | `uv run jupyter lab` |
| `pip freeze > requirements.txt` | Lock file auto-generated |

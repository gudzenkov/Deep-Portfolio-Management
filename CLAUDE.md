# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Deep Portfolio Management (DPM) is a research project exploring portfolio optimization and asset allocation algorithms including:
- Classic optimization (Markowitz, Inverse Risk, Minimum Variance)
- PCA and Autoencoder-based portfolios
- Hierarchical Risk Parity (HRP)
- Forecasting-based portfolios
- Deep Reinforcement Learning portfolios

The project supports both cryptocurrency (24/7 trading, 365-day annualization) and ETF portfolios (weekday trading, 252-day annualization).

## Core Architecture

**Agent-Environment Pattern**: The codebase follows a reinforcement learning-style architecture where agents make allocation decisions and environments simulate market dynamics.

- **Agents** (`src/agents/agent.py`, `src/agents/deep_rl_agent.py`): Strategy implementations that calculate portfolio weights. Each agent has an `act()` method that takes returns data and outputs weight allocations. Key agents: `HRPAgent`, `MinVarianceAgent`, `MaxSharpeAgent`, `AutoencoderAgent`, `DeepRLAgent`.

- **Environments** (`src/environments/environment.py`): Data loaders and backtesting scaffolds. `CryptoEnvironment` and `ETFEnvironment` handle price data loading, return calculations, and asset filtering. Key features:
  - Automatic exclusion of stablecoins (configurable via `exclude_stablecoins`)
  - Top-N asset selection based on recent returns
  - Support for both simple returns (default) and log returns (experimental, can cause extreme weights)
  - Strict null handling (assets with any nulls are excluded, no silent fillna)

- **HRP Routines** (`src/routines/hrp_routines.py`): Hierarchical Risk Parity implementation using clustering and dendrogram-based weight allocation. Critical for maintaining column alignment throughout calculations.

- **Strategy Helpers** (`src/routines/strategy_helpers.py`): High-level functions for multi-strategy backtesting, including `initialize_agents()`, `run_backtesting()`, and `cumulative_returns_comparison()`.

- **Utilities** (`src/utils/`):
  - `utils.py`: Core portfolio calculations (Sharpe ratio, returns, statistics)
  - `visualization.py`: Plotting functions for performance analysis and GIF creation

- **Notebook Imports** (`src/notebook_imports.py`): Centralized import module for Marimo notebooks, providing all necessary functions with a single import.

## Marimo Notebook Modes

See [`/workspace/portfolio/docs/system/marimo.md`](/workspace/portfolio/docs/system/marimo.md) for complete Marimo usage documentation.

**Quick reference**: Claude is ONLY allowed to run `marimo check` and `uv run <notebook>.py`.

## Development Environment

**Package Manager**: This project uses `uv` exclusively. Never use `pip` directly. See [`/workspace/portfolio/docs/system/uv.md`](/workspace/portfolio/docs/system/uv.md) for complete documentation.

**Environment Setup**:
```bash
uv sync --dev          # Install dependencies and dev tools
uv sync --extra gpu    # Include NVIDIA GPU support (Linux only)
```

**Running Experiments**:
```bash
marimo check notebooks/crypto_benchmark.py
uv run notebooks/crypto_benchmark.py
uv run python -m src.agents.agent
```

**Testing**:
```bash
uv run pytest          # Run test suite
```

**Code Quality**:
```bash
uv run black .         # Format code (100-char lines)
uv run isort .         # Sort imports (Black profile)
uv run flake8 .        # Lint code
```

## Key Implementation Details

**Critical Column Alignment**: HRP and optimization agents maintain strict column alignment throughout weight calculations. Weights are always returned in the EXACT same order as input returns columns. Asset filtering (e.g., removing low-variance assets) is handled internally with zero-weight assignments.

**Annualization Factor**: Set globally in `agent.py` as `ANNUALIZATION_FACTOR`:
- 365 for crypto markets (24/7 trading)
- 252 for traditional stock markets (weekdays only)

**Data Handling**:
- The project recently migrated from Pandas to Polars for performance (~2x speedup in backtesting)
- Price data is in `data/` directory (CSV format)
- NO silent fillna - assets with nulls are explicitly excluded
- Asset selection happens on a lookback period before the backtest window

**Marimo Notebooks**:
- Located in `notebooks/` directory
- Use `src.notebook_imports` for streamlined imports
- Key notebooks: `crypto_benchmark.py`, `etf_benchmark.py`
- After ANY change to notebooks or their dependencies, ALWAYS run them to verify end-to-end

**GPU Support**:
- Apple Silicon: TensorFlow Metal support is automatic (no extra setup)
- NVIDIA: Use `uv sync --extra gpu` for CUDA support
- Verify with: `uv run python -c "import tensorflow as tf; print(tf.config.list_physical_devices())"`

## Development Workflow

1. **Making Changes**: Always prefer editing existing files over creating new ones
2. **Testing Changes**: After modifying notebooks or routines, run the notebook end-to-end to verify
3. **No Fallbacks**: During iterative refactoring, remove legacy code paths - maintain only one optimal implementation
4. **Error Reporting**: Never mask problems - report errors, inconsistencies, and incomplete work explicitly

## Code Style

- **Line Length**: 100 characters (Black configured)
- **Indentation**: 4 spaces
- **Import Order**: stdlib → third-party → local (isort with Black profile)
- **Naming**:
  - Modules/scripts: `lowercase_underscore`
  - Classes: `PascalCase`
  - Functions/variables: `snake_case`
  - Constants: `UPPER_SNAKE_CASE`
- **Type Hints**: Use for public functions when feasible
- **Docstrings**: Summarize inputs, outputs, and financial assumptions

## Project Scripts

The `pyproject.toml` defines convenience commands:
- `uv run dev` or `uv run start`: Launch Marimo server (headless) + Claude Code ACP WebSocket bridge
  - Marimo: http://localhost:8080
  - Claude ACP: ws://localhost:3017

## Testing Structure

- Tests should be in `tests/` directory (create if absent)
- Test files: `test_<module>.py`
- Test functions: `test_<behavior>()`
- Mock external data pulls and use deterministic fixtures
- Focus on portfolio weight calculations and numerical stability

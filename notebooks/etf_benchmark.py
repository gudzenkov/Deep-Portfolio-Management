# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# on_cell_change = "lazy"
# [tool.marimo.display]
# theme = "dark"
# cell_output = "below"
# ///

import marimo

__generated_with = "0.16.1"
app = marimo.App()


@app.cell
def _():
    import warnings
    warnings.filterwarnings("ignore")

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # Set annualization factor for traditional stock markets (252 trading days)
    import src.agents.agent as agent_module
    agent_module.ANNUALIZATION_FACTOR = 252

    from src.environments.environment import ETFEnvironment
    from src.agents.agent import (
        MinVarianceAgent,
        MaxSharpeAgent,
        MaxDecorrelationAgent,
        MaxReturnsAgent,
        PCAAgent,
        HRPAgent,
        SmoothingAgent,
        AutoencoderAgent,
    )
    from src.utils.visualization import create_gif_from_images
    from src.routines.strategy_helpers import (
        initialize_agents, run_backtesting, cumulative_returns_comparison,
        create_strategy_list, print_backtest_stats, plot_all_strategies,
        top_n_performers
    )
    return (
        ETFEnvironment,
        agent_module,
        create_gif_from_images,
        create_strategy_list,
        cumulative_returns_comparison,
        initialize_agents,
        plot_all_strategies,
        print_backtest_stats,
        run_backtesting,
        top_n_performers,
    )


@app.cell
def _(ETFEnvironment, top_n_performers):
    # Configuration
    N_ASSETS = 53
    WINDOW_FIT = 180
    WINDOW_HOLD = 180
    env = ETFEnvironment(n_assets=N_ASSETS)

    # Select top performing assets
    ASSETS = top_n_performers(env.data, n=N_ASSETS, method='sharpe')
    N_ASSETS = len(ASSETS)  # Update to actual number of selected assets
    print(f"Selected {N_ASSETS} top assets: {ASSETS}")
    return ASSETS, N_ASSETS, WINDOW_FIT, WINDOW_HOLD, env


@app.cell
def _(WINDOW_HOLD, env, initialize_agents):
    # Initialize all agents
    agents = initialize_agents(env, window_hold=WINDOW_HOLD, encoding_dim=5)
    return (agents,)


@app.cell
def _(
    ASSETS,
    WINDOW_FIT,
    WINDOW_HOLD,
    agents,
    create_strategy_list,
    env,
    run_backtesting,
):
    # Strategy Configuration and Run Backtesting
    strategy_order, strategy_metadata = create_strategy_list(benchmark_key='SPY', benchmark_label='SPY Benchmark')
    results_by_strategy, asset_names, strategy_labels, cumulative_returns = run_backtesting(
        env, agents, strategy_order, strategy_metadata, WINDOW_FIT, WINDOW_HOLD, 'SPY', selected_assets=ASSETS
    )
    return (
        asset_names,
        cumulative_returns,
        results_by_strategy,
        strategy_labels,
        strategy_order,
    )


@app.cell
def _(
    cumulative_returns,
    cumulative_returns_comparison,
    strategy_labels,
    strategy_order,
):
    # Plot cumulative returns comparison
    cumulative_returns_comparison(strategy_order, strategy_labels, cumulative_returns, 'SPY')
    return


@app.cell
def _(
    print_backtest_stats,
    results_by_strategy,
    strategy_labels,
    strategy_order,
):
    # Print performance statistics
    print_backtest_stats(results_by_strategy, strategy_order, strategy_labels, 'SPY')
    return


@app.cell
def _(
    WINDOW_HOLD,
    asset_names,
    create_gif_from_images,
    cumulative_returns,
    plot_all_strategies,
    results_by_strategy,
    strategy_labels,
    strategy_order,
):
    # Plot all strategy analyses and generate GIFs
    plot_all_strategies(strategy_order, 'SPY', results_by_strategy, strategy_labels, cumulative_returns, asset_names, WINDOW_HOLD)
    create_gif_from_images('./images_etf/decorr', 'decorr', './images_etf/decorr_gif.gif', duration=0.5)
    return


if __name__ == "__main__":
    app.run()

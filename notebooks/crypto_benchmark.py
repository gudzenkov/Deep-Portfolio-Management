# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# on_cell_change = "lazy"
# on_module_change = "lazy"

import marimo

__generated_with = "0.16.2"
app = marimo.App(width="full")


@app.cell
def _(mo):
    mo.md(r"""# Crypto Portfolio Optimization Benchmark""")
    return


@app.cell
def _():
    # Multi-asset Environment
    N_ASSETS = 16
    BACKTEST_DAYS = 360
    TOP_N_DAYS = 30
    EXCLUDE_STABLECOINS = True  # Set to False to include stablecoins like USDT
    USE_LOG_RETURNS = True
    ALLOW_SHORT = False

    # Backtesting with periodic rebalancing
    WINDOW_HOLD = 3
    WINDOW_FIT = 5

    # Strategy Configuration
    strategies = ['HRP','MAXDECORR','EQUAL']
    exclude_list=['MAXRET','AUTOENCODER','PCA','SMOOTHING']
    return (
        ALLOW_SHORT,
        BACKTEST_DAYS,
        EXCLUDE_STABLECOINS,
        N_ASSETS,
        TOP_N_DAYS,
        USE_LOG_RETURNS,
        WINDOW_FIT,
        WINDOW_HOLD,
        exclude_list,
        strategies,
    )


@app.cell
def _():
    # Portfolio Rebalancing Period Optimization
    BENCHMARK="HODL"  # BTC HODL
    STRATEGY_OPT = 'MAXDECORR'
    WINDOW_HOLD_VALUES = [3]
    WINDOW_FIT_SCALES = [1.75, 2, 2.35]
    return BENCHMARK, STRATEGY_OPT, WINDOW_FIT_SCALES, WINDOW_HOLD_VALUES


@app.cell
def _(
    ALLOW_SHORT,
    BACKTEST_DAYS,
    CryptoEnvironment,
    EXCLUDE_STABLECOINS,
    N_ASSETS,
    TOP_N_DAYS,
    USE_LOG_RETURNS,
    WINDOW_HOLD,
    initialize_agents,
):
    # Initialize Environment and Agents
    env = CryptoEnvironment(
            n_assets=N_ASSETS,
            max_days=BACKTEST_DAYS,
            top_n_days=TOP_N_DAYS,
            exclude_stablecoins=EXCLUDE_STABLECOINS,
            use_log_returns=USE_LOG_RETURNS)

    agents = initialize_agents(env, window_hold=WINDOW_HOLD, hodl_asset='BTC', allow_short=ALLOW_SHORT)
    return agents, env


@app.cell
def _(
    WINDOW_FIT,
    WINDOW_HOLD,
    agents,
    create_strategy_list,
    env,
    exclude_list,
    run_backtesting,
    strategies,
):
    # Strategy Backtesting
    strategy_order, strategy_metadata = create_strategy_list(
        strategies=['HODL'] + strategies,  # Include HODL as first strategy
        exclude_list=exclude_list
    )
    results_by_strategy, asset_names, strategy_labels, cumulative_returns = (
        run_backtesting(
            env,
            agents,
            strategy_order,
            strategy_metadata,
            WINDOW_FIT,
            WINDOW_HOLD,
        )
    )
    return (
        asset_names,
        cumulative_returns,
        results_by_strategy,
        strategy_labels,
        strategy_order,
    )


@app.cell
def _(cumulative_returns, cumulative_returns_comparison, strategy_labels):
    # Plot cumulative returns comparison using refactored function
    labeled_cumulative_returns = {
        strategy_labels.get(name, name): returns
        for name, returns in cumulative_returns.items()
    }

    # Skip plotting in non-interactive mode
    import sys as _sys1
    if hasattr(_sys1, 'ps1') or 'marimo' in _sys1.modules:
        cumulative_returns_comparison(
            labeled_cumulative_returns,
            title='Strategy Performance Comparison',
            benchmark_keys='HODL'
        )
    else:
        print("Skipping plot in non-interactive mode")
    return


@app.cell
def _(print_strategy_stats, results_by_strategy, strategy_labels):
    # Print performance statistics
    _returns_dict = {
        strategy_labels.get(name, name): data['flattened']
        for name, data in results_by_strategy.items()
    }
    print("\n=== Strategy Performance Comparison ===")
    print_strategy_stats(_returns_dict, benchmark_name='HODL (BTC)')
    return


@app.cell
def _(asset_names, env, pl, plot_returns_distribution):
    # Plot asset returns distribution
    import sys as _sys_assets
    if hasattr(_sys_assets, 'ps1') or 'marimo' in _sys_assets.modules:
        # Calculate daily returns for each asset
        _asset_returns = {}
        for asset in asset_names:
            _prices = env.data.select([asset]).to_numpy().flatten()
            _daily_returns = pl.Series(_prices).pct_change().to_numpy()[1:]  # Skip first NaN
            _asset_returns[asset] = _daily_returns

        plot_returns_distribution(_asset_returns, plot_type='assets', use_log_scale=True)
    else:
        print("Skipping asset distribution plots in non-interactive mode")
    return


@app.cell
def _(plot_returns_distribution, results_by_strategy, strategy_labels):
    # Plot strategy returns distribution
    import sys as _sys_strategies
    if hasattr(_sys_strategies, 'ps1') or 'marimo' in _sys_strategies.modules:
        _strategy_returns = {
            strategy_labels.get(name, name): data['flattened']
            for name, data in results_by_strategy.items()
        }
        plot_returns_distribution(_strategy_returns, plot_type='strategies',
                                benchmark_key='HODL', use_log_scale=True)
    else:
        print("Skipping strategy distribution plots in non-interactive mode")
    return


@app.cell
def _(
    ALLOW_SHORT,
    WINDOW_HOLD,
    asset_names,
    cumulative_returns,
    plot_all_strategies,
    results_by_strategy,
    strategy_labels,
    strategy_order,
):
    # Plot all strategy analyses
    import sys as _sys2
    if hasattr(_sys2, 'ps1') or 'marimo' in _sys2.modules:
        plot_all_strategies(
            strategy_order,
            results_by_strategy,
            strategy_labels,
            cumulative_returns,
            asset_names,
            WINDOW_HOLD,
            benchmark_key='HODL',
            allow_short=ALLOW_SHORT,
        )
    else:
        print("Skipping strategy plots in non-interactive mode")
    return


@app.cell
def _(WINDOW_FIT_SCALES, WINDOW_HOLD_VALUES, mo):
    mo.md(
        rf"""
    ## Rebalancing Period Optimization
    Testing MAXDECORR with different hold & fit periods {WINDOW_HOLD_VALUES} @ {WINDOW_FIT_SCALES}
    """
    )
    return


@app.cell
def _(
    ALLOW_SHORT,
    BACKTEST_DAYS,
    STRATEGY_OPT,
    WINDOW_FIT_SCALES,
    WINDOW_HOLD_VALUES,
    create_strategy_list,
    env,
    initialize_agents,
    run_backtesting,
):
    # Store results for each rebalancing period combination
    optimization_results = {}
    optimization_cumulative_returns = {}

    # Create environment for this configuration with same assets as main env
    env_opt = env

    # Grid search across all valid combinations where WINDOW_FIT >= WINDOW_HOLD
    for window_hold_opt in WINDOW_HOLD_VALUES:
        for window_fit_opt in [int(window_hold_opt * scale) for scale in WINDOW_FIT_SCALES]:
            # Skip invalid combinations where WINDOW_FIT < WINDOW_HOLD
            if window_fit_opt < window_hold_opt:
                continue

            config_key = f"hold_{window_hold_opt}_fit_{window_fit_opt}"
            # print(f"\nBacktesting configuration: WINDOW_HOLD={window_hold_opt}, WINDOW_FIT={window_fit_opt}")

            try:
                # Initialize agents
                agents_opt = initialize_agents(env_opt, window_hold=window_hold_opt, hodl_asset='BTC', allow_short=ALLOW_SHORT)

                # Run backtest for HODL and target strategy
                strategy_order_opt, strategy_metadata_opt = create_strategy_list(
                    strategies=['HODL', STRATEGY_OPT],
                    exclude_list=[]
                )

                # Ensure all backtests have EXACTLY the same length (360 days)
                results_opt, asset_names_opt, strategy_labels_opt, cumulative_returns_opt = (
                    run_backtesting(
                        env_opt,
                        agents_opt,
                        strategy_order_opt,
                        strategy_metadata_opt,
                        window_fit_opt,
                        window_hold_opt,
                        target_length=BACKTEST_DAYS  # Force exactly 360 days
                    )
                )

                # Store results with combined key
                optimization_results[config_key] = {
                    'results': results_opt,
                    'strategy_order': strategy_order_opt,
                    'strategy_labels': strategy_labels_opt,
                    'window_fit': window_fit_opt,
                    'window_hold': window_hold_opt,
                    'asset_names': asset_names_opt,
                    'cumulative_returns': cumulative_returns_opt
                }
                optimization_cumulative_returns[config_key] = cumulative_returns_opt

            except Exception as e:
                print(f"Error with WINDOW_HOLD={window_hold_opt}, WINDOW_FIT={window_fit_opt}: {str(e)}")
                continue

    # print(f"\nCompleted testing {len(optimization_results)} configurations")
    return optimization_cumulative_returns, optimization_results


@app.cell
def _(
    STRATEGY_OPT,
    cumulative_returns_comparison,
    optimization_cumulative_returns,
    prepare_optimization_results,
):
    # Use refactored functions to compare optimization results
    cumulative_dict, returns_dict = prepare_optimization_results(
        optimization_cumulative_returns,
        strategy_name=STRATEGY_OPT,
        benchmark_name='HODL'
    )

    # Plot all optimization results together
    cumulative_returns_comparison(
        cumulative_dict,
        title=f'{STRATEGY_OPT} Strategy: Rebalancing Period Comparison',
        benchmark_keys='BTC'
    )
    return (returns_dict,)


@app.cell
def _(ALLOW_SHORT, BENCHMARK, optimization_results, plot_all_strategies):
    # Plot detailed analysis for each rebalancing period configuration
    for _config_key, _config in optimization_results.items():
        _window_hold = _config['window_hold']
        _window_fit = _config['window_fit']
        # print(f"\n=== Detailed Analysis for WINDOW_HOLD={_window_hold}, WINDOW_FIT={_window_fit} ===")
        plot_all_strategies(
            _config['strategy_order'],
            _config['results'],
            _config['strategy_labels'],
            _config['cumulative_returns'],
            _config['asset_names'],
            _window_hold,
            benchmark_key=BENCHMARK,
            window_fit=_window_fit,
            config_key=_config_key,
            allow_short=ALLOW_SHORT
        )
    return


@app.cell
def _(print_strategy_stats, returns_dict):
    # Print statistics for all configurations
    print("\n=== Performance Statistics for Rebalancing Periods === ")
    print_strategy_stats(returns_dict, benchmark_name='HODL (BTC)')
    return


@app.cell
def _(STRATEGY_OPT, np, optimization_results, pl):
    # Create summary table of all configurations
    summary_data = []

    for _config_key, _config in optimization_results.items():
        _window_hold = _config['window_hold']
        _window_fit = _config['window_fit']

        # Get strategy returns (not HODL) and convert to numpy arrays
        strategy_returns = np.array(_config['results'][STRATEGY_OPT]['flattened'])
        hodl_returns = np.array(_config['results']['HODL']['flattened'])

        # Calculate metrics
        final_return = (1 + strategy_returns).prod() - 1
        hodl_final_return = (1 + hodl_returns).prod() - 1

        sharpe = np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(252) if np.std(strategy_returns) > 0 else 0
        max_drawdown = np.min(np.minimum.accumulate((1 + strategy_returns).cumprod()) / np.maximum.accumulate((1 + strategy_returns).cumprod()) - 1)

        summary_data.append({
            'WINDOW_HOLD': _window_hold,
            'WINDOW_FIT': _window_fit,
            'FIT/HOLD Ratio': f"{_window_fit/_window_hold:.1f}",
            f'{STRATEGY_OPT} Return': f"{final_return*100:.2f}%",
            'HODL Return': f"{hodl_final_return*100:.2f}%",
            'Excess Return': f"{(final_return - hodl_final_return)*100:.2f}%",
            'Sharpe Ratio': f"{sharpe:.3f}",
            'Max Drawdown': f"{max_drawdown*100:.2f}%"
        })

    summary_df = pl.DataFrame(summary_data)
    summary_df = summary_df.sort(['WINDOW_HOLD', 'WINDOW_FIT'])

    print(f"\n=== Grid Search Results Summary for {STRATEGY_OPT} ===")
    print(summary_df)

    # Find best configuration
    excess_return_col = summary_df['Excess Return'].map_elements(lambda x: float(x.rstrip('%')), return_dtype=pl.Float64)
    best_idx = excess_return_col.arg_max()
    best_config = summary_df.row(best_idx, named=True)
    # print(f"\nBest Configuration:")
    # print(f"  WINDOW_HOLD: {int(best_config['WINDOW_HOLD'])}")
    # print(f"  WINDOW_FIT: {int(best_config['WINDOW_FIT'])}")
    # print(f"  Excess Return vs HODL: {best_config['Excess Return']}")
    return


@app.cell
def _():
    # Generate animated GIFs for all strategies
    # create_all_gifs(results_by_strategy, strategy_labels)
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import warnings

    warnings.filterwarnings("ignore")

    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    from src.environments.environment import (
        ETFEnvironment,
        CryptoEnvironment,
    )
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
    from src.agents.deep_rl_agent import DeepRLAgent
    from src.utils.visualization import create_gif_from_images
    from src.routines.strategy_helpers import (
        initialize_agents,
        run_backtesting,
        cumulative_returns_comparison,
        create_strategy_list,
        print_strategy_stats,
        plot_all_strategies,
        create_all_gifs,
        prepare_optimization_results,
        plot_returns_distribution,
    )
    return (
        CryptoEnvironment,
        create_strategy_list,
        cumulative_returns_comparison,
        initialize_agents,
        np,
        pl,
        plot_all_strategies,
        plot_returns_distribution,
        prepare_optimization_results,
        print_strategy_stats,
        run_backtesting,
    )


if __name__ == "__main__":
    app.run()

"""
Streamlined strategy helpers for notebook experiments.
Provides high-level 1-liner functions for common workflow patterns.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

from src.agents.agent import (
    MinVarianceAgent, MaxSharpeAgent, MaxDecorrelationAgent,
    MaxReturnsAgent, PCAAgent, HRPAgent, SmoothingAgent, AutoencoderAgent
)
from src.utils.utils import print_stats
from src.utils.visualization import plot_strategy_analysis, create_all_strategy_gifs
import matplotlib.pyplot as plt


def top_n_performers(data, n=None, method='sharpe', window=252):
    """
    Select top N performing assets based on specified metric.

    Parameters:
    -----------
    data : pd.DataFrame
        Asset price/return data
    n : int, optional
        Number of top assets to select (default: all assets)
    method : str
        Selection method: 'sharpe', 'returns', 'volatility' (default: 'sharpe')
    window : int
        Lookback window for calculation (default: 252)

    Returns:
    --------
    list
        Selected asset names
    """
    if n is None:
        return list(data.columns)

    # Calculate returns
    returns = data.pct_change().dropna()

    if method == 'sharpe':
        metrics = returns.mean() / returns.std() * np.sqrt(252)
        selected = metrics.nlargest(n).index.tolist()
    elif method == 'returns':
        metrics = returns.mean() * 252
        selected = metrics.nlargest(n).index.tolist()
    elif method == 'volatility':
        metrics = returns.std() * np.sqrt(252)
        selected = metrics.nsmallest(n).index.tolist()
    else:
        raise ValueError(f"Unknown method: {method}")

    return selected


def initialize_agents(n_assets, window_hold=30, encoding_dim=None, allow_short=True, strategies=None):
    """
    Initialize strategy agents with standard configuration.

    Parameters:
    -----------
    n_assets : int
        Number of assets in portfolio
    window_hold : int
        Holding period for forecasting agents (default: 30)
    encoding_dim : int, optional
        Encoding dimension for autoencoder (default: min(5, n_assets-1))
    allow_short : bool
        Whether to allow short positions (default: True)
    strategies : list, optional
        List of strategies to initialize. If None, initializes all agents.

    Returns:
    --------
    dict
        Dictionary of initialized agents
    """
    if encoding_dim is None:
        encoding_dim = min(5, n_assets - 1)

    # All available agents
    all_agents = {
        'MINVAR': MinVarianceAgent(n_assets, allow_short=allow_short),
        'MAXRET': MaxReturnsAgent(n_assets, allow_short=allow_short),
        'MAXSHARPE': MaxSharpeAgent(n_assets, allow_short=allow_short),
        'MAXDECORR': MaxDecorrelationAgent(n_assets, allow_short=allow_short),
        'PCA': PCAAgent(n_assets, allow_short=allow_short, pc_id=0),
        'HRP': HRPAgent(n_assets, allow_short=allow_short),
        'SMOOTHING': SmoothingAgent(n_assets, allow_short=allow_short, forecast_horizon=window_hold),
        'AUTOENCODER': AutoencoderAgent(n_assets, allow_short=allow_short, encoding_dim=encoding_dim),
    }

    # Return only requested strategies, or all if none specified
    if strategies is None:
        return all_agents
    else:
        return {strategy: all_agents[strategy] for strategy in strategies if strategy in all_agents}


def create_strategy_list(benchmark_key='BTC', benchmark_label='BTC Baseline', strategies=None):
    """
    Create standardized strategy configuration.

    Parameters:
    -----------
    benchmark_key : str
        Key for benchmark strategy (default: 'BTC')
    benchmark_label : str
        Display label for benchmark (default: 'BTC Baseline')
    strategies : list, optional
        List of specific strategies to include. If None, includes all strategies.
        Available strategies: 'EQUAL', 'MINVAR', 'MAXRET', 'MAXSHARPE',
        'MAXDECORR', 'PCA', 'HRP', 'SMOOTHING', 'AUTOENCODER'

    Returns:
    --------
    tuple
        (strategy_order, strategy_metadata)
    """
    # Default strategy list (all available strategies)
    all_strategies = [
        'EQUAL',
        'MINVAR',
        'MAXRET',
        'MAXSHARPE',
        'MAXDECORR',
        'PCA',
        'HRP',
        'SMOOTHING',
        'AUTOENCODER',
    ]

    # Use provided strategies or default to all
    if strategies is None:
        strategies = all_strategies
    else:
        # Validate that all requested strategies are available
        invalid_strategies = [s for s in strategies if s not in all_strategies]
        if invalid_strategies:
            raise ValueError(f"Invalid strategies: {invalid_strategies}. Available: {all_strategies}")

    # Build strategy order with benchmark first
    strategy_order = [benchmark_key] + strategies

    # Complete metadata for all possible strategies
    all_strategy_metadata = {
        'EQUAL': {'label': 'Equal Weight', 'state_key': 'static', 'image_dir': 'equal'},
        'MINVAR': {'label': 'Minimum Variance', 'state_key': 'default', 'image_dir': 'minvar'},
        'MAXRET': {'label': 'Maximum Returns', 'state_key': 'default', 'image_dir': 'maxret'},
        'MAXSHARPE': {'label': 'Maximum Sharpe', 'state_key': 'default', 'image_dir': 'sharpe'},
        'MAXDECORR': {'label': 'Decorrelation', 'state_key': 'default', 'image_dir': 'decorr'},
        'PCA': {'label': 'PCA PC0', 'state_key': 'default', 'image_dir': 'pca'},
        'HRP': {'label': 'Hierarchical Risk Parity', 'state_key': 'default', 'image_dir': 'hrp'},
        'SMOOTHING': {'label': 'Holt Smoothing', 'state_key': 'raw', 'image_dir': 'smoothing'},
        'AUTOENCODER': {'label': 'Autoencoder', 'state_key': 'raw', 'image_dir': 'ae'},
    }

    # Build strategy metadata for benchmark + selected strategies
    strategy_metadata = {
        benchmark_key: {'label': benchmark_label, 'state_key': 'baseline', 'image_dir': None}
    }

    for strategy in strategies:
        strategy_metadata[strategy] = all_strategy_metadata[strategy]

    return strategy_order, strategy_metadata


def run_backtesting(env, agents, strategy_order, strategy_metadata,
                   window_fit, window_hold, benchmark_key, selected_assets=None):
    """
    Run complete backtesting workflow with all strategies.

    Parameters:
    -----------
    env : Environment
        Trading environment
    agents : dict
        Dictionary of strategy agents
    strategy_order : list
        Ordered list of strategy keys
    strategy_metadata : dict
        Strategy configuration metadata
    window_fit : int
        Training window size
    window_hold : int
        Holding period size
    benchmark_key : str
        Benchmark strategy key
    selected_assets : list, optional
        List of selected asset names to use (default: all assets)

    Returns:
    --------
    tuple
        (results_by_strategy, asset_names, strategy_labels, cumulative_returns)
    """
    # Initialize results structure
    results_by_strategy = {
        name: {
            'label': strategy_metadata[name]['label'],
            'returns': [],
            'actions': [],
            'image_dir': strategy_metadata[name]['image_dir'],
        }
        for name in strategy_order
    }

    asset_names = None
    benchmark_column_index = None

    # Run backtest
    for i in range(window_fit, len(env.data), window_hold):
        state_default = env.get_state(i, window_fit, is_cov_matrix=False)

        # Filter to selected assets if specified
        if selected_assets is not None:
            available_assets = [asset for asset in selected_assets if asset in state_default.columns]
            if available_assets:
                state_default = state_default[available_assets]

        if asset_names is None:
            asset_names = state_default.columns.tolist()
        if benchmark_column_index is None:
            benchmark_column_index = (
                state_default.columns.get_loc(benchmark_key)
                if benchmark_key in state_default.columns
                else 0
            )

        state_raw = env.get_state(i, window_fit, is_cov_matrix=False, is_raw_time_series=True)
        state_action = env.get_state(i + window_hold, window_hold, is_cov_matrix=False)

        # Filter state_raw and state_action to selected assets if specified
        if selected_assets is not None:
            available_assets = [asset for asset in selected_assets if asset in state_raw.columns]
            if available_assets:
                state_raw = state_raw[available_assets]
            available_assets = [asset for asset in selected_assets if asset in state_action.columns]
            if available_assets:
                state_action = state_action[available_assets]

        state_action_values = state_action.to_numpy()
        n_assets_window = state_action_values.shape[1]

        for name in strategy_order:
            meta = strategy_metadata[name]
            state_key = meta['state_key']

            if state_key == 'baseline':
                baseline_returns = state_action.iloc[:, benchmark_column_index].tolist()
                results_by_strategy[name]['returns'].append(baseline_returns)
                continue

            if state_key == 'static':
                weights = np.ones(n_assets_window, dtype=float) / n_assets_window
            else:
                state_input = state_raw if state_key == 'raw' else state_default
                agent = agents[name]
                weights = np.asarray(agent.act(state_input), dtype=float).reshape(-1)

            # Normalize weights
            weights = _normalize_weights(weights, n_assets_window)

            period_returns = state_action_values @ weights
            results_by_strategy[name]['returns'].append(period_returns.tolist())
            results_by_strategy[name]['actions'].append(weights.tolist())

    # Flatten returns
    for name, data in results_by_strategy.items():
        data['flattened'] = [item for sublist in data['returns'] for item in sublist]
        if not data['actions']:
            data['actions'] = None

    # Calculate cumulative returns and labels
    strategy_labels = {name: meta['label'] for name, meta in strategy_metadata.items()}
    cumulative_returns = {
        name: np.array(data['flattened'], dtype=float).cumsum()
        for name, data in results_by_strategy.items()
    }

    return results_by_strategy, asset_names, strategy_labels, cumulative_returns


def cumulative_returns_comparison(strategy_order, strategy_labels, cumulative_returns, benchmark_key):
    """
    Plot cumulative returns comparison for all strategies.

    Parameters:
    -----------
    strategy_order : list
        Ordered list of strategy keys
    strategy_labels : dict
        Strategy display labels
    cumulative_returns : dict
        Cumulative returns for each strategy
    benchmark_key : str
        Benchmark strategy key
    """
    plt.figure(figsize=(14, 6))
    for name in strategy_order:
        series = cumulative_returns[name]
        label = strategy_labels[name]
        style = '--' if name == benchmark_key else '-'
        linewidth = 2.0 if name == benchmark_key else 1.5
        color = 'black' if name == benchmark_key else None
        plt.plot(series, label=label, linestyle=style, linewidth=linewidth, color=color)

    plt.title('Cumulative Return Comparison Across Strategies')
    plt.xlabel('Time Step')
    plt.ylabel('Cumulative Return')
    plt.legend(loc='upper left', ncol=2)
    plt.grid(alpha=0.3)
    plt.show()


def print_backtest_stats(results_by_strategy, strategy_order, strategy_labels, benchmark_key):
    """
    Print performance statistics for all strategies.

    Parameters:
    -----------
    results_by_strategy : dict
        Strategy results
    strategy_order : list
        Ordered list of strategy keys
    strategy_labels : dict
        Strategy display labels
    benchmark_key : str
        Benchmark strategy key
    """
    print_stats([
        (strategy_labels[name], results_by_strategy[name]['flattened'])
        for name in strategy_order
    ], results_by_strategy[benchmark_key]['flattened'])


def plot_all_strategies(strategy_order, benchmark_key, results_by_strategy,
                       strategy_labels, cumulative_returns, asset_names, window_hold):
    """
    Generate plots for all strategies (excluding benchmark).

    Parameters:
    -----------
    strategy_order : list
        Ordered list of strategy keys
    benchmark_key : str
        Benchmark strategy key
    results_by_strategy : dict
        Strategy results
    strategy_labels : dict
        Strategy display labels
    cumulative_returns : dict
        Cumulative returns for each strategy
    asset_names : list
        Asset names
    window_hold : int
        Holding period size
    """
    for strategy_key in strategy_order:
        if strategy_key == benchmark_key:
            continue
        plot_strategy_analysis(strategy_key, benchmark_key, results_by_strategy,
                             strategy_labels, cumulative_returns, asset_names, window_hold)


def create_all_gifs(results_by_strategy, strategy_labels):
    """
    Create animated GIFs for all strategies with image directories.

    Parameters:
    -----------
    results_by_strategy : dict
        Strategy results
    strategy_labels : dict
        Strategy display labels
    """
    create_all_strategy_gifs(results_by_strategy, strategy_labels)


def _normalize_weights(weights, n_assets_window):
    """Normalize and validate portfolio weights."""
    if weights.size != n_assets_window:
        if weights.size < n_assets_window:
            weights = np.concatenate([
                weights,
                np.zeros(n_assets_window - weights.size, dtype=float),
            ])
        else:
            weights = weights[:n_assets_window]

    if not np.all(np.isfinite(weights)):
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    abs_sum = np.sum(np.abs(weights))
    if abs_sum > 0:
        weights /= abs_sum
    else:
        weights = np.ones(n_assets_window, dtype=float) / n_assets_window

    return weights
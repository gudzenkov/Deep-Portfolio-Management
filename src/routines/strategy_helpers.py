"""
Optimized strategy helper functions for portfolio backtesting.
Maintains functional correctness and proper backtesting rules.
"""

import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional, Any

# Import agents
from src.agents.agent import (
    MinVarianceAgent, MaxSharpeAgent, MaxDecorrelationAgent,
    MaxReturnsAgent, PCAAgent, HRPAgent, SmoothingAgent, AutoencoderAgent
)
from src.agents.static_agents import SingleAssetAgent, EqualWeightAgent


def _normalize_weights(weights: np.ndarray, n_assets: int) -> np.ndarray:
    """
    Normalize portfolio weights to sum to 1.

    CRITICAL: NO silent fallbacks - fails explicitly on mismatch or invalid data.

    Parameters:
    -----------
    weights : np.ndarray
        Raw portfolio weights
    n_assets : int
        Expected number of assets

    Returns:
    --------
    np.ndarray
        Normalized weights summing to 1

    Raises:
    -------
    ValueError
        If weights size doesn't match n_assets or weights are invalid
    """
    weights = np.asarray(weights, dtype=float).reshape(-1)

    # Validate size match
    if weights.size != n_assets:
        raise ValueError(
            f"CRITICAL: Got {weights.size} weights but need {n_assets}"
        )

    # Validate no NaN or inf
    if not np.isfinite(weights).all():
        raise ValueError(
            f"CRITICAL: Non-finite weights detected: {weights}"
        )

    # Calculate sum
    weight_sum = weights.sum()

    # Fail if all weights are zero
    if weight_sum == 0:
        raise ValueError("CRITICAL: All weights are zero - cannot normalize")

    # Normalize
    normalized = weights / weight_sum

    # Final validation
    if not np.isclose(normalized.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"CRITICAL: Normalized weights sum to {normalized.sum()}, not 1.0"
        )

    return normalized


def calculate_static_returns(env, strategy_name: str, asset_names: List[str],
                            max_index: int, hodl_asset: str = 'BTC') -> Dict[str, Any]:
    """
    Calculate returns for static (buy-and-hold) strategies.

    Parameters:
    -----------
    env : Environment
        Trading environment with price data
    strategy_name : str
        Name of strategy ('HODL' or 'EQUAL')
    asset_names : List[str]
        List of asset names
    max_index : int
        Maximum time index for backtesting
    hodl_asset : str
        Asset to hold for HODL strategy

    Returns:
    --------
    dict
        Dictionary with daily_returns, weights, and other data
    """
    if strategy_name == 'HODL':
        # HODL: 100% in one asset
        hodl_idx = asset_names.index(hodl_asset) if hodl_asset in asset_names else 0

        # Get prices for HODL asset
        prices = env.data.slice(0, max_index).select([asset_names[hodl_idx]]).to_numpy().flatten()

        # Calculate daily returns
        daily_returns = np.zeros(len(prices))
        if len(prices) > 1:
            daily_returns[1:] = np.diff(prices) / prices[:-1]

        # Create weight vector
        weights = np.zeros(len(asset_names))
        weights[hodl_idx] = 1.0

    elif strategy_name == 'EQUAL':
        # Equal Weight: Buy once with equal allocation and hold
        n_assets = len(asset_names)
        weights = np.ones(n_assets) / n_assets

        # Get all prices - NO null filling (fail if nulls exist)
        prices_df = env.data.slice(0, max_index).select(asset_names)

        # Validate no nulls
        null_count = prices_df.null_count().sum_horizontal()[0]
        if null_count > 0:
            raise ValueError(f"CRITICAL: {null_count} null values in price data")

        # Calculate portfolio value using polars operations - preserve column info
        # Get first row for initial prices
        initial_prices = prices_df.select(pl.all().first()).row(0)

        # Validate all initial prices are positive
        if any(p <= 0 for p in initial_prices):
            raise ValueError(f"CRITICAL: Non-positive initial prices: {initial_prices}")

        # Calculate initial shares per asset for equal weighting
        initial_shares = np.array([1.0 / (n_assets * p) for p in initial_prices])

        # VECTORIZED: Calculate all portfolio values in single matrix operation
        # Convert to numpy matrix once: shape (n_timesteps, n_assets)
        prices_matrix = prices_df.to_numpy()

        # Validate shape once (not per row)
        assert prices_matrix.shape[1] == len(initial_shares), \
            f"CRITICAL: {prices_matrix.shape[1]} columns but {len(initial_shares)} shares"

        # Single matrix multiplication computes all portfolio values at once
        # prices_matrix @ initial_shares broadcasts correctly
        portfolio_values = prices_matrix @ initial_shares  # Shape: (n_timesteps,)

        # Calculate daily returns from portfolio values
        daily_returns = np.zeros(len(portfolio_values))
        if len(portfolio_values) > 1:
            daily_returns[1:] = np.diff(portfolio_values) / portfolio_values[:-1]

    else:
        raise ValueError(f"Unknown static strategy: {strategy_name}")

    return {
        'daily_returns': daily_returns,
        'weights': weights,
        'flattened': daily_returns.tolist(),
        'returns': [[r] for r in daily_returns]
    }


def initialize_agents(env, window_hold: int = 30, encoding_dim: Optional[int] = None,
                     allow_short: bool = False, strategies: Optional[List[str]] = None,
                     hodl_asset: str = 'BTC') -> Dict[str, Any]:
    """
    Initialize strategy agents with optimized configuration.

    Parameters:
    -----------
    env : Environment
        Trading environment
    window_hold : int
        Holding period for forecasting agents
    encoding_dim : int, optional
        Encoding dimension for autoencoder
    allow_short : bool
        Whether to allow short positions
    strategies : list, optional
        List of strategies to initialize
    hodl_asset : str
        Asset to hold for HODL strategy

    Returns:
    --------
    dict
        Dictionary of initialized agents
    """
    n_assets = len(env.data.columns)

    if encoding_dim is None:
        encoding_dim = min(5, n_assets - 1)

    # Find HODL asset index
    columns_list = env.data.columns
    hodl_asset_index = columns_list.index(hodl_asset) if hodl_asset in columns_list else 0

    # Initialize all agents
    all_agents = {
        'HODL': SingleAssetAgent(n_assets, asset_index=hodl_asset_index),
        'EQUAL': EqualWeightAgent(n_assets),
        'MINVAR': MinVarianceAgent(n_assets, allow_short=allow_short),
        'MAXRET': MaxReturnsAgent(n_assets, allow_short=allow_short),
        'MAXSHARPE': MaxSharpeAgent(n_assets, allow_short=allow_short),
        'MAXDECORR': MaxDecorrelationAgent(n_assets, allow_short=allow_short),
        'PCA': PCAAgent(n_assets, allow_short=allow_short, pc_id=0),
        'HRP': HRPAgent(n_assets, allow_short=allow_short),
        'SMOOTHING': SmoothingAgent(n_assets, allow_short=allow_short, forecast_horizon=window_hold),
        'AUTOENCODER': AutoencoderAgent(n_assets, allow_short=allow_short, encoding_dim=encoding_dim),
    }

    # Return requested strategies or all
    if strategies is None:
        return all_agents
    return {k: v for k, v in all_agents.items() if k in strategies}


def run_backtesting(env, agents: Dict, strategy_order: List[str], strategy_metadata: Dict,
                   window_fit: int, window_hold: int, selected_assets: Optional[List[str]] = None,
                   start_index: Optional[int] = None, end_index: Optional[int] = None,
                   target_length: Optional[int] = None, hodl_key: str = 'HODL',
                   hodl_asset: str = 'BTC') -> Tuple[Dict, List[str], Dict, Dict]:
    """
    Optimized backtesting workflow with proper handling of static strategies.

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

    # Get asset names
    sample_state = env.get_state(min(window_fit, len(env.data)-1), 1, is_cov_matrix=False)
    if selected_assets:
        available_assets = [a for a in selected_assets if a in sample_state.columns]
        if available_assets:
            sample_state = sample_state.select(available_assets)
    asset_names = list(sample_state.columns)

    max_index = end_index if end_index is not None else len(env.data)

    # OPTIMIZED: Preallocate numpy arrays instead of lists for better performance
    # We'll collect returns in lists first, then convert once at the end
    all_returns_by_strategy = {name: [] for name in strategy_order}

    # Define static strategies
    STATIC_STRATEGIES = ['HODL', 'EQUAL']

    # Process static strategies first (calculate all returns at once)
    for static_name in STATIC_STRATEGIES:
        if static_name not in strategy_order:
            continue

        static_data = calculate_static_returns(
            env, static_name, asset_names, max_index, hodl_asset
        )

        all_returns_by_strategy[static_name] = static_data['daily_returns'].tolist()

        # Store actions (one per rebalancing period for consistency)
        n_periods = (max_index // window_hold) + 1
        results_by_strategy[static_name]['actions'] = [static_data['weights'].tolist()] * n_periods
        results_by_strategy[static_name]['flattened'] = static_data['flattened']
        results_by_strategy[static_name]['returns'] = static_data['returns']

    # Process dynamic strategies with periodic rebalancing
    if window_hold > 0:
        # Initial warm-up period (all dynamic strategies use 100% BTC)
        initial_hold_end = min(window_hold, max_index)
        initial_prices = env.data.slice(0, initial_hold_end)

        if selected_assets:
            available_assets = [a for a in selected_assets if a in initial_prices.columns]
            if available_assets:
                initial_prices = initial_prices.select(available_assets)

        # Calculate initial returns using native polars - NO fill_null
        initial_returns_pl = initial_prices.select(
            pl.all().pct_change()
        ).slice(1, None)  # Drop first null row

        # Validate no nulls after pct_change
        null_count = initial_returns_pl.null_count().sum_horizontal()[0]
        if null_count > 0:
            raise ValueError(f"CRITICAL: {null_count} null values in initial returns")

        # Convert to numpy maintaining column order for matrix operations
        initial_returns = initial_returns_pl.to_numpy()

        # Prepend zero return for first timestep (no return on day 0)
        initial_returns = np.vstack([np.zeros((1, initial_returns.shape[1])), initial_returns])

        # Initial weights (100% BTC for dynamic strategies)
        btc_index = asset_names.index('BTC') if 'BTC' in asset_names else 0
        initial_weights = np.zeros(initial_returns.shape[1])
        initial_weights[btc_index] = 1.0

        # Process initial period for dynamic strategies
        for name in strategy_order:
            if name in STATIC_STRATEGIES:
                continue

            period_returns = initial_returns @ initial_weights
            all_returns_by_strategy[name].extend(period_returns.tolist())
            results_by_strategy[name]['actions'].append(initial_weights.tolist())

    # Rebalancing loop for dynamic strategies
    # Minimum lookback required for stable correlation/covariance estimation
    # Use window_fit as the minimum, with a floor of 5 days for numerical stability
    min_lookback = max(5, window_fit)

    for i in range(window_hold, max_index + 1, window_hold):
        if i >= max_index:
            break

        actual_window_hold = min(window_hold, max_index - i)
        if actual_window_hold <= 0:
            continue

        # Skip if we don't have enough data for stable correlation estimation
        if i < min_lookback:
            # For early timesteps, extend holding period with initial BTC allocation
            btc_index = asset_names.index('BTC') if 'BTC' in asset_names else 0
            initial_weights = np.zeros(len(asset_names))
            initial_weights[btc_index] = 1.0

            action_prices = env.data.slice(i, actual_window_hold)
            if selected_assets:
                available = [a for a in selected_assets if a in action_prices.columns]
                if available:
                    action_prices = action_prices.select(available)

            action_returns_pl = action_prices.select(
                pl.all().pct_change()
            ).slice(1, None)

            action_returns = action_returns_pl.to_numpy()
            action_returns = np.vstack([np.zeros((1, action_returns.shape[1])), action_returns])

            for name in strategy_order:
                if name in STATIC_STRATEGIES:
                    continue
                period_returns = action_returns @ initial_weights
                all_returns_by_strategy[name].extend(period_returns.tolist())
                results_by_strategy[name]['actions'].append(initial_weights.tolist())
            continue

        # Get state for decision making (lookback data)
        # Use window_fit if we have enough data, otherwise use all available data (but at least min_lookback)
        actual_lookback = min(i, window_fit) if i >= min_lookback else min(i, min_lookback)
        state_default = env.get_state(i, actual_lookback, is_cov_matrix=False)
        state_raw = env.get_state(i, actual_lookback, is_cov_matrix=False, is_raw_time_series=True)

        # Get prices for action period
        action_prices = env.data.slice(i, actual_window_hold)

        # Filter assets if needed
        if selected_assets:
            available = [a for a in selected_assets if a in state_default.columns]
            if available:
                state_default = state_default.select(available)
                state_raw = state_raw.select(available)
                action_prices = action_prices.select(available)

        # Calculate returns for action period using native polars - NO fill_null
        action_returns_pl = action_prices.select(
            pl.all().pct_change()
        ).slice(1, None)  # Drop first null row

        # Validate no nulls after pct_change
        null_count = action_returns_pl.null_count().sum_horizontal()[0]
        if null_count > 0:
            raise ValueError(
                f"CRITICAL: {null_count} null values in returns at timestep {i}"
            )

        # Convert to numpy maintaining column order for matrix operations
        action_returns = action_returns_pl.to_numpy()

        # Prepend zero return for first timestep of this period
        action_returns = np.vstack([np.zeros((1, action_returns.shape[1])), action_returns])
        n_assets_window = action_returns.shape[1]

        # Process each dynamic strategy
        for name in strategy_order:
            if name in STATIC_STRATEGIES:
                continue

            meta = strategy_metadata[name]
            state_key = meta['state_key']

            # Get agent action
            if name in agents:
                state_input = state_raw if state_key == 'raw' else state_default
                agent = agents[name]
                weights = np.asarray(agent.act(state_input), dtype=float).reshape(-1)
            else:
                weights = np.ones(n_assets_window) / n_assets_window

            # Normalize weights
            weights = _normalize_weights(weights, n_assets_window)

            # Calculate returns
            period_returns = action_returns @ weights
            all_returns_by_strategy[name].extend(period_returns.tolist())
            results_by_strategy[name]['actions'].append(weights.tolist())

    # Store final results
    for name in strategy_order:
        if name not in STATIC_STRATEGIES:  # Static strategies already have these set
            results_by_strategy[name]['flattened'] = all_returns_by_strategy[name]
            results_by_strategy[name]['returns'] = [[r] for r in all_returns_by_strategy[name]]

        if not results_by_strategy[name]['actions']:
            results_by_strategy[name]['actions'] = None

    # Calculate labels
    strategy_labels = {name: meta['label'] for name, meta in strategy_metadata.items()}

    # Calculate cumulative returns using proper compounding
    cumulative_returns = {
        name: np.cumprod(1 + np.array(returns, dtype=float)) - 1
        for name, returns in all_returns_by_strategy.items()
    }

    return results_by_strategy, asset_names, strategy_labels, cumulative_returns


def create_strategy_list(strategies: Optional[List[str]] = None,
                        exclude_list: Optional[List[str]] = None,
                        include_hodl: bool = True) -> Tuple[List[str], Dict]:
    """
    Create standardized strategy configuration.

    Returns:
    --------
    tuple
        (strategy_order, strategy_metadata)
    """
    # All available strategies
    all_strategies = [
        'HODL', 'EQUAL', 'MINVAR', 'MAXRET', 'MAXSHARPE',
        'MAXDECORR', 'PCA', 'HRP', 'SMOOTHING', 'AUTOENCODER',
    ]

    # Build strategy list
    if strategies is None:
        strategies = all_strategies.copy()

    # Apply exclusions
    if exclude_list:
        strategies = [s for s in strategies if s not in exclude_list]

    # Handle HODL inclusion
    if not include_hodl and 'HODL' in strategies:
        strategies.remove('HODL')

    # Strategy metadata
    all_metadata = {
        'HODL': {'label': 'HODL (BTC)', 'state_key': 'static', 'image_dir': 'hodl'},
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

    strategy_metadata = {s: all_metadata[s] for s in strategies if s in all_metadata}

    return strategies, strategy_metadata


# Import visualization dependencies
from src.utils.utils import print_stats
from src.utils.visualization import plot_strategy_analysis, create_all_strategy_gifs, plot_returns_distribution
import matplotlib.pyplot as plt
import sys


def cumulative_returns_comparison(cumulative_returns_dict: Dict, title: str = 'Cumulative Return Comparison',
                                 benchmark_keys: Optional[Any] = None, figsize: Tuple = (14, 6), ncol: int = 2):
    """Plot cumulative returns comparison for multiple strategies."""
    benchmark_keys = [benchmark_keys] if isinstance(benchmark_keys, str) else (benchmark_keys or [])

    plt.figure(figsize=figsize)

    for name, series in cumulative_returns_dict.items():
        style = {'linestyle': '--', 'linewidth': 2.0, 'color': 'gold'} if any(bk in name for bk in benchmark_keys) else {'linestyle': '-', 'linewidth': 1.5}
        plt.plot(series, label=name, **style)

    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Cumulative Return')
    plt.legend(loc='upper left', ncol=ncol)
    plt.grid(alpha=0.3)

    if hasattr(sys, 'ps1') or 'marimo' in sys.modules:
        plt.show()
    else:
        plt.close()


def print_strategy_stats(returns_dict: Dict, benchmark_name: Optional[str] = None):
    """Print performance statistics for multiple strategies."""
    stats_list = [(name, returns) for name, returns in returns_dict.items()]

    if benchmark_name is None:
        benchmark_returns = list(returns_dict.values())[0] if returns_dict else []
    else:
        benchmark_returns = returns_dict.get(benchmark_name, [])

    print_stats(stats_list, benchmark_returns)


def prepare_optimization_results(optimization_cumulative_returns: Dict, strategy_name: str = 'MAXDECORR',
                                benchmark_name: str = 'HODL') -> Tuple[Dict, Dict]:
    """Convert optimization results to unified format for comparison."""
    cumulative_dict = {}
    returns_dict = {}

    for config_key, strategies_dict in optimization_cumulative_returns.items():
        param_str = config_key if isinstance(config_key, str) and 'hold_' in config_key else f"hold_{config_key}"

        for strat_key, cum_returns in strategies_dict.items():
            display_name = "HODL (BTC)" if benchmark_name in strat_key else f"{strategy_name} ({param_str})"
            cumulative_dict[display_name] = cum_returns

            if len(cum_returns) > 0:
                cum_array = np.array(cum_returns)
                raw_returns = np.zeros_like(cum_array)
                raw_returns[0] = cum_array[0]
                if len(cum_array) > 1:
                    raw_returns[1:] = (1 + cum_array[1:]) / (1 + cum_array[:-1]) - 1
                returns_dict[display_name] = raw_returns.tolist()

    return cumulative_dict, returns_dict


def plot_all_strategies(strategy_order: List[str], results_by_strategy: Dict,
                       strategy_labels: Dict, cumulative_returns: Dict,
                       asset_names: List[str], window_hold: int,
                       benchmark_key: str = 'HODL', window_fit: Optional[int] = None,
                       config_key: Optional[str] = None, allow_short: bool = False):
    """Generate plots for all strategies."""
    # Create modified labels if config_key is provided
    if config_key:
        modified_labels = {}
        for key, label in strategy_labels.items():
            if key in [benchmark_key, 'HODL', 'EQUAL']:
                modified_labels[key] = label
            else:
                modified_labels[key] = f"{key} ({config_key})"
    else:
        modified_labels = strategy_labels

    for strategy_key in strategy_order:
        # Skip strategies without actions or benchmark
        if not results_by_strategy[strategy_key]['actions'] or strategy_key == benchmark_key:
            continue

        plot_strategy_analysis(strategy_key, benchmark_key, results_by_strategy,
                             modified_labels, cumulative_returns, asset_names, window_hold,
                             generate_images=False, allow_short=allow_short)


def create_all_gifs(results_by_strategy: Dict, strategy_labels: Dict):
    """Create animated GIFs for all strategies."""
    create_all_strategy_gifs(results_by_strategy, strategy_labels)
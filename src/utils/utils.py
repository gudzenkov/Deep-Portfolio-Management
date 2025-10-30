import numpy as np
import polars as pl
import pandas as pd

import statsmodels.api as sm
from statsmodels import regression

import matplotlib
import os

import matplotlib.pylab as plt

current_cmap = matplotlib.cm.get_cmap()
current_cmap.set_bad(color='red')

# Global annualization factor
ANNUALIZATION_FACTOR = 365  # For 24/7 crypto markets


def filter_low_variance_assets(returns, min_variance=1e-8):
    """
    Filter out low-variance assets (e.g., stablecoins) that break correlation.

    Parameters:
    -----------
    returns : pd.DataFrame
        Returns data
    min_variance : float
        Minimum variance threshold (default: 1e-8)

    Returns:
    --------
    list
        List of valid asset names
    """
    variances = returns.var()
    return variances[variances > min_variance].index.tolist()


def portfolio(returns, weights, annualization_factor=ANNUALIZATION_FACTOR):
    """
    Calculate portfolio return, volatility, and Sharpe ratio.

    CRITICAL: Validates input alignment and data integrity.

    Parameters:
    -----------
    returns : pd.DataFrame
        Returns data with columns for each asset
    weights : array-like
        Portfolio weights
    annualization_factor : int
        Factor to annualize returns and volatility

    Returns:
    --------
    np.ndarray
        [annualized_return, annualized_volatility, sharpe_ratio]

    Raises:
    -------
    ValueError
        If weights don't match returns columns or data is invalid
    """
    weights = np.array(weights)

    # Validate dimensions
    n_assets = len(returns.columns)
    if len(weights) != n_assets:
        raise ValueError(
            f"CRITICAL: {len(weights)} weights but returns has {n_assets} columns"
        )

    # Validate no nulls
    if returns.isnull().any().any():
        raise ValueError("CRITICAL: NULL values in returns")

    # Calculate statistics
    rets = returns.mean() * annualization_factor
    covs = returns.cov() * annualization_factor

    # Validate covariance matrix
    if covs.isnull().any().any():
        raise ValueError("CRITICAL: NULL values in covariance matrix")

    # Convert to numpy for matrix operations
    rets_array = rets.values
    covs_array = covs.values

    # Calculate portfolio metrics
    P_ret = np.sum(rets_array * weights)
    P_vol = np.sqrt(np.dot(weights.T, np.dot(covs_array, weights)))

    # Validate results
    if not np.isfinite(P_ret):
        raise ValueError(f"CRITICAL: Non-finite portfolio return: {P_ret}")
    if not np.isfinite(P_vol):
        raise ValueError(f"CRITICAL: Non-finite portfolio volatility: {P_vol}")

    P_sharpe = P_ret / P_vol if P_vol > 0 else 0.0

    return np.array([P_ret, P_vol, P_sharpe])

def sharpe(R):
    r = np.diff(R)
    sr = r.mean()/r.std() * np.sqrt(ANNUALIZATION_FACTOR)
    return sr


def _compute_stats(result, benchmark):
    result_array = np.asarray(result, dtype=float)
    benchmark_array = np.asarray(benchmark, dtype=float)

    cumulative_returns = np.cumprod(1 + result_array) - 1
    sharpe_ratio = sharpe(cumulative_returns)
    returns = np.mean(result_array)
    volatility = np.std(result_array)

    x = sm.add_constant(benchmark_array)
    model = regression.linear_model.OLS(result_array, x).fit()
    alpha, beta = model.params[0], model.params[1]

    return np.round([returns, volatility, sharpe_ratio, alpha, beta], 4).tolist()


HEADER_COLUMNS = ['Strategy', 'Return', 'Volatility', 'Sharpe', 'Alpha', 'Beta']

def print_stats(results, benchmark, include_header=True, return_data=False):
    """Compute and display performance statistics."""

    def _is_collection(obj):
        return isinstance(obj, dict) or (isinstance(obj, (list, tuple)) and obj and
                                       all(isinstance(item, (list, tuple)) and len(item) == 2 for item in obj))

    if not _is_collection(results):
        return _compute_stats(results, benchmark)

    items = results.items() if isinstance(results, dict) else results
    stats_rows = [(name, _compute_stats(series, benchmark)) for name, series in items]

    max_name_length = max(len(name) for name, _ in stats_rows) if stats_rows else 10
    strategy_width = max(max_name_length, len(HEADER_COLUMNS[0]))

    lines = []
    if include_header:
        header = f"{HEADER_COLUMNS[0]:<{strategy_width}}  " + '  '.join(f"{col:>10}" for col in HEADER_COLUMNS[1:])
        lines.extend([header, '-' * len(header)])

    for name, stats in stats_rows:
        formatted_stats = '  '.join(f"{value:>10.4f}" for value in stats)
        lines.append(f"{name:<{strategy_width}}  {formatted_stats}")

    print('\n'.join(lines))

    return {name: stats for name, stats in stats_rows} if return_data else None

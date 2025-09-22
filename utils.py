import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels import regression

import matplotlib
import os 

import matplotlib.pylab as plt

current_cmap = matplotlib.cm.get_cmap()
current_cmap.set_bad(color='red')

# plot_results function has been merged into plot_strategy_analysis in the notebook


def portfolio(returns, weights):
    weights = np.array(weights)
    rets = returns.mean() * 252
    covs = returns.cov() * 252
    P_ret = np.sum(rets * weights)
    P_vol = np.sqrt(np.dot(weights.T, np.dot(covs, weights)))
    P_sharpe = P_ret / P_vol
    return np.array([P_ret, P_vol, P_sharpe])

def sharpe(R):
    r = np.diff(R)
    sr = r.mean()/r.std() * np.sqrt(252)
    return sr


def _compute_stats(result, benchmark):
    result_array = np.asarray(result, dtype=float)
    benchmark_array = np.asarray(benchmark, dtype=float)

    sharpe_ratio = sharpe(np.array(result_array).cumsum())
    returns = np.mean(result_array)
    volatility = np.std(result_array)

    x = sm.add_constant(benchmark_array)
    model = regression.linear_model.OLS(result_array, x).fit()
    alpha = model.params[0]
    beta = model.params[1]

    return np.round(np.array([returns, volatility, sharpe_ratio, alpha, beta]), 4).tolist()


HEADER_COLUMNS = ['Strategy', 'Return', 'Volatility', 'Sharpe', 'Alpha', 'Beta']

def print_stats(results, benchmark, include_header=True, return_data=False):
    """Compute and display performance statistics.

    When ``results`` is a mapping or an iterable of ``(name, series)`` pairs, this
    function prints a formatted table of metrics for each strategy. Otherwise it
    returns the rounded statistics list for the single ``results`` series to maintain
    backward compatibility.
    """

    def _is_collection(obj):
        if isinstance(obj, dict):
            return True
        if isinstance(obj, (list, tuple)) and obj:
            return all(isinstance(item, (list, tuple)) and len(item) == 2 for item in obj)
        return False

    if not _is_collection(results):
        return _compute_stats(results, benchmark)

    items = results.items() if isinstance(results, dict) else results
    stats_rows = [(name, _compute_stats(series, benchmark)) for name, series in items]

    # Calculate maximum strategy name length for proper alignment
    max_name_length = max(len(name) for name, _ in stats_rows) if stats_rows else 10
    strategy_width = max(max_name_length, len(HEADER_COLUMNS[0]))

    header = f"{HEADER_COLUMNS[0]:<{strategy_width}}" + '  ' + '  '.join(
        f"{col:>10}" for col in HEADER_COLUMNS[1:]
    )
    lines = []
    if include_header:
        lines.append(header)
        lines.append('-' * len(header))

    for name, stats in stats_rows:
        formatted_stats = '  '.join(f"{value:>10.4f}" for value in stats)
        lines.append(f"{name:<{strategy_width}}  {formatted_stats}")

    table_text = '\n'.join(lines)
    print(table_text)

    if return_data:
        return {name: stats for name, stats in stats_rows}
    return None

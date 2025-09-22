import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels import regression

import matplotlib
import os 

import matplotlib.pylab as plt

current_cmap = matplotlib.cm.get_cmap()
current_cmap.set_bad(color='red')

def plot_results(
    benchmark_series,
    target_series,
    target_balances,
    n_assets,
    columns,
    name2plot='',
    path2save='./',
    base_name_series='series',
    benchmark_label='Benchmark',
):
    N = len(np.array([item for sublist in benchmark_series for item in sublist]).cumsum())

    if not os.path.exists(path2save):
        os.makedirs(path2save)

    if not target_balances:
        return

    for i in range(0, len(target_balances)):
        current_range = np.arange(0, N)
        current_ts = np.zeros(N)
        current_ts2 = np.zeros(N)

        ts_benchmark = np.array([item for sublist in benchmark_series[: i + 1] for item in sublist]).cumsum()
        ts_target = np.array([item for sublist in target_series[: i + 1] for item in sublist]).cumsum()

        t = len(ts_benchmark)
        current_ts[:t] = ts_benchmark
        current_ts2[:t] = ts_target

        current_ts[current_ts == 0] = ts_benchmark[-1]
        current_ts2[current_ts2 == 0] = ts_target[-1]

        fig = plt.figure(figsize=(12, 10))

        ax_weights = fig.add_subplot(2, 1, 1)
        ax_weights.bar(np.arange(n_assets), target_balances[i], color='grey')
        ax_weights.set_title(f"{name2plot if name2plot else 'Target portfolio'} Allocation")
        ax_weights.set_xlabel('Asset')
        ax_weights.set_ylabel('Portfolio Weight')
        ax_weights.set_xticks(np.arange(n_assets))
        ax_weights.set_xticklabels(list(columns), rotation='vertical')

        ax_returns = fig.add_subplot(2, 1, 2)
        plt.colormaps = current_cmap
        ax_returns.plot(current_range[:t], current_ts[:t], color='black', label=benchmark_label)
        ax_returns.plot(current_range[:t], current_ts2[:t], color='red', label=name2plot if name2plot else 'Target portfolio')
        ax_returns.plot(current_range[t:], current_ts[t:], ls='--', lw=0.1, color='black')
        ax_returns.set_title('Cumulative Returns vs Benchmark')
        ax_returns.set_xlabel('Time Step')
        ax_returns.set_ylabel('Cumulative Return')
        ax_returns.set_autoscale_on(False)
        ax_returns.set_ylim([-1, 1])
        ax_returns.legend()
        ax_returns.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(path2save, f"{base_name_series}{i}.jpg"))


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

    header = '  '.join(
        f"{col:>10}" if idx else f"{col:<10}"
        for idx, col in enumerate(HEADER_COLUMNS)
    )
    lines = []
    if include_header:
        lines.append(header)
        lines.append('-' * len(header))

    for name, stats in stats_rows:
        formatted_stats = '  '.join(f"{value:>10.4f}" for value in stats)
        lines.append(f"{name:<10}  {formatted_stats}")

    table_text = '\n'.join(lines)
    print(table_text)

    if return_data:
        return {name: stats for name, stats in stats_rows}
    return None

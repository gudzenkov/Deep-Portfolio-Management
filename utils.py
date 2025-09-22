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
    window_hold=90,
):
    from matplotlib.colors import ListedColormap

    if not os.path.exists(path2save):
        os.makedirs(path2save)

    if not target_balances:
        return

    # Prepare data for combined plotting
    n_periods = len(target_balances)

    # Create allocation matrix for heatmap
    allocation_matrix = np.array(target_balances).T  # Shape: (n_assets, n_periods)

    # Calculate cumulative returns for all periods
    benchmark_cumsum = []
    target_cumsum = []

    for i in range(n_periods):
        ts_benchmark = np.array([item for sublist in benchmark_series[: i + 1] for item in sublist]).cumsum()
        ts_target = np.array([item for sublist in target_series[: i + 1] for item in sublist]).cumsum()
        benchmark_cumsum.append(ts_benchmark[-1] if len(ts_benchmark) > 0 else 0)
        target_cumsum.append(ts_target[-1] if len(ts_target) > 0 else 0)

    # Create time steps for x-axis
    time_steps = np.arange(n_periods) * window_hold

    fig = plt.figure(figsize=(7.5, 5))

    # Top plot: Allocation heatmap
    ax_allocation = fig.add_subplot(2, 1, 1)

    # Create colormap
    cmap = plt.cm.viridis
    im = ax_allocation.imshow(allocation_matrix, cmap=cmap, aspect='auto', interpolation='nearest')

    # Set labels and ticks
    ax_allocation.set_xlabel('Time Step')
    ax_allocation.set_ylabel('Assets')
    ax_allocation.set_title(f"{name2plot if name2plot else 'Target portfolio'} Allocation Over Time")

    # Set x-axis ticks to show time steps
    ax_allocation.set_xticks(range(n_periods))
    ax_allocation.set_xticklabels([f"{step}" for step in time_steps])

    # Set y-axis ticks to show asset names
    ax_allocation.set_yticks(range(n_assets))
    ax_allocation.set_yticklabels(list(columns))

    # Add colorbar positioned to the right to maintain alignment
    cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Portfolio Weight')

    # Bottom plot: Cumulative returns
    ax_returns = fig.add_subplot(2, 1, 2)

    ax_returns.plot(range(n_periods), benchmark_cumsum, color='black', label=benchmark_label, linewidth=2, marker='o')
    ax_returns.plot(range(n_periods), target_cumsum, color='red', label=name2plot if name2plot else 'Target portfolio', linewidth=2, marker='s')

    ax_returns.set_title('Cumulative Returns vs Benchmark')
    ax_returns.set_xlabel('Time Step')
    ax_returns.set_ylabel('Cumulative Return')
    ax_returns.legend()
    ax_returns.grid(alpha=0.3)

    # Align x-axis limits and ticks for both plots
    ax_returns.set_xlim(-0.5, n_periods - 0.5)  # Match heatmap index-based limits
    ax_returns.set_xticks(range(n_periods))
    ax_returns.set_xticklabels([f"{step}" for step in time_steps])

    fig.tight_layout()
    fig.savefig(os.path.join(path2save, f"{base_name_series}_combined.jpg"))

    # Generate individual images for each time period for GIF creation
    for period_idx in range(n_periods):
        fig_individual = plt.figure(figsize=(7.5, 5))

        # Top plot: Allocation heatmap (up to current period)
        ax_allocation = fig_individual.add_subplot(2, 1, 1)

        # Show allocation only up to current period
        current_allocation = allocation_matrix[:, :period_idx+1]

        im = ax_allocation.imshow(current_allocation, cmap=cmap, aspect='auto', interpolation='nearest')

        ax_allocation.set_xlabel('Time Step')
        ax_allocation.set_ylabel('Assets')
        ax_allocation.set_title(f"{name2plot if name2plot else 'Target portfolio'} Allocation (Period {period_idx+1})")

        # Set x-axis ticks to show time steps up to current period
        period_time_steps = time_steps[:period_idx+1]
        ax_allocation.set_xticks(range(period_idx+1))
        ax_allocation.set_xticklabels([f"{step}" for step in period_time_steps])

        # Set y-axis ticks to show asset names
        ax_allocation.set_yticks(range(n_assets))
        ax_allocation.set_yticklabels(list(columns))

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label('Portfolio Weight')

        # Bottom plot: Cumulative returns (up to current period)
        ax_returns = fig_individual.add_subplot(2, 1, 2)

        current_periods = range(period_idx+1)
        current_benchmark = benchmark_cumsum[:period_idx+1]
        current_target = target_cumsum[:period_idx+1]

        ax_returns.plot(current_periods, current_benchmark, color='black',
                       label=benchmark_label, linewidth=2, marker='o')
        ax_returns.plot(current_periods, current_target, color='red',
                       label=name2plot if name2plot else 'Target portfolio', linewidth=2, marker='s')

        ax_returns.set_title('Cumulative Returns vs Benchmark')
        ax_returns.set_xlabel('Time Step')
        ax_returns.set_ylabel('Cumulative Return')
        ax_returns.legend()
        ax_returns.grid(alpha=0.3)

        # Set consistent axis limits and ticks
        ax_returns.set_xlim(-0.5, period_idx + 0.5)
        ax_returns.set_xticks(current_periods)
        ax_returns.set_xticklabels([f"{step}" for step in period_time_steps])

        fig_individual.tight_layout()
        fig_individual.savefig(os.path.join(path2save, f"{base_name_series}{period_idx}.jpg"))
        plt.close(fig_individual)  # Close to free memory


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

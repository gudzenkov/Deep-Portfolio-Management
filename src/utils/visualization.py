"""
Portfolio visualization utilities for strategy analysis and comparison.

This module provides functions for visualizing portfolio strategy performance,
including cumulative return comparisons and allocation heatmaps.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import ListedColormap
import imageio.v2 as imageio
import glob
from PIL import Image


# Set matplotlib configuration
current_cmap = matplotlib.cm.get_cmap()
current_cmap.set_bad(color='red')


def plot_strategy_analysis(strategy_key, benchmark_key, results_by_strategy,
                         strategy_labels, cumulative_returns, asset_names,
                         WINDOW_HOLD):
    """
    Shows BOTH cumulative comparison AND allocation heatmap as main display.
    Also generates time-series images for GIF creation.
    Order: cumulative comparison (top), allocation heatmap (bottom).

    Parameters:
    -----------
    strategy_key : str
        Key identifying the strategy to analyze
    benchmark_key : str
        Key identifying the benchmark strategy for comparison
    results_by_strategy : dict
        Dictionary containing strategy results with keys: returns, actions, image_dir, label
    strategy_labels : dict
        Dictionary mapping strategy keys to display labels
    cumulative_returns : dict
        Dictionary containing cumulative returns for each strategy
    asset_names : list
        List of asset names for labeling
    WINDOW_HOLD : int
        Window size for holding period
    """
    strategy_data = results_by_strategy[strategy_key]

    # Skip if no actions (like BTC baseline)
    if not strategy_data['actions']:
        return

    # Get image directory for saving
    image_dir = strategy_data['image_dir']
    if not image_dir:
        return

    path2save = f'./images/{image_dir}/'
    if not os.path.exists(path2save):
        os.makedirs(path2save)

    # Calculate data for visualization
    benchmark_series = results_by_strategy[benchmark_key]['returns']
    target_series = strategy_data['returns']
    target_balances = strategy_data['actions']

    n_periods = len(target_balances)
    n_assets = len(asset_names)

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
    time_steps = np.arange(n_periods) * WINDOW_HOLD

    # MAIN DISPLAY: BOTH cumulative comparison AND allocation heatmap
    fig = plt.figure(figsize=(7.5, 5))

    # TOP PLOT: Cumulative comparison
    ax_returns = fig.add_subplot(2, 1, 1)

    # Calculate alignment with global cumulative returns
    benchmark_data = cumulative_returns[benchmark_key]
    strategy_data_global = cumulative_returns[strategy_key]
    period_indices = np.arange(0, len(benchmark_data), WINDOW_HOLD)[:n_periods]

    ax_returns.plot(
        time_steps,
        benchmark_data[period_indices],
        label=strategy_labels[benchmark_key],
        linestyle='--',
        linewidth=2.0,
        color='black',
        marker='o'
    )
    ax_returns.plot(
        time_steps,
        strategy_data_global[period_indices],
        label=strategy_labels[strategy_key],
        linewidth=1.8,
        marker='s'
    )
    ax_returns.set_title(f"Cumulative Return Comparison: {strategy_labels[strategy_key]}")
    ax_returns.set_xlabel('Time Step')
    ax_returns.set_ylabel('Cumulative Return')
    ax_returns.legend()
    ax_returns.grid(alpha=0.3)

    # Align x-axis ticks and limits
    ax_returns.set_xticks(range(0, time_steps[-1] + WINDOW_HOLD, WINDOW_HOLD))
    ax_returns.set_xticklabels([f"{step}" for step in range(0, time_steps[-1] + WINDOW_HOLD, WINDOW_HOLD)])
    ax_returns.set_xlim(-WINDOW_HOLD//2, time_steps[-1] + WINDOW_HOLD//2)

    # BOTTOM PLOT: Allocation heatmap
    ax_allocation = fig.add_subplot(2, 1, 2)

    # Create colormap
    cmap = plt.cm.viridis
    im = ax_allocation.imshow(allocation_matrix, cmap=cmap, aspect='auto', interpolation='nearest')

    # Set labels and ticks
    ax_allocation.set_xlabel('Time Step')
    ax_allocation.set_ylabel('Assets')
    ax_allocation.set_title(f"{strategy_labels[strategy_key]} Portfolio Allocation Over Time")

    # Set x-axis ticks to show time steps
    ax_allocation.set_xticks(range(n_periods))
    ax_allocation.set_xticklabels([f"{step}" for step in time_steps])

    # Set y-axis ticks to show asset names
    ax_allocation.set_yticks(range(n_assets))
    ax_allocation.set_yticklabels(list(asset_names))

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Portfolio Weight')

    fig.tight_layout()
    plt.show()

    # Generate individual images for each time period for GIF creation
    # Order: cumulative comparison (top), allocation heatmap (bottom)
    base_name_series = 'series'

    for period_idx in range(n_periods):
        fig_individual = plt.figure(figsize=(7.5, 5))

        # TOP PLOT: Cumulative returns (up to current period)
        ax_returns = fig_individual.add_subplot(2, 1, 1)

        current_periods = range(period_idx+1)
        current_benchmark = benchmark_cumsum[:period_idx+1]
        current_target = target_cumsum[:period_idx+1]
        period_time_steps = time_steps[:period_idx+1]

        ax_returns.plot(current_periods, current_benchmark, color='black',
                       label=strategy_labels[benchmark_key], linewidth=2, marker='o')
        ax_returns.plot(current_periods, current_target, color='red',
                       label=strategy_labels[strategy_key], linewidth=2, marker='s')

        ax_returns.set_title(f'Cumulative Returns vs Benchmark (Period {period_idx+1})')
        ax_returns.set_xlabel('Time Step')
        ax_returns.set_ylabel('Cumulative Return')
        ax_returns.legend()
        ax_returns.grid(alpha=0.3)

        # Set consistent axis limits and ticks
        ax_returns.set_xlim(-0.5, period_idx + 0.5)
        ax_returns.set_xticks(current_periods)
        ax_returns.set_xticklabels([f"{step}" for step in period_time_steps])

        # BOTTOM PLOT: Allocation heatmap (up to current period)
        ax_allocation = fig_individual.add_subplot(2, 1, 2)

        # Show allocation only up to current period
        current_allocation = allocation_matrix[:, :period_idx+1]

        im = ax_allocation.imshow(current_allocation, cmap=cmap, aspect='auto', interpolation='nearest')

        ax_allocation.set_xlabel('Time Step')
        ax_allocation.set_ylabel('Assets')
        ax_allocation.set_title(f"{strategy_labels[strategy_key]} Portfolio Allocation")

        # Set x-axis ticks to show time steps up to current period
        ax_allocation.set_xticks(range(period_idx+1))
        ax_allocation.set_xticklabels([f"{step}" for step in period_time_steps])

        # Set y-axis ticks to show asset names
        ax_allocation.set_yticks(range(n_assets))
        ax_allocation.set_yticklabels(list(asset_names))

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label('Portfolio Weight')

        fig_individual.tight_layout()
        fig_individual.savefig(os.path.join(path2save, f"{base_name_series}{period_idx}.jpg"))
        plt.close(fig_individual)  # Close to free memory

    print(f"Generated combined plot and {n_periods} time-series images for {strategy_labels[strategy_key]}")


def plot_cumulative_comparison(strategy_key, benchmark_key, results_by_strategy,
                             strategy_labels, cumulative_returns, WINDOW_HOLD):
    """
    Plot cumulative return comparison between a strategy and benchmark.

    Parameters:
    -----------
    strategy_key : str
        Key identifying the strategy to compare
    benchmark_key : str
        Key identifying the benchmark strategy
    results_by_strategy : dict
        Dictionary containing strategy results
    strategy_labels : dict
        Dictionary mapping strategy keys to display labels
    cumulative_returns : dict
        Dictionary containing cumulative returns for each strategy
    WINDOW_HOLD : int
        Window size for holding period
    """
    data = results_by_strategy[strategy_key]
    n_periods = len(data['returns'])
    if n_periods == 0:
        print(f'No data available for {strategy_key}')
        return

    time_steps = np.arange(n_periods) * WINDOW_HOLD

    benchmark_data = cumulative_returns[benchmark_key]
    strategy_data = cumulative_returns[strategy_key]

    period_indices = np.arange(0, len(benchmark_data), WINDOW_HOLD)[:n_periods]

    plt.figure(figsize=(7.5, 2.5))
    plt.plot(
        time_steps,
        benchmark_data[period_indices],
        label=strategy_labels[benchmark_key],
        linestyle='--',
        linewidth=2.0,
        color='black',
        marker='o',
    )
    plt.plot(
        time_steps,
        strategy_data[period_indices],
        label=strategy_labels[strategy_key],
        linewidth=1.8,
        marker='s',
    )
    plt.title(f"Cumulative Return Comparison: {strategy_labels[strategy_key]}")
    plt.xlabel('Time Step')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.xticks(
        range(0, time_steps[-1] + WINDOW_HOLD, WINDOW_HOLD),
        [f"{step}" for step in range(0, time_steps[-1] + WINDOW_HOLD, WINDOW_HOLD)],
    )
    plt.xlim(-WINDOW_HOLD // 2, time_steps[-1] + WINDOW_HOLD // 2)

    plt.show()


def plot_results(benchmark_returns, strategy_returns, strategy_actions, n_assets,
                columns, name2plot, path2save, base_name_series='series',
                benchmark_label='Benchmark', window_hold=30):
    """
    Generate time-series plots and allocation heatmaps for strategy analysis.

    This function creates individual time-series images showing cumulative returns
    comparison and portfolio allocation evolution over time.

    Parameters:
    -----------
    benchmark_returns : list
        List of benchmark return periods
    strategy_returns : list
        List of strategy return periods
    strategy_actions : list
        List of portfolio allocation weights for each period
    n_assets : int
        Number of assets in the portfolio
    columns : list
        Asset names for labeling
    name2plot : str
        Strategy name for plot titles
    path2save : str
        Directory path to save generated images
    base_name_series : str, optional
        Base filename for series images (default: 'series')
    benchmark_label : str, optional
        Label for benchmark in plots (default: 'Benchmark')
    window_hold : int, optional
        Window size for holding period (default: 30)
    """
    if not os.path.exists(path2save):
        os.makedirs(path2save)

    n_periods = len(strategy_actions)
    if n_periods == 0:
        print(f"No data available for {name2plot}")
        return

    # Create allocation matrix for heatmap
    allocation_matrix = np.array(strategy_actions).T  # Shape: (n_assets, n_periods)

    # Calculate cumulative returns for all periods
    benchmark_cumsum = []
    strategy_cumsum = []

    for i in range(n_periods):
        ts_benchmark = np.array([item for sublist in benchmark_returns[: i + 1] for item in sublist]).cumsum()
        ts_strategy = np.array([item for sublist in strategy_returns[: i + 1] for item in sublist]).cumsum()
        benchmark_cumsum.append(ts_benchmark[-1] if len(ts_benchmark) > 0 else 0)
        strategy_cumsum.append(ts_strategy[-1] if len(ts_strategy) > 0 else 0)

    # Create time steps for x-axis
    time_steps = np.arange(n_periods) * window_hold

    # Generate individual images for each time period
    for period_idx in range(n_periods):
        fig = plt.figure(figsize=(7.5, 5))

        # TOP PLOT: Cumulative returns (up to current period)
        ax_returns = fig.add_subplot(2, 1, 1)

        current_periods = range(period_idx + 1)
        current_benchmark = benchmark_cumsum[:period_idx + 1]
        current_strategy = strategy_cumsum[:period_idx + 1]
        period_time_steps = time_steps[:period_idx + 1]

        ax_returns.plot(current_periods, current_benchmark, color='black',
                       label=benchmark_label, linewidth=2, marker='o')
        ax_returns.plot(current_periods, current_strategy, color='red',
                       label=name2plot, linewidth=2, marker='s')

        ax_returns.set_title(f'Cumulative Returns vs Benchmark (Period {period_idx + 1})')
        ax_returns.set_xlabel('Time Step')
        ax_returns.set_ylabel('Cumulative Return')
        ax_returns.legend()
        ax_returns.grid(alpha=0.3)

        # Set consistent axis limits and ticks
        ax_returns.set_xlim(-0.5, period_idx + 0.5)
        ax_returns.set_xticks(current_periods)
        ax_returns.set_xticklabels([f"{step}" for step in period_time_steps])

        # BOTTOM PLOT: Allocation heatmap (up to current period)
        ax_allocation = fig.add_subplot(2, 1, 2)

        # Show allocation only up to current period
        current_allocation = allocation_matrix[:, :period_idx + 1]

        cmap = plt.cm.viridis
        im = ax_allocation.imshow(current_allocation, cmap=cmap, aspect='auto', interpolation='nearest')

        ax_allocation.set_xlabel('Time Step')
        ax_allocation.set_ylabel('Assets')
        ax_allocation.set_title(f"{name2plot} Portfolio Allocation")

        # Set x-axis ticks to show time steps up to current period
        ax_allocation.set_xticks(range(period_idx + 1))
        ax_allocation.set_xticklabels([f"{step}" for step in period_time_steps])

        # Set y-axis ticks to show asset names
        ax_allocation.set_yticks(range(min(n_assets, len(columns))))
        ax_allocation.set_yticklabels(list(columns)[:min(n_assets, len(columns))])

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label('Portfolio Weight')

        fig.tight_layout()
        fig.savefig(os.path.join(path2save, f"{base_name_series}{period_idx}.jpg"))
        plt.close(fig)  # Close to free memory

    # Generate combined plot showing final state
    fig = plt.figure(figsize=(7.5, 5))

    # TOP PLOT: Final cumulative comparison
    ax_returns = fig.add_subplot(2, 1, 1)

    all_periods = range(n_periods)

    ax_returns.plot(all_periods, benchmark_cumsum, color='black',
                   label=benchmark_label, linewidth=2, marker='o')
    ax_returns.plot(all_periods, strategy_cumsum, color='red',
                   label=name2plot, linewidth=2, marker='s')

    ax_returns.set_title(f'Cumulative Returns vs Benchmark: {name2plot}')
    ax_returns.set_xlabel('Time Step')
    ax_returns.set_ylabel('Cumulative Return')
    ax_returns.legend()
    ax_returns.grid(alpha=0.3)

    ax_returns.set_xticks(all_periods)
    ax_returns.set_xticklabels([f"{step}" for step in time_steps])

    # BOTTOM PLOT: Full allocation heatmap
    ax_allocation = fig.add_subplot(2, 1, 2)

    im = ax_allocation.imshow(allocation_matrix, cmap=plt.cm.viridis, aspect='auto', interpolation='nearest')

    ax_allocation.set_xlabel('Time Step')
    ax_allocation.set_ylabel('Assets')
    ax_allocation.set_title(f"{name2plot} Portfolio Allocation Over Time")

    ax_allocation.set_xticks(range(n_periods))
    ax_allocation.set_xticklabels([f"{step}" for step in time_steps])

    ax_allocation.set_yticks(range(min(n_assets, len(columns))))
    ax_allocation.set_yticklabels(list(columns)[:min(n_assets, len(columns))])

    cbar = plt.colorbar(im, ax=ax_allocation, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Portfolio Weight')

    fig.tight_layout()
    fig.savefig(os.path.join(path2save, f"{base_name_series}_combined.jpg"))
    plt.close(fig)

    print(f"Generated {n_periods} time-series images and combined plot for {name2plot}")


def create_strategy_gif(strategy_name, image_dir, output_path=None, duration=0.8):
    """
    Create an animated GIF from strategy time-series images.

    Parameters:
    -----------
    strategy_name : str
        Name of the strategy for display
    image_dir : str
        Directory containing the series images
    output_path : str, optional
        Output path for the GIF (default: auto-generated)
    duration : float, optional
        Duration between frames in seconds (default: 0.8)

    Returns:
    --------
    str or None
        Path to created GIF file, or None if creation failed
    """
    if output_path is None:
        output_path = f'{image_dir}_animation.gif'

    # Get all series images, excluding the combined image
    pattern = f'{image_dir}/series[0-9]*.jpg'
    filenames = glob.glob(pattern)

    if not filenames:
        print(f"No series images found for {strategy_name}")
        return None

    # Sort numerically by the number in the filename
    filenames.sort(key=lambda x: int(os.path.basename(x).replace('series', '').replace('.jpg', '')))

    # Load images and ensure they all have the same size
    images = []
    target_size = None

    for filename in filenames:
        img = imageio.imread(filename)

        # Set target size from first image
        if target_size is None:
            target_size = img.shape[:2]  # height, width

        # Resize if needed to ensure consistent dimensions
        if img.shape[:2] != target_size:
            # Convert to PIL Image for resizing
            pil_img = Image.fromarray(img)
            pil_img = pil_img.resize((target_size[1], target_size[0]), Image.Resampling.LANCZOS)
            img = np.array(pil_img)

        images.append(img)

    if images:  # Only create GIF if we have images
        imageio.mimsave(output_path, images, duration=duration, loop=0)
        print(f"Saved: {output_path} ({len(images)} frames)")
        return output_path
    else:
        print(f"No valid images found for {strategy_name}")
        return None


def create_all_strategy_gifs(results_by_strategy, strategy_labels,
                           base_image_dir='./images', duration=0.8):
    """
    Create animated GIFs for all strategies that have image directories.

    Parameters:
    -----------
    results_by_strategy : dict
        Dictionary containing strategy results with image_dir keys
    strategy_labels : dict
        Dictionary mapping strategy keys to display labels
    base_image_dir : str, optional
        Base directory for images (default: './images')
    duration : float, optional
        Duration between frames in seconds (default: 0.8)

    Returns:
    --------
    dict
        Dictionary mapping strategy names to GIF file paths
    """
    created_gifs = {}

    for strategy_name, strategy_data in results_by_strategy.items():
        if strategy_data.get('image_dir'):
            image_dir = strategy_data['image_dir']
            strategy_label = strategy_labels.get(strategy_name, strategy_name)

            print(f"Creating GIF for {strategy_label}...")

            full_image_dir = f'{base_image_dir}/{image_dir}'
            output_path = f'{base_image_dir}/{image_dir}_animation.gif'

            gif_path = create_strategy_gif(strategy_label, full_image_dir, output_path, duration)
            if gif_path:
                created_gifs[strategy_name] = gif_path

    print("GIF generation complete!")
    return created_gifs


def create_gif_from_images(image_dir, name, output_path=None, duration=0.5):
    """
    Create a GIF from a series of images in a directory.

    This is a utility function for creating GIFs from series images,
    commonly used for portfolio allocation animations.

    Parameters:
    -----------
    image_dir : str
        Directory containing the series images
    name : str
        Strategy name for the GIF
    output_path : str, optional
        Output path for the GIF file
    duration : float, optional
        Duration between frames in seconds (default: 0.5)

    Returns:
    --------
    str or None
        Path to created GIF file, or None if creation failed
    """
    if output_path is None:
        output_path = f'{image_dir}/{name}_gif.gif'

    # Get all series images
    filenames = glob.glob(f'{image_dir}/series*.jpg')

    if not filenames:
        print(f"No series images found in {image_dir}")
        return None

    # Sort by modification time or by filename number
    try:
        filenames.sort(key=lambda x: int(os.path.basename(x).replace('series', '').replace('.jpg', '')))
    except ValueError:
        filenames.sort(key=lambda x: os.path.getmtime(x))

    # Load images
    images = []
    for filename in filenames:
        images.append(imageio.imread(filename))

    # Create GIF
    if images:
        imageio.mimsave(output_path, images, duration=duration)
        print(f"Created GIF: {output_path} with {len(images)} frames")
        return output_path
    else:
        print(f"No valid images found for {name}")
        return None
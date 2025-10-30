import numpy as np
import polars as pl
import os

from ..utils.utils import portfolio


class CryptoEnvironment:

    def __init__(self, assets=None, n_assets=None, prices='./data/crypto_portfolio.csv', capital=1e6, max_days=None, top_n_days=30, exclude_stablecoins=True, use_log_returns=False):
        # assets: list of asset names to select
        # n_assets: number of top assets to select (used only if assets is None)
        # top_n_days: number of days to use for selecting top assets (default: 30)
        # exclude_stablecoins: whether to exclude stablecoins like USDT from optimization (default: True)
        # use_log_returns: whether to convert returns to log scale for covariance estimation (default: False)
        #   WARNING: Log returns can cause extreme optimizer weights when applied to multi-asset portfolios.
        #   Only enable for experimentation. Recommended: False (use simple returns).
        self.selected_assets = assets
        self.n_assets = n_assets
        self.top_n_days = top_n_days
        self.exclude_stablecoins = exclude_stablecoins
        self.use_log_returns = use_log_returns

        # Convert relative path to absolute path based on project root
        if not os.path.isabs(prices):
            # Go up from src/environments/ to project root
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.join(current_dir, '..', '..')
            self.prices = os.path.join(project_root, prices)
        else:
            self.prices = prices
        self.capital = capital
        self.max_days = max_days
        self.data = self.load_data()

    def load_data(self):
        """
        Load price data.

        CRITICAL: NO try/except blocks - explicit error handling only.
        """
        # Read CSV with proper float inference
        data = pl.read_csv(self.prices, infer_schema_length=10000)

        # Remove date column if present (case-insensitive)
        if 'Date' in data.columns:
            data = data.drop('Date')
        elif 'date' in data.columns:
            data = data.drop('date')
        elif 'DATE' in data.columns:
            data = data.drop('DATE')

        # Ensure all columns are numeric
        for col in data.columns:
            if data[col].dtype != pl.Float64 and data[col].dtype != pl.Float32:
                data = data.with_columns(pl.col(col).cast(pl.Float64, strict=False))

        # Remove USDT (stablecoin) from crypto portfolio optimization if configured
        if self.exclude_stablecoins and 'USDT' in data.columns:
            data = data.drop('USDT')
            print("Removed USDT from portfolio (stablecoin excluded from optimization)")

        # Limit data to max_days if specified (use latest days, not first days)
        # Do this BEFORE asset selection to ensure proper lookback for asset selection
        if self.max_days is not None and len(data) > self.max_days:
            # Keep extra data for asset selection lookback
            total_needed = self.max_days + self.top_n_days
            if len(data) > total_needed:
                print(f"Using latest {total_needed} days from dataset of {len(data)} days (includes {self.top_n_days} days for asset selection)")
                data = data.slice(-total_needed, total_needed)

        # CRITICAL: Remove assets with ANY null values - NO silent fillna
        # This ensures data integrity for all calculations
        # Check for nulls AFTER trimming to avoid excluding assets with nulls only in old data
        columns_with_nulls = []
        for col in data.columns:
            if data[col].null_count() > 0:
                columns_with_nulls.append(col)

        if columns_with_nulls:
            print(f"CRITICAL: Excluding {len(columns_with_nulls)} assets with null values: {columns_with_nulls}")
            data = data.drop(columns_with_nulls)

        # Filter to selected assets if provided as a list
        if self.selected_assets is not None:
            # Filter to only the selected assets that exist in the data
            available_assets = [asset for asset in self.selected_assets if asset in data.columns]
            if available_assets:
                data = data.select(available_assets)
                print(f"Using {len(available_assets)} selected assets: {available_assets}")
            else:
                print(f"Warning: None of the selected assets found in data")
        # Otherwise filter to top N_ASSETS based on returns in lookback period before backtest
        elif self.n_assets is not None and self.n_assets < len(data.columns):
            # Select assets based on the lookback period just before the backtest window
            data = self._filter_top_assets_with_lookback(data, self.n_assets)

        # Now slice to just the backtest period (remove the lookback data)
        if self.max_days is not None and len(data) > self.max_days:
            print(f"Trimming to final {self.max_days} days for backtesting")
            data = data.slice(-self.max_days, self.max_days)

        return data

    def _filter_top_assets(self, data, n_assets):
        """Filter to top N assets based on total returns in the first top_n_days periods"""
        # Use configurable window for asset selection
        window = min(self.top_n_days, len(data))  # Don't exceed available data

        # Calculate returns over the first window periods
        first_period = data.slice(0, window)

        # Calculate returns: (last - first) / first for each column
        returns = (first_period.select(pl.all().last()) - first_period.select(pl.all().first())) / first_period.select(pl.all().first())

        # Create DataFrame with asset names and returns
        returns_df = pl.DataFrame({
            'asset': data.columns,
            'return': returns.row(0)
        })

        # Use top_k to get top N assets by return
        top_assets_df = returns_df.top_k(n_assets, by='return')

        print(f"Selected top {n_assets} assets based on returns in first {window} periods:")
        for i, row in enumerate(top_assets_df.iter_rows(named=True), 1):
            print(f"  {i}. {row['asset']}: {row['return']:.4f} ({row['return']*100:.2f}%)")

        return data.select(top_assets_df['asset'].to_list())

    def _filter_top_assets_with_lookback(self, data, n_assets):
        """Filter to top N assets based on returns in the lookback period before backtest window"""
        # Use the first top_n_days as lookback for asset selection
        # This data will be removed after asset selection
        lookback_window = min(self.top_n_days, len(data))

        # Calculate returns over the lookback period
        lookback_period = data.slice(0, lookback_window)

        # Calculate returns: (last - first) / first for each column
        returns = (lookback_period.select(pl.all().last()) - lookback_period.select(pl.all().first())) / lookback_period.select(pl.all().first())

        # Create DataFrame with asset names and returns
        returns_df = pl.DataFrame({
            'asset': data.columns,
            'return': returns.row(0)
        })

        # Use top_k to get top N assets by return
        top_assets_df = returns_df.top_k(n_assets, by='return')

        print(f"Selected top {n_assets} assets based on returns in {lookback_window}-day lookback period before backtest:")
        for i, row in enumerate(top_assets_df.iter_rows(named=True), 1):
            print(f"  {i}. {row['asset']}: {row['return']:.4f} ({row['return']*100:.2f}%)")

        return data.select(top_assets_df['asset'].to_list())

    def preprocess_state(self, state):
        return state

    def get_state(self, t, lookback, is_cov_matrix = True, is_raw_time_series = False):

        assert lookback <= t

        decision_making_state = self.data.slice(t-lookback, lookback)

        # Handle raw time series first
        if is_raw_time_series:
            # Drop columns with any NaN values for raw time series
            decision_making_state = decision_making_state.select(
                pl.col(c) for c in decision_making_state.columns if decision_making_state[c].null_count() == 0
            )
            # Convert to pandas for agent compatibility
            return self.preprocess_state(decision_making_state.to_pandas())

        # For non-raw time series, calculate percentage changes
        # Drop columns that have any NaN values first to avoid empty results
        decision_making_state = decision_making_state.select(
            pl.col(c) for c in decision_making_state.columns if decision_making_state[c].null_count() == 0
        )

        # Calculate pct_change and drop nulls
        decision_making_state = decision_making_state.with_columns(
            pl.col(pl.NUMERIC_DTYPES).pct_change()
        ).slice(1, None)  # Drop first row which will be null after pct_change

        # Convert to log returns if enabled (better for distribution analysis, but use with caution for optimization)
        # WARNING: May cause extreme optimizer weights in multi-asset portfolios
        if self.use_log_returns:
            # Use polars expression instead of map_elements for proper handling
            decision_making_state = decision_making_state.with_columns(
                [(pl.col(c) + 1.0).log().alias(c) for c in decision_making_state.columns]
            )

        if is_cov_matrix:
            # OPTIMIZED: Convert once for cov calculation
            # Polars doesn't have .cov() so we must use pandas here
            x = decision_making_state.to_pandas().cov()
            return x
        else:
            # OPTIMIZED: Convert once for agent compatibility
            # Most agents expect pandas DataFrames currently
            return self.preprocess_state(decision_making_state.to_pandas())

    def get_reward(self, action, action_t, reward_t, alpha = 0.01):
        """
        Calculate reward for given action over time period.

        CRITICAL: Maintains column alignment throughout calculation.
        NO type conversions that lose column information.
        """
        def local_portfolio(returns_pl, weights):
            """Calculate portfolio metrics from Polars DataFrame."""
            weights = np.array(weights)

            # Ensure weights match DataFrame columns
            if len(weights) != len(returns_pl.columns):
                raise ValueError(
                    f"CRITICAL: Weight size {len(weights)} != columns {len(returns_pl.columns)}"
                )

            # Calculate stats using polars - convert only final results
            rets = returns_pl.mean().to_numpy().flatten()

            # OPTIMIZED: Calculate covariance using pandas (required)
            # Polars doesn't have .cov() method, so pandas conversion is necessary
            returns_pd = returns_pl.to_pandas()
            if not (returns_pd.columns.tolist() == returns_pl.columns):
                raise ValueError("CRITICAL: Column order lost in conversion")
            covs = returns_pd.cov().values

            P_ret = np.sum(rets * weights)
            P_vol = np.sqrt(np.dot(weights.T, np.dot(covs, weights)))
            P_sharpe = P_ret / P_vol if P_vol > 0 else 0.0
            return np.array([P_ret, P_vol, P_sharpe])

        data_period = self.data.slice(action_t, reward_t - action_t)
        weights = action

        # Validate data period has rows
        if len(data_period) == 0:
            raise ValueError(f"CRITICAL: Empty data period from {action_t} to {reward_t}")

        # Calculate returns using native polars - preserve columns
        returns_pl = data_period.select([
            pl.col(c).pct_change() for c in data_period.columns
        ]).slice(1, None)  # Drop first null row

        # Validate no nulls after pct_change
        null_count = returns_pl.null_count().sum_horizontal()[0]
        if null_count > 0:
            raise ValueError(f"CRITICAL: {null_count} null values in returns")

        sharpe = local_portfolio(returns_pl, weights)[-1]
        sharpe = np.array([sharpe] * len(self.data.columns))

        # Calculate reward preserving column information
        first_values = data_period.select(pl.all().first()).row(0)
        last_values = data_period.select(pl.all().last()).row(0)

        # Validate alignment
        if len(first_values) != len(weights):
            raise ValueError(
                f"CRITICAL: Data columns {len(first_values)} != weights {len(weights)}"
            )

        rew = np.array([
            (last - first) / first if first != 0 else 0.0
            for last, first in zip(last_values, first_values)
        ])

        # OPTIMIZED: Calculate weighted return using numpy directly (avoid conversion)
        # Use to_numpy() which is faster than to_pandas() when we only need values
        returns_np = returns_pl.to_numpy()

        return np.dot(returns_np, weights), rew



class ETFEnvironment:

    def __init__(self, volumes = './data/volumes.txt',
                       prices = './data/prices.txt',
                       returns = './data/returns.txt',
                       capital = 1e6,
                       n_assets = None,
                       max_days = None,
                       top_n_days = 30,
                       use_log_returns = False):

        # Convert relative paths to absolute paths based on project root
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(current_dir, '..', '..')

        self.volumes = volumes if os.path.isabs(volumes) else os.path.join(project_root, volumes)
        self.prices = prices if os.path.isabs(prices) else os.path.join(project_root, prices)
        self.returns = returns if os.path.isabs(returns) else os.path.join(project_root, returns)
        self.capital = capital
        self.n_assets = n_assets
        self.max_days = max_days
        self.top_n_days = top_n_days
        self.use_log_returns = use_log_returns

        self.data = self.load_data()

    def load_data(self):
        volumes = np.genfromtxt(self.volumes, delimiter=',')[2:, 1:]
        prices = np.genfromtxt(self.prices, delimiter=',')[2:, 1:]
        returns_df = pl.read_csv(self.returns)
        assets = returns_df.columns[1:]  # Skip index column
        returns = returns_df.select(assets).to_numpy()
        data = pl.DataFrame(prices, schema=assets)

        # Limit data to max_days if specified (use latest days, not first days)
        # Do this BEFORE asset selection to ensure proper lookback for asset selection
        if self.max_days is not None and len(data) > self.max_days:
            # Keep extra data for asset selection lookback
            total_needed = self.max_days + self.top_n_days
            if len(data) > total_needed:
                print(f"Using latest {total_needed} days from dataset of {len(data)} days (includes {self.top_n_days} days for asset selection)")
                data = data.slice(-total_needed, total_needed)

        # Filter to top N_ASSETS based on returns in lookback period before backtest
        if self.n_assets is not None and self.n_assets < len(data.columns):
            data = self._filter_top_assets_with_lookback(data, self.n_assets)

        # Now slice to just the backtest period (remove the lookback data)
        if self.max_days is not None and len(data) > self.max_days:
            print(f"Trimming to final {self.max_days} days for backtesting")
            data = data.slice(-self.max_days, self.max_days)

        return data

    def _filter_top_assets(self, data, n_assets):
        """Filter to top N assets based on total returns in the first top_n_days periods"""
        # Use configurable window for asset selection
        window = min(self.top_n_days, len(data))  # Don't exceed available data

        # Calculate returns over the first window periods
        first_period = data.slice(0, window)

        # Calculate returns: (last - first) / first for each column
        returns = (first_period.select(pl.all().last()) - first_period.select(pl.all().first())) / first_period.select(pl.all().first())

        # Create DataFrame with asset names and returns
        returns_df = pl.DataFrame({
            'asset': data.columns,
            'return': returns.row(0)
        })

        # Use top_k to get top N assets by return
        top_assets_df = returns_df.top_k(n_assets, by='return')

        print(f"Selected top {n_assets} assets based on returns in first {window} periods:")
        for i, row in enumerate(top_assets_df.iter_rows(named=True), 1):
            print(f"  {i}. {row['asset']}: {row['return']:.4f} ({row['return']*100:.2f}%)")

        return data.select(top_assets_df['asset'].to_list())

    def _filter_top_assets_with_lookback(self, data, n_assets):
        """Filter to top N assets based on returns in the lookback period before backtest window"""
        # Use the first top_n_days as lookback for asset selection
        # This data will be removed after asset selection
        lookback_window = min(self.top_n_days, len(data))

        # Calculate returns over the lookback period
        lookback_period = data.slice(0, lookback_window)

        # Calculate returns: (last - first) / first for each column
        returns = (lookback_period.select(pl.all().last()) - lookback_period.select(pl.all().first())) / lookback_period.select(pl.all().first())

        # Create DataFrame with asset names and returns
        returns_df = pl.DataFrame({
            'asset': data.columns,
            'return': returns.row(0)
        })

        # Use top_k to get top N assets by return
        top_assets_df = returns_df.top_k(n_assets, by='return')

        print(f"Selected top {n_assets} assets based on returns in {lookback_window}-day lookback period before backtest:")
        for i, row in enumerate(top_assets_df.iter_rows(named=True), 1):
            print(f"  {i}. {row['asset']}: {row['return']:.4f} ({row['return']*100:.2f}%)")

        return data.select(top_assets_df['asset'].to_list())

    def preprocess_state(self, state):
        return state

    def get_state(self, t, lookback, is_cov_matrix = True, is_raw_time_series = False):

        assert lookback <= t

        decision_making_state = self.data.slice(t-lookback, lookback)

        # Handle raw time series first
        if is_raw_time_series:
            # Drop columns with any NaN values for raw time series
            decision_making_state = decision_making_state.select(
                pl.col(c) for c in decision_making_state.columns if decision_making_state[c].null_count() == 0
            )
            # Convert to pandas for agent compatibility
            return self.preprocess_state(decision_making_state.to_pandas())

        # For non-raw time series, calculate percentage changes
        # Drop columns that have any NaN values first to avoid empty results
        decision_making_state = decision_making_state.select(
            pl.col(c) for c in decision_making_state.columns if decision_making_state[c].null_count() == 0
        )

        # Calculate pct_change and drop nulls
        decision_making_state = decision_making_state.with_columns(
            pl.col(pl.NUMERIC_DTYPES).pct_change()
        ).slice(1, None)  # Drop first row which will be null after pct_change

        # Convert to log returns if enabled (better for distribution analysis, but use with caution for optimization)
        # WARNING: May cause extreme optimizer weights in multi-asset portfolios
        if self.use_log_returns:
            # Use polars expression instead of map_elements for proper handling
            decision_making_state = decision_making_state.with_columns(
                [(pl.col(c) + 1.0).log().alias(c) for c in decision_making_state.columns]
            )

        if is_cov_matrix:
            # OPTIMIZED: Convert once for cov calculation
            # Polars doesn't have .cov() so we must use pandas here
            x = decision_making_state.to_pandas().cov()
            return x
        else:
            # OPTIMIZED: Convert once for agent compatibility
            # Most agents expect pandas DataFrames currently
            return self.preprocess_state(decision_making_state.to_pandas())

    def get_reward(self, action, action_t, reward_t):
        """
        Calculate reward for given action over time period.

        CRITICAL: Maintains column alignment throughout calculation.
        NO type conversions that lose column information.
        """
        def local_portfolio(returns_pl, weights):
            """Calculate portfolio metrics from Polars DataFrame."""
            weights = np.array(weights)

            # Ensure weights match DataFrame columns
            if len(weights) != len(returns_pl.columns):
                raise ValueError(
                    f"CRITICAL: Weight size {len(weights)} != columns {len(returns_pl.columns)}"
                )

            # Calculate stats using polars - convert only final results
            rets = returns_pl.mean().to_numpy().flatten()

            # OPTIMIZED: Calculate covariance using pandas (required)
            # Polars doesn't have .cov() method, so pandas conversion is necessary
            returns_pd = returns_pl.to_pandas()
            if not (returns_pd.columns.tolist() == returns_pl.columns):
                raise ValueError("CRITICAL: Column order lost in conversion")
            covs = returns_pd.cov().values

            P_ret = np.sum(rets * weights)
            P_vol = np.sqrt(np.dot(weights.T, np.dot(covs, weights)))
            P_sharpe = P_ret / P_vol if P_vol > 0 else 0.0
            return np.array([P_ret, P_vol, P_sharpe])

        weights = action
        data_slice = self.data.slice(action_t, reward_t - action_t)

        # Validate data period has rows
        if len(data_slice) == 0:
            raise ValueError(f"CRITICAL: Empty data period from {action_t} to {reward_t}")

        # Calculate returns using native polars - preserve columns
        returns_pl = data_slice.select([
            pl.col(c).pct_change() for c in data_slice.columns
        ]).slice(1, None)  # Drop first null row

        # Validate no nulls after pct_change
        null_count = returns_pl.null_count().sum_horizontal()[0]
        if null_count > 0:
            raise ValueError(f"CRITICAL: {null_count} null values in returns")

        rew = local_portfolio(returns_pl, weights)[-1]
        rew = np.array([rew] * len(self.data.columns))

        # OPTIMIZED: Calculate weighted return using numpy directly (avoid conversion)
        # Use to_numpy() which is faster than to_pandas() when we only need values
        returns_np = returns_pl.to_numpy()

        return np.dot(returns_np, weights), rew

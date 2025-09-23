import numpy as np
import pandas as pd
import os

from ...utils.utils import portfolio


class CryptoEnvironment:

    def __init__(self, prices = './data/crypto_portfolio.csv', capital = 1e6, n_assets = None, window_fit = 90):
        # Convert relative path to absolute path based on project root
        if not os.path.isabs(prices):
            # Go up from src/agents/environments/ to project root
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.join(current_dir, '..', '..', '..')
            self.prices = os.path.join(project_root, prices)
        else:
            self.prices = prices
        self.capital = capital
        self.n_assets = n_assets
        self.window_fit = window_fit
        self.data = self.load_data()

    def load_data(self):
        data =  pd.read_csv(self.prices)
        try:
            data.index = data['Date']
            data = data.drop(columns = ['Date'])
        except:
            data.index = data['date']
            data = data.drop(columns = ['date'])

        # Remove USDT (stablecoin) from crypto portfolio optimization
        if 'USDT' in data.columns:
            data = data.drop(columns=['USDT'])
            print("Removed USDT from portfolio (stablecoin excluded from optimization)")

        # Filter to top N_ASSETS based on returns in first WINDOW_FIT period
        if self.n_assets is not None and self.n_assets < len(data.columns):
            data = self._filter_top_assets(data, self.n_assets, self.window_fit)

        return data

    def _filter_top_assets(self, data, n_assets, window_fit):
        """Filter to top N assets based on total returns in the first window_fit period"""
        # Calculate returns over the first window_fit period
        first_period = data.iloc[:window_fit]
        returns = (first_period.iloc[-1] - first_period.iloc[0]) / first_period.iloc[0]

        # Sort assets by returns and select top N
        top_assets = returns.nlargest(n_assets).index.tolist()

        print(f"Selected top {n_assets} assets based on returns in first {window_fit} periods:")
        for i, asset in enumerate(top_assets, 1):
            print(f"  {i}. {asset}: {returns[asset]:.4f} ({returns[asset]*100:.2f}%)")

        return data[top_assets]

    def preprocess_state(self, state):
        return state

    def get_state(self, t, lookback, is_cov_matrix = True, is_raw_time_series = False):

        assert lookback <= t

        decision_making_state = self.data.iloc[t-lookback:t]
        decision_making_state = decision_making_state.pct_change().dropna()

        if is_cov_matrix:
            x = decision_making_state.cov()
            return x
        else:
            if is_raw_time_series:
                decision_making_state = self.data.iloc[t-lookback:t]
            return self.preprocess_state(decision_making_state)

    def get_reward(self, action, action_t, reward_t, alpha = 0.01):

        def local_portfolio(returns, weights):
            weights = np.array(weights)
            rets = returns.mean() # * 252
            covs = returns.cov() # * 252
            P_ret = np.sum(rets * weights)
            P_vol = np.sqrt(np.dot(weights.T, np.dot(covs, weights)))
            P_sharpe = P_ret / P_vol
            return np.array([P_ret, P_vol, P_sharpe])

        data_period = self.data[action_t:reward_t]
        weights = action
        returns = data_period.pct_change().dropna()

        sharpe = local_portfolio(returns, weights)[-1]
        sharpe = np.array([sharpe] * len(self.data.columns))
        rew = (data_period.values[-1] - data_period.values[0]) / data_period.values[0]

        return np.dot(returns, weights), rew



class ETFEnvironment:

    def __init__(self, volumes = './data/volumes.txt',
                       prices = './data/prices.txt',
                       returns = './data/returns.txt',
                       capital = 1e6,
                       n_assets = None,
                       window_fit = 180):

        # Convert relative paths to absolute paths based on project root
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(current_dir, '..', '..', '..')

        self.volumes = volumes if os.path.isabs(volumes) else os.path.join(project_root, volumes)
        self.prices = prices if os.path.isabs(prices) else os.path.join(project_root, prices)
        self.returns = returns if os.path.isabs(returns) else os.path.join(project_root, returns)
        self.capital = capital
        self.n_assets = n_assets
        self.window_fit = window_fit

        self.data = self.load_data()

    def load_data(self):
        volumes = np.genfromtxt(self.volumes, delimiter=',')[2:, 1:]
        prices = np.genfromtxt(self.prices, delimiter=',')[2:, 1:]
        returns=pd.read_csv(self.returns, index_col=0)
        assets=np.array(returns.columns)
        dates=np.array(returns.index)
        returns = returns.to_numpy()
        data = pd.DataFrame(prices,
             columns = assets,
             index = dates
            )

        # Filter to top N_ASSETS based on returns in first WINDOW_FIT period
        if self.n_assets is not None and self.n_assets < len(data.columns):
            data = self._filter_top_assets(data, self.n_assets, self.window_fit)

        return data

    def _filter_top_assets(self, data, n_assets, window_fit):
        """Filter to top N assets based on total returns in the first window_fit period"""
        # Calculate returns over the first window_fit period
        first_period = data.iloc[:window_fit]
        returns = (first_period.iloc[-1] - first_period.iloc[0]) / first_period.iloc[0]

        # Sort assets by returns and select top N
        top_assets = returns.nlargest(n_assets).index.tolist()

        print(f"Selected top {n_assets} assets based on returns in first {window_fit} periods:")
        for i, asset in enumerate(top_assets, 1):
            print(f"  {i}. {asset}: {returns[asset]:.4f} ({returns[asset]*100:.2f}%)")

        return data[top_assets]

    def preprocess_state(self, state):
        return state

    def get_state(self, t, lookback, is_cov_matrix = True, is_raw_time_series = False):

        assert lookback <= t

        decision_making_state = self.data.iloc[t-lookback:t]
        decision_making_state = decision_making_state.pct_change().dropna()

        if is_cov_matrix:
            x = decision_making_state.cov()
            return x
        else:
            if is_raw_time_series:
                decision_making_state = self.data.iloc[t-lookback:t]
            return self.preprocess_state(decision_making_state)

    def get_reward(self, action, action_t, reward_t):

        def local_portfolio(returns, weights):
            weights = np.array(weights)
            rets = returns.mean() # * 252
            covs = returns.cov() # * 252
            P_ret = np.sum(rets * weights)
            P_vol = np.sqrt(np.dot(weights.T, np.dot(covs, weights)))
            P_sharpe = P_ret / P_vol
            return np.array([P_ret, P_vol, P_sharpe])

        weights = action
        returns = self.data[action_t:reward_t].pct_change().dropna()

        rew = local_portfolio(returns, weights)[-1]
        rew = np.array([rew] * len(self.data.columns))

        return np.dot(returns, weights), rew

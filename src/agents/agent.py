import scipy.optimize as sco
from sklearn.decomposition import PCA
import polars as pl
import pandas as pd
import numpy as np

from keras.layers import Input, Dense
from keras.models import Model
from keras import regularizers
from keras.models import load_model

from statsmodels.tsa.api import ExponentialSmoothing, SimpleExpSmoothing, Holt
from ..utils.utils import portfolio, filter_low_variance_assets

from ..routines.hrp_routines import *

# Global annualization factor
# 365 for crypto markets (24/7 trading)
# 252 for traditional stock markets (weekdays only)
ANNUALIZATION_FACTOR = 365

class HRPAgent:
    """
    Hierarchical Risk Parity Agent.

    CRITICAL: Maintains strict column alignment throughout weight calculation.
    Returns weights in EXACT same order as input columns.
    """

    def __init__(
                     self,
                     portfolio_size,
                     allow_short = True,
                 ):

        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )
        self._warned_about_filtered_assets = False

    def act(self, returns):
        """
        Calculate HRP weights.

        Parameters:
        -----------
        returns : pd.DataFrame
            Returns data with column names for each asset

        Returns:
        --------
        np.ndarray
            Weights in EXACT same order as returns.columns
        """
        # Store input columns for validation
        input_columns = list(returns.columns)
        n_assets = len(input_columns)

        # Validate input size
        if n_assets != self.portfolio_size:
            raise ValueError(
                f"CRITICAL: Input has {n_assets} assets but agent expects {self.portfolio_size}"
            )

        # Filter out assets with zero or near-zero variance (e.g., stablecoins)
        # These cause NaN in correlation matrix
        VARIANCE_THRESHOLD = 1e-10
        variances = returns.var()
        valid_assets = variances[variances > VARIANCE_THRESHOLD].index.tolist()

        if len(valid_assets) == 0:
            raise ValueError("CRITICAL: All assets have zero variance")

        if len(valid_assets) < n_assets:
            if not self._warned_about_filtered_assets:
                print(f"WARNING: Excluding {n_assets - len(valid_assets)} low-variance assets from HRP: {[c for c in input_columns if c not in valid_assets]}")
                self._warned_about_filtered_assets = True
            returns_filtered = returns[valid_assets]
        else:
            returns_filtered = returns

        # Calculate correlation and covariance
        corr = returns_filtered.corr()
        cov = returns_filtered.cov()

        # Validate no nulls in correlation/covariance
        if corr.isnull().any().any():
            raise ValueError("CRITICAL: NULL values in correlation matrix")
        if cov.isnull().any().any():
            raise ValueError("CRITICAL: NULL values in covariance matrix")

        # Get HRP weights (returns pandas Series with index in sorted order)
        weights_series = getHRP(cov, corr)

        # CRITICAL: Map weights back to original input columns
        # If some assets were filtered out, assign them zero weight
        if len(valid_assets) < n_assets:
            # Create full weights series with zeros for filtered assets
            full_weights = pd.Series(0.0, index=input_columns)
            # Assign HRP weights to valid assets
            full_weights.loc[valid_assets] = weights_series.values
            weights_series = full_weights
        else:
            # CRITICAL: Reorder weights to match input column order
            # HRP returns weights in alphabetically sorted order, we need original order
            if set(weights_series.index) != set(input_columns):
                raise ValueError(
                    f"CRITICAL: Weight assets {set(weights_series.index)} != input assets {set(input_columns)}"
                )

            # Reorder weights to match input column order
            try:
                weights_series = weights_series.reindex(input_columns)
            except KeyError as e:
                raise ValueError(f"CRITICAL: Cannot reindex weights to match input columns: {e}")

        # Convert to numpy array (preserves order since index matches)
        optimal_weights = weights_series.values

        # Validate weight count
        if len(optimal_weights) != n_assets:
            raise ValueError(
                f"CRITICAL: Got {len(optimal_weights)} weights but need {n_assets}"
            )

        # Normalize weights
        if self.allow_short:
            weight_sum = sum(np.abs(optimal_weights))
            if weight_sum == 0:
                raise ValueError("CRITICAL: All weights are zero")
            optimal_weights /= weight_sum
        else:
            # Shift to non-negative
            optimal_weights += np.abs(np.min(optimal_weights))
            weight_sum = sum(optimal_weights)
            if weight_sum == 0:
                raise ValueError("CRITICAL: All weights are zero after shift")
            optimal_weights /= weight_sum

        # Final validation
        if not np.isfinite(optimal_weights).all():
            raise ValueError("CRITICAL: Non-finite weights detected")
        if not np.isclose(optimal_weights.sum(), 1.0, atol=1e-6):
            raise ValueError(f"CRITICAL: Weights sum to {optimal_weights.sum()}, not 1.0")

        return optimal_weights

class AutoencoderAgent:

    def __init__(
                     self,
                     portfolio_size,
                     allow_short = True,
                     encoding_dim = 25
                 ):

        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.encoding_dim = encoding_dim
        self.autoencoder = self._build_model()


    def _build_model(self):
        input_img = Input(shape=(self.portfolio_size, ))
        encoded = Dense(self.encoding_dim, activation='relu', kernel_regularizer=regularizers.l2(1e-6))(input_img)
        decoded = Dense(self.portfolio_size, activation= 'linear', kernel_regularizer=regularizers.l2(1e-6))(encoded)
        autoencoder = Model(input_img, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        return autoencoder


    def act(self, returns):
        import tensorflow as tf
        import warnings

        # Suppress TensorFlow retracing warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*retracing.*")

            data = returns
            # Reset model weights for each new training to avoid contamination
            # Use the correct initializer import path
            initializer = tf.keras.initializers.GlorotUniform()

            new_weights = []
            for w in self.autoencoder.weights:
                if 'kernel' in w.name:
                    new_weights.append(initializer(shape=w.shape).numpy())
                else:
                    new_weights.append(tf.zeros_like(w).numpy())

            self.autoencoder.set_weights(new_weights)

            self.autoencoder.fit(data, data, shuffle=False, epochs=25, batch_size=32, verbose=False)
            reconstruct = self.autoencoder.predict(data, verbose=0)

        communal_information = []

        for i in range(0, len(returns.columns)):
            diff = np.linalg.norm((returns.iloc[:,i] - reconstruct[:,i])) # 2 norm difference
            communal_information.append(float(diff))

        optimal_weights = np.array(communal_information) / sum(communal_information)

        if self.allow_short:
            optimal_weights /= sum(np.abs(optimal_weights))
        else:
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
            
        return optimal_weights

class SmoothingAgent:

    def __init__(
                     self, 
                     portfolio_size,
                     allow_short = True,
                     forecast_horizon = 252,
                 ):
        
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.forecast_horizon = forecast_horizon

    def act(self, timeseries):
        import warnings
        from statsmodels.tsa.base.tsa_model import ValueWarning

        optimal_weights = []

        for asset in timeseries.columns:
            ts = timeseries[asset]

            # Create a proper datetime index with daily frequency to suppress warnings
            if not isinstance(ts.index, pd.DatetimeIndex):
                date_range = pd.date_range(start='2020-01-01', periods=len(ts), freq='D')
                ts = pd.Series(ts.values, index=date_range)

            # Suppress the specific statsmodels warnings about date index
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                fit1 = Holt(ts).fit()
                forecast = fit1.forecast(self.forecast_horizon)

            prediction = forecast.values[-1] - forecast.values[0]
            optimal_weights.append(prediction)

        if self.allow_short:
            optimal_weights /= sum(np.abs(optimal_weights))
        else:
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
            
        return optimal_weights

class PCAAgent:
    
    
    def __init__(
                     self, 
                     portfolio_size,
                     pc_id = 0,
                     pca_max = 10,
                     allow_short = False,
                 ):
        
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )
        self.pc_id = pc_id
        self.pc_max = pca_max
  
    def act(self, returns):
        # Ensure we don't use more components than available samples/features
        n_samples, n_features = returns.shape
        C = min(self.pc_max, n_samples, n_features)

        # Need at least 1 component
        if C < 1:
            # If not enough data, return equal weights
            return np.ones(self.portfolio_size) / self.portfolio_size

        pca = PCA(C)
        returns_pca = pca.fit_transform(returns)
        pcs = pca.components_

        # Use the requested component if available, else use the first
        pc_id_to_use = min(self.pc_id, pcs.shape[0] - 1)
        pc1 = pcs[pc_id_to_use, :]

        if self.allow_short:
            optimal_weights = pc1 / sum(np.abs(pc1))
        else:
            optimal_weights = pc1.copy()
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
            
        return optimal_weights

class MaxReturnsAgent:
    
    def __init__(
                     self, 
                     portfolio_size,
                     allow_short = False,
                 ):
        
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )

    
    def act(self, returns):

        def loss(weights):
            return -portfolio(returns, weights, ANNUALIZATION_FACTOR)[0]  
        
        n_assets = len(returns.columns)
        
        if self.allow_short:
            bnds = tuple((-1.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(np.abs(x))})
        else:
            bnds = tuple((0.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(x)})
        

        opt_S = sco.minimize(
            loss, 
            n_assets * [1.0 / n_assets],
            method = 'SLSQP', bounds = bnds,
            constraints = cons)

        optimal_weights = opt_S['x']
        
        # sometimes optimization fails with constraints, need to be fixed by hands
        if self.allow_short:
            optimal_weights /= sum(np.abs(optimal_weights))
        else:
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
        
        return optimal_weights

class MinVarianceAgent:
    
    def __init__(
                     self, 
                     portfolio_size,
                     allow_short = False,
                 ):
        
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )

    
    def act(self, returns):
        
        def loss(weights):
            return portfolio(returns, weights, ANNUALIZATION_FACTOR)[1]**2    
        
        n_assets = len(returns.columns)
        
        if self.allow_short:
            bnds = tuple((-1.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(np.abs(x))})
        else:
            bnds = tuple((0.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(x)})
        

        opt_S = sco.minimize(
            loss, 
            n_assets * [1.0 / n_assets],
            method = 'SLSQP', bounds = bnds,
            constraints = cons)

        optimal_weights = opt_S['x']
        
        # sometimes optimization fails with constraints, need to be fixed by hands
        if self.allow_short:
            optimal_weights /= sum(np.abs(optimal_weights))
        else:
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
        
        return optimal_weights
    
    
class MaxSharpeAgent:
    
    def __init__(
                     self, 
                     portfolio_size,
                     allow_short = False,
                 ):
        
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )

    
    def act(self, returns):
        
        def loss(weights):
            return -portfolio(returns, weights, ANNUALIZATION_FACTOR)[2]
        
        n_assets = len(returns.columns)
        
        if self.allow_short:
            bnds = tuple((-1.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(np.abs(x))})
        else:
            bnds = tuple((0.0, 1.0) for x in range(n_assets))
            cons =({'type': 'eq', 'fun': lambda x : 1.0 - np.sum(x)})
        

        opt_S = sco.minimize(
            loss, 
            n_assets * [1.0 / n_assets],
            method = 'SLSQP', bounds = bnds,
            constraints = cons)

        optimal_weights = opt_S['x']
        
        # sometimes optimization fails with constraints, need to be fixed by hands
        if self.allow_short:
            optimal_weights /= sum(np.abs(optimal_weights))
        else:
            optimal_weights += np.abs(np.min(optimal_weights))
            optimal_weights /= sum(optimal_weights)
        
        return optimal_weights
    
    
class MaxDecorrelationAgent:
    """
    Maximum Decorrelation Portfolio Strategy.

    Note: This strategy is designed for long-only portfolios and performs best with
    allow_short=False. With allow_short=True, the strategy may produce higher volatility
    due to offsetting long/short positions.
    """

    def __init__(
                     self,
                     portfolio_size,
                     allow_short = False,
                 ):

        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size, )

    
    def act(self, returns):
        """
        Maximum Decorrelation Portfolio.

        Minimizes w^T * Corr * w subject to sum(w) = 1
        """
        # Filter out low-variance assets
        valid_assets = filter_low_variance_assets(returns)

        if len(valid_assets) < 2:
            return np.ones(len(returns.columns)) / len(returns.columns)

        # Work with filtered data
        returns_filtered = returns[valid_assets]
        corr_matrix = returns_filtered.corr().values
        n_filtered = len(valid_assets)

        # Loss function: portfolio correlation
        def loss(w):
            return np.dot(w, np.dot(corr_matrix, w))

        # Constraints and bounds depend on allow_short
        if self.allow_short:
            # Allow shorts with leverage constraint: net exposure = 1
            bounds = [(-1, 1)] * n_filtered
            constraints = {'type': 'eq', 'fun': lambda w: 1.0 - np.sum(w)}
        else:
            bounds = [(0, 1)] * n_filtered
            constraints = {'type': 'eq', 'fun': lambda w: 1.0 - np.sum(w)}

        result = sco.minimize(
            loss,
            np.ones(n_filtered) / n_filtered,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )

        # Handle optimization failure
        if not result.success or not np.all(np.isfinite(result.x)):
            filtered_weights = np.ones(n_filtered) / n_filtered
        else:
            filtered_weights = result.x
            if not self.allow_short:
                filtered_weights = np.maximum(filtered_weights, 0)
            filtered_weights /= filtered_weights.sum()

        # Map back to original column order
        weights = np.zeros(len(returns.columns))
        for i, col in enumerate(returns.columns):
            if col in valid_assets:
                weights[i] = filtered_weights[valid_assets.index(col)]

        return weights
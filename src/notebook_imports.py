"""
Streamlined imports for notebooks - abstracts away all common imports.
"""

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

# Core libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Environment and agents
from src.agents.environments.environment import ETFEnvironment, CryptoEnvironment
from src.agents.agent import (
    MinVarianceAgent,
    MaxSharpeAgent,
    MaxDecorrelationAgent,
    MaxReturnsAgent,
    PCAAgent,
    HRPAgent,
    SmoothingAgent,
    AutoencoderAgent,
)
from src.agents.deep_rl_agent import DeepRLAgent

# Utilities and visualization
from src.utils.utils import *
from src.utils.visualization import *
from src.routines.hrp_routines import *

# All streamlined functions
from src.routines.strategy_helpers import *

# Make commonly used items available at module level
__all__ = [
    'np', 'pd', 'plt',
    'ETFEnvironment', 'CryptoEnvironment',
    'MinVarianceAgent', 'MaxSharpeAgent', 'MaxDecorrelationAgent',
    'MaxReturnsAgent', 'PCAAgent', 'HRPAgent', 'SmoothingAgent',
    'AutoencoderAgent', 'DeepRLAgent',
    'initialize_agents', 'run_backtesting', 'cumulative_returns_comparison',
    'top_n_performers', 'create_strategy_list', 'print_backtest_stats',
    'plot_all_strategies', 'create_all_gifs', 'create_gif_from_images',
    'plot_strategy_analysis', 'create_all_strategy_gifs', 'sharpe',
    'print_stats', 'plot_results',
]
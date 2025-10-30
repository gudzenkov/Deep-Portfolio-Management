# Strategy Performance Comparison

Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0012      0.0242      0.8234      0.0000      1.0000
Hierarchical Risk Parity      0.0014      0.0322      0.6229      0.0004      0.8507
Equal Weight                  0.0016      0.0370      0.5084     -0.0000      1.2897

# Performance Statistics for Different Rebalancing Periods:
Strategy                 Return  Volatility      Sharpe       Alpha        Beta
-------------------------------------------------------------------------------
HODL (BTC)               0.0012      0.0242      0.8234      0.0000      1.0000
HRP (hold_3_fit_6)       0.0015      0.0313      0.7503      0.0005      0.8279
HRP (hold_3_fit_9)       0.0014      0.0322      0.6229      0.0004      0.8507
HRP (hold_3_fit_12)      0.0014      0.0319      0.6334      0.0004      0.8450

# Grid Search Results Summary for HRP
WINDOW_HOLD  WINDOW_FIT FIT/HOLD Ratio HRP Return HODL Return Excess Return Sharpe Ratio Max Drawdown
          3           6            2.0     76.69%      65.45%        11.25%        0.780      -68.30%
          3           9            3.0     63.08%      65.45%        -2.36%        0.695      -63.80%
          3          12            4.0     62.67%      65.45%        -2.77%        0.695      -64.53%

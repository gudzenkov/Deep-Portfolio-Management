Using latest 390 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 360 days for backtesting
WARNING: Excluding 1 low-variance assets from HRP: ['USDT']

=== Strategy Performance Comparison ===
Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0018      0.0229      1.2496     -0.0000      1.0000
Hierarchical Risk Parity      0.0027      0.0366      0.9603      0.0009      0.9852
Equal Weight                  0.0026      0.0381      0.8278      0.0000      1.3933
WARNING: Excluding 1 low-variance assets from HRP: ['USDT']
WARNING: Excluding 1 low-variance assets from HRP: ['USDT']
WARNING: Excluding 1 low-variance assets from HRP: ['USDT']

=== Performance Statistics for Rebalancing Periods === 
Strategy                Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------
HODL (BTC)              0.0018      0.0229      1.2496      0.0000      1.0000
HRP (hold_3_fit_4)      0.0012      0.0355      0.2847     -0.0005      0.9303
HRP (hold_3_fit_5)      0.0027      0.0366      0.9603      0.0009      0.9852
HRP (hold_3_fit_6)      0.0031      0.0382      1.0404      0.0012      1.0253

=== Grid Search Results Summary for HRP ===
shape: (3, 8)
┌─────────────┬────────────┬──────────┬────────────┬────────┬─────────┬────────┬──────────┐
│ WINDOW_HOLD ┆ WINDOW_FIT ┆ FIT/HOLD ┆ HRP Return ┆ HODL   ┆ Excess  ┆ Sharpe ┆ Max      │
│ ---         ┆ ---        ┆ Ratio    ┆ ---        ┆ Return ┆ Return  ┆ Ratio  ┆ Drawdown │
│ i64         ┆ i64        ┆ ---      ┆ str        ┆ ---    ┆ ---     ┆ ---    ┆ ---      │
│             ┆            ┆ str      ┆            ┆ str    ┆ str     ┆ str    ┆ str      │
╞═════════════╪════════════╪══════════╪════════════╪════════╪═════════╪════════╪══════════╡
│ 3           ┆ 4          ┆ 1.3      ┆ 23.13%     ┆ 74.97% ┆ -51.84% ┆ 0.540  ┆ -54.43%  │
│ 3           ┆ 5          ┆ 1.7      ┆ 105.76%    ┆ 74.97% ┆ 30.79%  ┆ 1.159  ┆ -61.84%  │
│ 3           ┆ 6          ┆ 2.0      ┆ 132.19%    ┆ 74.97% ┆ 57.22%  ┆ 1.272  ┆ -66.89%  │
└─────────────┴────────────┴──────────┴────────────┴────────┴─────────┴────────┴──────────┘

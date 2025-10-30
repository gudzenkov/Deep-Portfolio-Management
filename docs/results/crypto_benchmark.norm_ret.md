Removed USDT from portfolio (stablecoin excluded from optimization)
Using latest 390 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 360 days for backtesting
Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0018      0.0229      1.2496     -0.0000      1.0000
Hierarchical Risk Parity      0.0022      0.0245      1.4478      0.0009      0.7197
Equal Weight                  0.0028      0.0407      0.8278      0.0001      1.4903
Generated combined plot for Hierarchical Risk Parity
Generated combined plot for Equal Weight
Removed USDT from portfolio (stablecoin excluded from optimization)
Using latest 390 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 360 days for backtesting

Backtesting configuration: WINDOW_HOLD=3, WINDOW_FIT=4

Backtesting configuration: WINDOW_HOLD=3, WINDOW_FIT=5

Backtesting configuration: WINDOW_HOLD=3, WINDOW_FIT=6

Completed testing 3 configurations

=== Detailed Analysis for WINDOW_HOLD=3, WINDOW_FIT=4 ===
Generated combined plot for HRP (hold_3_fit_4)

=== Detailed Analysis for WINDOW_HOLD=3, WINDOW_FIT=5 ===
Generated combined plot for HRP (hold_3_fit_5)

=== Detailed Analysis for WINDOW_HOLD=3, WINDOW_FIT=6 ===
Generated combined plot for HRP (hold_3_fit_6)
Performance Statistics for Different Rebalancing Periods:
Strategy                Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------
HODL (BTC)              0.0018      0.0229      1.2496      0.0000      1.0000
HRP (hold_3_fit_4)      0.0025      0.0283      1.4147      0.0011      0.7767
HRP (hold_3_fit_5)      0.0027      0.0260      1.6915      0.0014      0.7468
HRP (hold_3_fit_6)      0.0022      0.0245      1.4478      0.0009      0.7197

=== Grid Search Results Summary for HRP ===
shape: (3, 8)
┌─────────────┬────────────┬──────────┬────────────┬────────┬────────┬────────┬──────────┐
│ WINDOW_HOLD ┆ WINDOW_FIT ┆ FIT/HOLD ┆ HRP Return ┆ HODL   ┆ Excess ┆ Sharpe ┆ Max      │
│ ---         ┆ ---        ┆ Ratio    ┆ ---        ┆ Return ┆ Return ┆ Ratio  ┆ Drawdown │
│ i64         ┆ i64        ┆ ---      ┆ str        ┆ ---    ┆ ---    ┆ ---    ┆ ---      │
│             ┆            ┆ str      ┆            ┆ str    ┆ str    ┆ str    ┆ str      │
╞═════════════╪════════════╪══════════╪════════════╪════════╪════════╪════════╪══════════╡
│ 3           ┆ 4          ┆ 1.3      ┆ 115.25%    ┆ 74.97% ┆ 40.28% ┆ 1.414  ┆ -58.76%  │
│ 3           ┆ 5          ┆ 1.7      ┆ 136.48%    ┆ 74.97% ┆ 61.51% ┆ 1.663  ┆ -61.81%  │
│ 3           ┆ 6          ┆ 2.0      ┆ 98.21%     ┆ 74.97% ┆ 23.24% ┆ 1.425  ┆ -53.96%  │
└─────────────┴────────────┴──────────┴────────────┴────────┴────────┴────────┴──────────┘

Best Configuration:
  WINDOW_HOLD: 3
  WINDOW_FIT: 5
  Excess Return vs HODL: 61.51%

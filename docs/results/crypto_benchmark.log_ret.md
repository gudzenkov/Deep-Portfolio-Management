Removed USDT from portfolio (stablecoin excluded from optimization)
Using latest 390 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 360 days for backtesting
Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0018      0.0229      1.2496     -0.0000      1.0000
Hierarchical Risk Parity      0.0021      0.0245      1.3896      0.0008      0.7207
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
HRP (hold_3_fit_4)      0.0026      0.0283      1.4404      0.0012      0.7766
HRP (hold_3_fit_5)      0.0027      0.0261      1.6468      0.0013      0.7476
HRP (hold_3_fit_6)      0.0021      0.0245      1.3896      0.0008      0.7207

=== Grid Search Results Summary for HRP ===
shape: (3, 8)
┌─────────────┬────────────┬──────────┬────────────┬────────┬────────┬────────┬──────────┐
│ WINDOW_HOLD ┆ WINDOW_FIT ┆ FIT/HOLD ┆ HRP Return ┆ HODL   ┆ Excess ┆ Sharpe ┆ Max      │
│ ---         ┆ ---        ┆ Ratio    ┆ ---        ┆ Return ┆ Return ┆ Ratio  ┆ Drawdown │
│ i64         ┆ i64        ┆ ---      ┆ str        ┆ ---    ┆ ---    ┆ ---    ┆ ---      │
│             ┆            ┆ str      ┆            ┆ str    ┆ str    ┆ str    ┆ str      │
╞═════════════╪════════════╪══════════╪════════════╪════════╪════════╪════════╪══════════╡
│ 3           ┆ 4          ┆ 1.3      ┆ 118.28%    ┆ 74.97% ┆ 43.31% ┆ 1.436  ┆ -59.20%  │
│ 3           ┆ 5          ┆ 1.7      ┆ 133.16%    ┆ 74.97% ┆ 58.19% ┆ 1.634  ┆ -61.34%  │
│ 3           ┆ 6          ┆ 2.0      ┆ 93.16%     ┆ 74.97% ┆ 18.19% ┆ 1.377  ┆ -52.80%  │
└─────────────┴────────────┴──────────┴────────────┴────────┴────────┴────────┴──────────┘

Best Configuration:
  WINDOW_HOLD: 3
  WINDOW_FIT: 5
  Excess Return vs HODL: 58.19%

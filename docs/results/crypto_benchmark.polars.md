Removed USDT from portfolio (stablecoin excluded from optimization)
CRITICAL: Excluding 1 assets with null values: ['ENA']
Using latest 570 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 540 days for backtesting
Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0012      0.0242      0.8234      0.0000      1.0000
Hierarchical Risk Parity      0.0014      0.0232      1.1028      0.0006      0.6542
Equal Weight                  0.0016      0.0358      0.5767      0.0001      1.2470
Generated combined plot for Hierarchical Risk Parity
Generated combined plot for Equal Weight
Removed USDT from portfolio (stablecoin excluded from optimization)
CRITICAL: Excluding 1 assets with null values: ['ENA']
Using latest 570 days from dataset of 909 days (includes 30 days for asset selection)
Trimming to final 540 days for backtesting

Backtesting configuration: WINDOW_HOLD=2, WINDOW_FIT=2

Backtesting configuration: WINDOW_HOLD=2, WINDOW_FIT=4

Backtesting configuration: WINDOW_HOLD=2, WINDOW_FIT=6

Completed testing 3 configurations

=== Detailed Analysis for WINDOW_HOLD=2, WINDOW_FIT=2 ===
Generated combined plot for HRP (hold_2_fit_2)

=== Detailed Analysis for WINDOW_HOLD=2, WINDOW_FIT=4 ===
Generated combined plot for HRP (hold_2_fit_4)

=== Detailed Analysis for WINDOW_HOLD=2, WINDOW_FIT=6 ===
Generated combined plot for HRP (hold_2_fit_6)
Performance Statistics for Different Rebalancing Periods:
Strategy                Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------
HODL (BTC)              0.0012      0.0242      0.8234      0.0000      1.0000
HRP (hold_2_fit_2)      0.0005      0.0218      0.2869     -0.0001      0.5653
HRP (hold_2_fit_4)      0.0005      0.0218      0.2869     -0.0001      0.5653
HRP (hold_2_fit_6)      0.0005      0.0218      0.2869     -0.0001      0.5653

=== Grid Search Results Summary for HRP ===
shape: (3, 8)
┌─────────────┬────────────┬────────────────┬────────────┬─────────────┬───────────────┬──────────────┬──────────────┐
│ WINDOW_HOLD ┆ WINDOW_FIT ┆ FIT/HOLD Ratio ┆ HRP Return ┆ HODL Return ┆ Excess Return ┆ Sharpe Ratio ┆ Max Drawdown │
│ ---         ┆ ---        ┆ ---            ┆ ---        ┆ ---         ┆ ---           ┆ ---          ┆ ---          │
│ i64         ┆ i64        ┆ str            ┆ str        ┆ str         ┆ str           ┆ str          ┆ str          │
╞═════════════╪════════════╪════════════════╪════════════╪═════════════╪═══════════════╪══════════════╪══════════════╡
│ 2           ┆ 2          ┆ 1.0            ┆ 18.28%     ┆ 65.45%      ┆ -47.16%       ┆ 0.398        ┆ -39.80%      │
│ 2           ┆ 4          ┆ 2.0            ┆ 18.28%     ┆ 65.45%      ┆ -47.16%       ┆ 0.398        ┆ -39.80%      │
│ 2           ┆ 6          ┆ 3.0            ┆ 18.28%     ┆ 65.45%      ┆ -47.16%       ┆ 0.398        ┆ -39.80%      │
└─────────────┴────────────┴────────────────┴────────────┴─────────────┴───────────────┴──────────────┴──────────────┘

Best Configuration:
  WINDOW_HOLD: 2
  WINDOW_FIT: 2
  Excess Return vs HODL: -47.16%

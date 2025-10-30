# Crypto Benchmark Baseline Results (Commit: e4f6967)

## Configuration
- N_ASSETS: 16
- WINDOW_HOLD: 3
- WINDOW_FIT: 6
- BACKTEST_DAYS: 540
- TOP_N_DAYS: 30
- EXCLUDE_STABLECOINS: True
- Strategies: ['HRP', 'EQUAL']

## Main Backtest Results

### Performance Statistics
```
Strategy                      Return  Volatility      Sharpe       Alpha        Beta
------------------------------------------------------------------------------------
HODL (BTC)                    0.0012      0.0242      0.8234      0.0000      1.0000
Hierarchical Risk Parity      0.0017      0.0239      1.2553      0.0009      0.6583
Equal Weight                  0.0016      0.0358      0.5767      0.0001      1.2470
```

## Optimization Grid Search Results

### Configuration Testing
- WINDOW_HOLD_VALUES: [3]
- WINDOW_FIT_SCALES: [1.75, 2, 2.35]
- Strategy Optimized: HRP

### Grid Search Results Summary
```
┌─────────────┬────────────┬──────────┬────────────┬────────┬────────┬────────┬──────────┐
│ WINDOW_HOLD ┆ WINDOW_FIT ┆ FIT/HOLD ┆ HRP Return ┆ HODL   ┆ Excess ┆ Sharpe ┆ Max      │
│             ┆            ┆ Ratio    ┆            ┆ Return ┆ Return ┆ Ratio  ┆ Drawdown │
╞═════════════╪════════════╪══════════╪════════════╪════════╪════════╪════════╪══════════╡
│ 3           ┆ 5          ┆ 1.7      ┆ 116.04%    ┆ 65.45% ┆ 50.59% ┆ 1.128  ┆ -66.03%  │
│ 3           ┆ 6          ┆ 2.0      ┆ 115.24%    ┆ 65.45% ┆ 49.80% ┆ 1.131  ┆ -64.79%  │
│ 3           ┆ 7          ┆ 2.3      ┆ 103.19%    ┆ 65.45% ┆ 37.74% ┆ 1.068  ┆ -64.06%  │
└─────────────┴────────────┴──────────┴────────────┴────────┴────────┴────────┴──────────┘
```

### Best Configuration
- WINDOW_HOLD: 3
- WINDOW_FIT: 5
- Excess Return vs HODL: 50.59%

## Data Quality
- Removed USDT (stablecoin excluded)
- Excluded ENA (null values)
- Final dataset: 540 days of backtesting data
- Total dataset available: 909 days
- Latest data window: 570 days (includes 30-day selection period)

## Notes
This baseline was captured before Phase 2 vectorization optimizations.
Expected performance improvements: 3-5x speedup after optimizations.
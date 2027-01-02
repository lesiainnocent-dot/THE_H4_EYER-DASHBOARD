# THE H4 EYER — Release Report (`v2.0-analytics`)

## Reconciliation & Ledger Status (CONFIRMED via Supabase Export)
- `legacy_raw_profit_total`: `3593.40`
- `total_commission`: `0.00`
- `total_swap`: `-137.63`
- `excluded_cashflow_pnl`: `0.00`
- `excluded_open_snapshot_pnl`: `0.00`
- `clean_adj_profit_before_chains`: `3455.77`
- Residual unexplained difference: `0.00`

## V2.0 Dashboard Sections (Static Audit vs. Live UI Gate)
| # | Section | Static / Code Audit (`app.py`) | Live UI Test | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Daily (Mon–Fri) | PASS (excludes weekends; `add_period_returns`) | PENDING USER CHECK | Not Verified |
| 2 | Weekly (ISO) | PASS (ISO Mon–Sun spans; `add_period_returns`) | PENDING USER CHECK | Not Verified |
| 3 | Monthly | PASS (`monthly_v2_grp` + `add_period_returns`) | PENDING USER CHECK | Not Verified |
| 4 | Best/Weakest Pairs | PASS (`min_sample_trades` + `N/A` gate) | PENDING USER CHECK | Not Verified |
| 5 | Patterns & Trend | PASS (sparse/empty slice guard) | PENDING USER CHECK | Not Verified |
| 6 | Behaviour | PASS (recovery weeks & holding-time guards) | PENDING USER CHECK | Not Verified |
| 7 | Consistency Report | PASS (Equity DD, R:R, lineage gated as `N/A` / `UNVERIFIED`) | PENDING USER CHECK | Not Verified |
| 8 | 12-Month Forecast | PASS (seasonal averages only; no walk-forward backtest) | PENDING USER CHECK | Not Verified |

## Release Gates & Preservation Checks
- [ ] All 8 V2 sections verified live after `🔄 Refresh Data`
- [ ] Filters checked (All vs. single account, All vs. single symbol, narrowed date range, sparse/empty slice — no stale metrics or runtime errors)
- [ ] `Reconciliation VERIFIED` banner agrees across Overall, Daily, ISO Weekly, and Monthly (P&L + record counts)
- [ ] Mixed-currency warning verified with `ENABLE_FX_ROLLUP = False`
- [ ] `TradeAlertFresh.mq4` untouched (read-only)
- [ ] Legacy expander & CSV export preserved
- [ ] Git branch, tested commit SHA, and clean working tree confirmed

## Deferred to V2.1 (Do Not Block V2.0)
- Partial-close position lineage (keep unmerged & explicitly `UNVERIFIED`)
- Historical equity snapshots for true Equity Drawdown
- Historical FX rates for audited multi-currency conversion
- Walk-forward forecast backtesting

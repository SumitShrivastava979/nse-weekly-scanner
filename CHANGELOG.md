# Changelog

## [Phase A / v0.2.0] - 2026-11-22
### Added
- `src/core/structure_engine.py`: Daily-derived prior-period Yearly (Calendar), Half-Yearly, Quarterly, and Monthly Standard & Fibonacci Pivots; Weekly EMAs (20, 50, 63, 100, 200) with readiness flags; 4-family orthogonal clustering and Dynamic Obstacle Ladder.
- `src/core/zone_registry.py`: Persistent multi-RSI (7, 14, 21, 28) historical Zone Registry with strict lifecycle (`FORMING`, `ACTIVE`, `BROKEN_CANDIDATE_FLIP`, `CONFIRMED_FLIPPED`, `INVALIDATED`), `first_knowable_date`, and `boundary_history`.
- `src/scanner/event_engine.py`: Symmetric bullish/bearish event engine keyed by `isin|week_start|event_type|target_id`, including `SUPPLY_APPROACH`, `SUPPLY_REJECTION`, `FAILED_BREAKOUT`, `SUPPLY_BREAKOUT`, `CANDIDATE_FLIP_RETEST`, `DEMAND_RECOVERY`, `DEMAND_RETEST`, `OPEN_BELOW_FLOOR`, `SUPPORT_BREAKDOWN`, `SUPPORT_RECLAIM`, `SHAKEOUT_REENTRY`, `CONFLUENCE_BASE`, and ATR-scaled candlesticks.
- `src/scanner/position_manager.py`: Decision-support layer with `TACTICAL` and `LONG_TERM` policies and Conditional Scenario Briefs.
- `src/data/fetch_case_data.py`: Adds `NIFTY50` (`^NSEI`) and explicit `*_split_adj` price columns (matching TradingView default dividend-unadjusted charts) without breaking Milestone 1A/1B schemas.
- `tests/case_library.yaml` and `tests/test_phase_a.py`: Regression, anti-lookahead, zone-lifecycle, event-key deduplication, and case-study verification suite.

### Changed
- `src/core/weekly_candles.py`: Standardized `week_start` to canonical calendar-week Monday date while preserving `actual_first_trade_date`, `week_end`, `is_confirmed`, and backward-compatible `price_mode` options (`split_only`, `adj`, `unadj`).
- `config/strategy_params.yaml`: Externalized all Phase A research thresholds, pivot conventions, and shakeout windows.

### Preserved Untouched
- `src/data/nse_session.py`, `src/data/verify_m1a.py`, `src/core/indicators.py`, `src/core/verify_m1b.py`.

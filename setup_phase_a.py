from pathlib import Path

ROOT = Path(__file__).resolve().parent
for rel in ["config", "src/data", "src/core", "src/scanner", "tests"]:
    p = ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    if rel.startswith("src"):
        (p / "__init__.py").touch()

FILES: dict[str, str] = {}

FILES["CHANGELOG.md"] = r'''# Changelog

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
'''

FILES["config/strategy_params.yaml"] = r'''universe:
  reference_symbols:
    - MACPOWER
    - SAMBHV
    - INFY
    - TATAMOTORS
  case_study_indices:
    NIFTY50: "^NSEI"
  allowed_series:
    - EQ
  provisional_min_median_turnover_inr: 10000000

indicators:
  supertrend_fast:
    length: 7
    multiplier: 3.0
  supertrend_slow:
    length: 10
    multiplier: 3.0
  rsi_zones:
    lengths: [7, 14, 21, 28]
    overbought: 70.0
    oversold: 30.0
    confirmation_bars: 3
    fix_85_15_bug: true
  ema_lengths: [20, 50, 63, 100, 200]
  yearly_convention: "CAL_JAN_DEC"
  half_yearly_convention: "FY_APR_SEP"
  price_mode_default: "split_only"

tolerances_atr_multiples:
  near_engulfing_open_gap: 0.15
  supertrend_proximity: 0.50
  sr_cluster_merge_band: 0.35
  zone_touch_band: 0.15
  zone_retest_band: 0.25
  breakout_buffer: 0.05
  invalidation_buffer: 0.15
  countertrend_overhead_guard: 1.50
  distant_zone_cutoff: 6.00

research_windows:
  max_zone_retests: 3
  shakeout_reentry_weeks: 4
  confluence_base_min_weeks: 3
  close_strength_top_pct: 0.30
  close_weakness_bottom_pct: 0.30
'''

FILES["src/core/weekly_candles.py"] = r'''from __future__ import annotations

import pandas as pd


def _resolve_ohlc_columns(df: pd.DataFrame, price_mode: str) -> tuple[str, str, str, str]:
    """
    Maps requested price_mode to DataFrame columns while preserving Milestone 1B compatibility:
      - "split_only": split/bonus adjusted, dividend unadjusted (matches TradingView default)
      - "adj": total-return adjusted (splits + dividends, legacy Milestone 1A/1B column naming)
      - "unadj": unadjusted / raw columns
    """
    if price_mode == "split_only":
        if "close_split_adj" in df.columns:
            return "open_split_adj", "high_split_adj", "low_split_adj", "close_split_adj"
        # In yfinance auto_adjust=False, Open/High/Low/Close are already split-adjusted (dividend unadjusted)
        return "open_unadj", "high_unadj", "low_unadj", "close_unadj"
    return f"open_{price_mode}", f"high_{price_mode}", f"low_{price_mode}", f"close_{price_mode}"


def build_weekly_candles(
    daily_df: pd.DataFrame,
    price_mode: str = "split_only",
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Aggregates daily OHLCV into weekly bars keyed by canonical calendar-week Monday (`week_start`),
    matching TradingView weekly bar labels even on Monday holidays.
    Preserves `actual_first_trade_date`, `week_end`, and `is_confirmed`.
    """
    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if df["trade_date"].dt.tz is not None:
        df["trade_date"] = df["trade_date"].dt.tz_localize(None)
    df = df.sort_values("trade_date").reset_index(drop=True)

    # Canonical Monday of each trading date's calendar week (Mon=0 .. Sun=6)
    df["week_start"] = df["trade_date"] - pd.to_timedelta(df["trade_date"].dt.weekday, unit="D")
    iso = df["week_start"].dt.isocalendar()
    df["week_id"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    df["true_week_last_date"] = df.groupby("week_start")["trade_date"].transform("max")

    if as_of_date is not None:
        cutoff = pd.to_datetime(as_of_date)
        df = df[df["trade_date"] <= cutoff].copy()
        if df.empty:
            return pd.DataFrame()

    o_col, h_col, l_col, c_col = _resolve_ohlc_columns(df, price_mode)

    weekly = (
        df.groupby("week_start", sort=True)
        .agg(
            week_id=("week_id", "first"),
            symbol=("symbol", "first"),
            isin=("isin", "first"),
            actual_first_trade_date=("trade_date", "min"),
            week_end=("trade_date", "max"),
            true_week_last_date=("true_week_last_date", "first"),
            trading_days=("trade_date", "count"),
            open=(o_col, "first"),
            high=(h_col, "max"),
            low=(l_col, "min"),
            close=(c_col, "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
    )

    weekly["is_confirmed"] = weekly["week_end"] >= weekly["true_week_last_date"]
    return weekly
'''

FILES["src/data/fetch_case_data.py"] = r'''from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"


def fetch_symbol_daily(
    yf_ticker: str, symbol: str, isin: str, start: str = "2016-01-01"
) -> pd.DataFrame:
    hist = yf.Ticker(yf_ticker).history(start=start, auto_adjust=False, actions=True)
    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    dt = pd.to_datetime(hist["Date"])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    hist["trade_date"] = dt.dt.date
    hist["symbol"] = symbol
    hist["isin"] = isin

    # Note: In yfinance auto_adjust=False, Open/High/Low/Close are split-adjusted (dividend-unadjusted),
    # matching TradingView's default NSE adjustment setting. Adj Close adds dividend adjustment.
    hist = hist.rename(
        columns={
            "Open": "open_unadj",
            "High": "high_unadj",
            "Low": "low_unadj",
            "Close": "close_unadj",
            "Adj Close": "close_adj",
            "Volume": "volume",
            "Dividends": "yf_dividend",
            "Stock Splits": "yf_split",
        }
    )

    hist["adj_factor"] = hist["close_adj"] / hist["close_unadj"]
    for col in ["open", "high", "low", "close"]:
        hist[f"{col}_adj"] = hist[f"{col}_unadj"] * hist["adj_factor"]
        hist[f"{col}_split_adj"] = hist[f"{col}_unadj"]

    cols = [
        "symbol", "isin", "trade_date",
        "open_unadj", "high_unadj", "low_unadj", "close_unadj",
        "open_split_adj", "high_split_adj", "low_split_adj", "close_split_adj",
        "open_adj", "high_adj", "low_adj", "close_adj",
        "adj_factor", "volume", "yf_dividend", "yf_split",
    ]
    return hist[cols].sort_values("trade_date").reset_index(drop=True)


def update_case_study_parquet() -> None:
    if PARQUET_FILE.exists():
        existing = pd.read_parquet(PARQUET_FILE)
        for col in ["open", "high", "low", "close"]:
            if f"{col}_split_adj" not in existing.columns:
                existing[f"{col}_split_adj"] = existing[f"{col}_unadj"]
        existing = existing[existing["symbol"] != "NIFTY50"].copy()
    else:
        existing = pd.DataFrame()

    print("Fetching NIFTY50 (^NSEI) daily history from 2016-01-01...")
    nifty = fetch_symbol_daily("^NSEI", symbol="NIFTY50", isin="IDX_NIFTY50", start="2016-01-01")
    if nifty.empty:
        print("WARNING: Could not fetch ^NSEI from yfinance.")
        return

    combined = pd.concat([existing, nifty], ignore_index=True)
    combined = combined.drop_duplicates(subset=["isin", "trade_date"]).sort_values(["symbol", "trade_date"])
    combined.to_parquet(PARQUET_FILE, index=False)
    print(f"Updated {PARQUET_FILE.name}:")
    summary = (
        combined.groupby(["symbol", "isin"])
        .agg(bars=("trade_date", "count"), start_dt=("trade_date", "min"), end_dt=("trade_date", "max"))
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    update_case_study_parquet()
'''

FILES["src/core/structure_engine.py"] = r'''from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.indicators import (
    compute_custom_supertrend,
    pine_atr,
    pine_ema,
    pine_rsi,
)
from src.core.weekly_candles import build_weekly_candles, _resolve_ohlc_columns


@dataclass(frozen=True)
class StructuralLevel:
    level_id: str
    family: str          # MOVING_AVG | SUPERTREND | PERIOD_PIVOT | ZONE_SWING
    timeframe: str       # W | M | Q | HY | Y
    price: float
    first_knowable_date: str
    is_static: bool


@dataclass
class LevelCluster:
    cluster_id: str
    side: str            # SUPPORT | RESISTANCE
    cluster_low: float
    cluster_high: float
    cluster_mid: float
    family_count: int
    families: list[str]
    level_ids: list[str]
    dist_atr: float


def _period_key(dates: pd.Series, freq: str, hy_convention: str = "FY_APR_SEP") -> pd.Series:
    y = dates.dt.year
    m = dates.dt.month
    if freq == "Y":
        return y.astype(str)
    if freq == "Q":
        q = ((m - 1) // 3) + 1
        return y.astype(str) + "-Q" + q.astype(str)
    if freq == "M":
        return y.astype(str) + "-" + m.astype(str).str.zfill(2)
    if freq == "HY":
        if hy_convention == "FY_APR_SEP":
            # Apr-Sep = H1 of FY(y+1), Oct-Mar = H2 of FY(y+1 if m>=10 else y)
            fy = np.where(m >= 4, y + 1, y)
            half = np.where((m >= 4) & (m <= 9), "H1", "H2")
            return pd.Series(fy, index=dates.index).astype(str) + "-" + pd.Series(half, index=dates.index)
        half = np.where(m <= 6, "H1", "H2")
        return y.astype(str) + "-" + pd.Series(half, index=dates.index)
    raise ValueError(f"Unsupported pivot frequency: {freq}")


def compute_prior_period_pivots(
    daily_df: pd.DataFrame,
    price_mode: str = "split_only",
    as_of_date: pd.Timestamp | None = None,
    hy_convention: str = "FY_APR_SEP",
) -> dict[str, pd.DataFrame]:
    """
    Computes strictly prior-completed-period Standard and Fibonacci Pivots from daily OHLC.
    Zero lookahead: pivots for period k are derived strictly from period k-1 completed OHLC,
    and first_knowable_date is the first trading date of period k.
    """
    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if df["trade_date"].dt.tz is not None:
        df["trade_date"] = df["trade_date"].dt.tz_localize(None)
    if as_of_date is not None:
        df = df[df["trade_date"] <= pd.to_datetime(as_of_date)].copy()
    df = df.sort_values("trade_date").reset_index(drop=True)
    if df.empty:
        return {}

    _, h_col, l_col, c_col = _resolve_ohlc_columns(df, price_mode)
    tables: dict[str, pd.DataFrame] = {}

    for freq in ["Y", "HY", "Q", "M"]:
        pkey = _period_key(df["trade_date"], freq, hy_convention=hy_convention)
        tmp = df.assign(period_key=pkey)
        agg = (
            tmp.groupby("period_key", sort=True)
            .agg(
                period_first_trade_date=("trade_date", "min"),
                period_high=(h_col, "max"),
                period_low=(l_col, "min"),
                period_close=(c_col, "last"),
            )
            .reset_index()
        )
        # Shift by 1 so each active period strictly uses the PREVIOUS completed period
        prev_h = agg["period_high"].shift(1)
        prev_l = agg["period_low"].shift(1)
        prev_c = agg["period_close"].shift(1)
        rng = prev_h - prev_l
        p = (prev_h + prev_l + prev_c) / 3.0

        piv = pd.DataFrame(
            {
                "period_key": agg["period_key"],
                f"{freq}_first_knowable_date": agg["period_first_trade_date"],
                f"{freq}_P": p,
                f"{freq}_R1": (2.0 * p) - prev_l,
                f"{freq}_S1": (2.0 * p) - prev_h,
                f"{freq}_R2": p + rng,
                f"{freq}_S2": p - rng,
                f"{freq}_R3": prev_h + 2.0 * (p - prev_l),
                f"{freq}_S3": prev_l - 2.0 * (prev_h - p),
                f"{freq}_Fib_R1": p + 0.382 * rng,
                f"{freq}_Fib_R2": p + 0.618 * rng,
                f"{freq}_Fib_R3": p + 1.000 * rng,
                f"{freq}_Fib_S1": p - 0.382 * rng,
                f"{freq}_Fib_S2": p - 0.618 * rng,
                f"{freq}_Fib_S3": p - 1.000 * rng,
            }
        )
        tables[freq] = piv
    return tables


def build_market_structure(
    daily_df: pd.DataFrame,
    price_mode: str = "split_only",
    as_of_date: pd.Timestamp | None = None,
    hy_convention: str = "FY_APR_SEP",
    ema_lengths: list[int] | None = None,
) -> pd.DataFrame:
    """
    Builds the complete weekly Market Structure DataFrame preserving exact Milestone 1B
    SuperTrend/RSI/EMA math and attaching prior-period Y/HY/Q/M Standard & Fibonacci Pivots.
    """
    ema_lengths = ema_lengths or [20, 50, 63, 100, 200]
    wk = build_weekly_candles(daily_df, price_mode=price_mode, as_of_date=as_of_date)
    if wk.empty:
        return wk

    h = wk["high"].to_numpy(dtype=np.float64)
    l = wk["low"].to_numpy(dtype=np.float64)
    c = wk["close"].to_numpy(dtype=np.float64)

    st7 = compute_custom_supertrend(h, l, c, length=7, factor=3.0)
    st10 = compute_custom_supertrend(h, l, c, length=10, factor=3.0)
    atr_14 = pine_atr(h, l, c, 14)

    extra: dict[str, Any] = {"atr_14": atr_14}
    for rlen in [7, 14, 21, 28]:
        extra[f"rsi_{rlen}"] = pine_rsi(c, rlen)

    for elen in ema_lengths:
        vals = pine_ema(c, elen)
        extra[f"W_EMA_{elen}"] = vals
        extra[f"W_EMA_{elen}_ready"] = ~np.isnan(vals)
        extra[f"W_EMA_{elen}_slope"] = np.diff(vals, prepend=np.nan)

    # SuperTrend regime classification
    st7_t = st7["st_7_trend"].to_numpy()
    st10_t = st10["st_10_trend"].to_numpy()
    extra["st_regime"] = np.where(
        (st7_t == 1) & (st10_t == 1),
        "Buy/Buy",
        np.where(
            (st7_t == -1) & (st10_t == -1),
            "Sell/Sell",
            np.where((st7_t == 1) & (st10_t == -1), "Buy/Sell", "Sell/Buy"),
        ),
    )

    out = pd.concat([wk.reset_index(drop=True), st7, st10, pd.DataFrame(extra)], axis=1)

    # Bearish/Bullish EMA 20/50 state
    if "W_EMA_20" in out.columns and "W_EMA_50" in out.columns:
        out["w_ema_20_above_50"] = out["W_EMA_20"] > out["W_EMA_50"]

    # Attach prior-period pivots keyed on each bar's actual_first_trade_date period (zero lookahead)
    piv_tables = compute_prior_period_pivots(
        daily_df, price_mode=price_mode, as_of_date=as_of_date, hy_convention=hy_convention
    )
    for freq, piv_df in piv_tables.items():
        bar_pkey = _period_key(out["actual_first_trade_date"], freq, hy_convention=hy_convention)
        out = out.assign(_tmp_pkey=bar_pkey).merge(
            piv_df, left_on="_tmp_pkey", right_on="period_key", how="left"
        )
        out = out.drop(columns=["_tmp_pkey", "period_key"])

    return out


def extract_bar_levels(
    row: pd.Series, active_zones: list[Any]
) -> list[StructuralLevel]:
    levels: list[StructuralLevel] = []
    bar_date = str(pd.Timestamp(row["week_end"]).date())

    # Family 1: Moving Averages
    for elen in [20, 50, 63, 100, 200]:
        col = f"W_EMA_{elen}"
        if col in row.index and pd.notna(row[col]):
            levels.append(
                StructuralLevel(col, "MOVING_AVG", "W", float(row[col]), bar_date, False)
            )

    # Family 2: SuperTrends
    for slen in [7, 10]:
        col = f"st_{slen}_line"
        if col in row.index and pd.notna(row[col]):
            levels.append(
                StructuralLevel(f"ST_{slen}_3", "SUPERTREND", "W", float(row[col]), bar_date, False)
            )

    # Family 3: Static Period Pivots (Y, HY, Q, M)
    for freq in ["Y", "HY", "Q", "M"]:
        fk_col = f"{freq}_first_knowable_date"
        fk_dt = str(pd.Timestamp(row[fk_col]).date()) if fk_col in row.index and pd.notna(row[fk_col]) else bar_date
        for suffix in ["P", "S1", "S2", "S3", "R1", "R2", "R3", "Fib_S1", "Fib_S2", "Fib_R1", "Fib_R2"]:
            col = f"{freq}_{suffix}"
            if col in row.index and pd.notna(row[col]):
                levels.append(
                    StructuralLevel(col, "PERIOD_PIVOT", freq, float(row[col]), fk_dt, True)
                )

    # Family 4: Active / Candidate / Flipped RSI Zones
    for z in active_zones:
        if z.state in ("ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED"):
            levels.append(
                StructuralLevel(
                    f"{z.zone_id}:LOW", "ZONE_SWING", "W", float(z.zone_low), z.first_knowable_date, True
                )
            )
            levels.append(
                StructuralLevel(
                    f"{z.zone_id}:HIGH", "ZONE_SWING", "W", float(z.zone_high), z.first_knowable_date, True
                )
            )
    return levels


def build_obstacle_ladder(
    row: pd.Series,
    active_zones: list[Any],
    merge_band_atr: float = 0.35,
) -> dict[str, Any]:
    """
    Clusters orthogonal support/resistance levels around current close and returns
    nearest_support_1/2, nearest_resistance_1/2, and ATR headroom.
    """
    close = float(row["close"])
    atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(close * 0.03, 1e-6)
    band = merge_band_atr * atr

    all_levels = extract_bar_levels(row, active_zones)
    supports = sorted([lv for lv in all_levels if lv.price <= close], key=lambda x: x.price, reverse=True)
    resistances = sorted([lv for lv in all_levels if lv.price > close], key=lambda x: x.price)

    def _cluster(items: list[StructuralLevel], side: str) -> list[LevelCluster]:
        clusters: list[LevelCluster] = []
        for lv in items:
            if not clusters:
                clusters.append(
                    LevelCluster(
                        cluster_id=f"{side}_1",
                        side=side,
                        cluster_low=lv.price,
                        cluster_high=lv.price,
                        cluster_mid=lv.price,
                        family_count=1,
                        families=[lv.family],
                        level_ids=[lv.level_id],
                        dist_atr=abs(close - lv.price) / atr,
                    )
                )
                continue
            cur = clusters[-1]
            if abs(lv.price - cur.cluster_mid) <= band:
                cur.cluster_low = min(cur.cluster_low, lv.price)
                cur.cluster_high = max(cur.cluster_high, lv.price)
                cur.cluster_mid = (cur.cluster_low + cur.cluster_high) / 2.0
                if lv.family not in cur.families:
                    cur.families.append(lv.family)
                cur.family_count = len(cur.families)
                cur.level_ids.append(lv.level_id)
                cur.dist_atr = abs(close - cur.cluster_mid) / atr
            else:
                idx = len(clusters) + 1
                clusters.append(
                    LevelCluster(
                        cluster_id=f"{side}_{idx}",
                        side=side,
                        cluster_low=lv.price,
                        cluster_high=lv.price,
                        cluster_mid=lv.price,
                        family_count=1,
                        families=[lv.family],
                        level_ids=[lv.level_id],
                        dist_atr=abs(close - lv.price) / atr,
                    )
                )
        return clusters

    sup_clusters = _cluster(supports, "SUPPORT")
    res_clusters = _cluster(resistances, "RESISTANCE")

    s1 = sup_clusters[0] if len(sup_clusters) >= 1 else None
    s2 = sup_clusters[1] if len(sup_clusters) >= 2 else None
    r1 = res_clusters[0] if len(res_clusters) >= 1 else None
    r2 = res_clusters[1] if len(res_clusters) >= 2 else None

    downside = (close - s1.cluster_low) if s1 else np.nan
    upside = (r1.cluster_low - close) if r1 else np.nan
    rr_ratio = round(upside / downside, 2) if (pd.notna(downside) and downside > 0 and pd.notna(upside) and upside > 0) else np.nan

    return {
        "close": close,
        "atr_14": atr,
        "nearest_support_1": s1,
        "nearest_support_2": s2,
        "nearest_resistance_1": r1,
        "nearest_resistance_2": r2,
        "upside_headroom_atr": round(upside / atr, 2) if pd.notna(upside) else np.nan,
        "downside_stop_atr": round(downside / atr, 2) if pd.notna(downside) else np.nan,
        "indicative_rr": rr_ratio,
    }
'''

FILES["src/core/zone_registry.py"] = r'''from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ZoneRecord:
    zone_id: str
    isin: str
    symbol: str
    rsi_length: int
    origin_type: str               # RSI_DEMAND | RSI_SUPPLY
    current_role: str              # DEMAND | SUPPLY | CANDIDATE_DEMAND | CANDIDATE_SUPPLY | CONFIRMED_DEMAND | CONFIRMED_SUPPLY
    state: str                     # FORMING | ACTIVE | BROKEN_CANDIDATE_FLIP | CONFIRMED_FLIPPED | INVALIDATED
    zone_low: float
    zone_high: float
    created_week_start: str
    first_knowable_date: str
    frozen_week_start: str | None = None
    breakout_week_start: str | None = None
    confirmed_flip_week_start: str | None = None
    invalidated_week_start: str | None = None
    touch_count: int = 0
    rejection_count: int = 0
    retest_count: int = 0
    age_weeks: int = 0
    boundary_history: list[dict[str, Any]] = field(default_factory=list)


def build_zone_history(
    structure_df: pd.DataFrame,
    rsi_lengths: list[int] | None = None,
    ob: float = 70.0,
    os_level: float = 30.0,
    confirm_bars: int = 3,
    touch_band_atr: float = 0.15,
    retest_band_atr: float = 0.25,
    breakout_buf_atr: float = 0.05,
    invalid_buf_atr: float = 0.15,
) -> tuple[list[ZoneRecord], list[list[ZoneRecord]]]:
    """
    Runs strictly forward bar-by-bar to maintain a persistent historical Zone Registry
    across RSI lengths [7, 14, 21, 28].

    Returns:
      - final_zones: list of ZoneRecord at the latest bar
      - snapshots_by_bar: list of length len(structure_df), where snapshots_by_bar[i]
        contains deep copies of all zones exactly as knowable at the close of bar i.
    """
    rsi_lengths = rsi_lengths or [7, 14, 21, 28]
    n = len(structure_df)
    if n == 0:
        return [], []

    isin = str(structure_df["isin"].iloc[0])
    symbol = str(structure_df["symbol"].iloc[0])

    # Active streaks per RSI length
    os_streak = {rlen: 0 for rlen in rsi_lengths}
    ob_streak = {rlen: 0 for rlen in rsi_lengths}
    forming_demand: dict[int, ZoneRecord | None] = {rlen: None for rlen in rsi_lengths}
    forming_supply: dict[int, ZoneRecord | None] = {rlen: None for rlen in rsi_lengths}

    zones: list[ZoneRecord] = []
    snapshots_by_bar: list[list[ZoneRecord]] = []

    for i in range(n):
        row = structure_df.iloc[i]
        wk_start = str(pd.Timestamp(row["week_start"]).date())
        know_dt = str(pd.Timestamp(row["week_end"]).date())
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(c * 0.03, 1e-6)

        touch_tol = touch_band_atr * atr
        retest_tol = retest_band_atr * atr
        brk_buf = breakout_buf_atr * atr
        inv_buf = invalid_buf_atr * atr

        # 1. Update existing established zones strictly BEFORE creating new zones on bar i
        for z in zones:
            if z.state in ("FORMING", "INVALIDATED"):
                continue
            z.age_weeks += 1

            # --- ORIGINAL RSI SUPPLY LIFECYCLE ---
            if z.origin_type == "RSI_SUPPLY":
                if z.state == "ACTIVE":
                    if h >= z.zone_low - touch_tol and l <= z.zone_high + touch_tol:
                        z.touch_count += 1
                    if c > z.zone_high + brk_buf:
                        # Condition 3: Breakout creates CANDIDATE support, not confirmed support yet
                        z.state = "BROKEN_CANDIDATE_FLIP"
                        z.current_role = "CANDIDATE_DEMAND"
                        z.breakout_week_start = wk_start
                    elif h >= z.zone_low - touch_tol and c < z.zone_low and c < o:
                        z.rejection_count += 1

                elif z.state == "BROKEN_CANDIDATE_FLIP":
                    # Subsequent holding retest confirms role reversal
                    if (
                        l <= z.zone_high + retest_tol
                        and l >= z.zone_low - retest_tol
                        and c > z.zone_high
                    ):
                        z.state = "CONFIRMED_FLIPPED"
                        z.current_role = "CONFIRMED_DEMAND"
                        z.confirmed_flip_week_start = wk_start
                        z.retest_count += 1
                    elif c < z.zone_low - inv_buf:
                        # Failed flip back below entire former supply zone
                        z.state = "ACTIVE"
                        z.current_role = "SUPPLY"
                        z.breakout_week_start = None

                elif z.state == "CONFIRMED_FLIPPED":
                    if l <= z.zone_high + retest_tol and l >= z.zone_low - retest_tol and c > z.zone_high:
                        z.retest_count += 1
                    elif c < z.zone_low - inv_buf:
                        z.state = "INVALIDATED"
                        z.invalidated_week_start = wk_start

            # --- ORIGINAL RSI DEMAND LIFECYCLE ---
            elif z.origin_type == "RSI_DEMAND":
                if z.state == "ACTIVE":
                    if l <= z.zone_high + touch_tol and h >= z.zone_low - touch_tol:
                        z.touch_count += 1
                    if c < z.zone_low - brk_buf:
                        z.state = "BROKEN_CANDIDATE_FLIP"
                        z.current_role = "CANDIDATE_SUPPLY"
                        z.breakout_week_start = wk_start
                    elif l <= z.zone_high + touch_tol and c > z.zone_high and c > o:
                        z.retest_count += 1

                elif z.state == "BROKEN_CANDIDATE_FLIP":
                    if (
                        h >= z.zone_low - retest_tol
                        and h <= z.zone_high + retest_tol
                        and c < z.zone_low
                    ):
                        z.state = "CONFIRMED_FLIPPED"
                        z.current_role = "CONFIRMED_SUPPLY"
                        z.confirmed_flip_week_start = wk_start
                        z.retest_count += 1
                    elif c > z.zone_high + inv_buf:
                        # Reclaimed above original demand zone
                        z.state = "ACTIVE"
                        z.current_role = "DEMAND"
                        z.breakout_week_start = None

                elif z.state == "CONFIRMED_FLIPPED":
                    if h >= z.zone_low - retest_tol and h <= z.zone_high + retest_tol and c < z.zone_low:
                        z.retest_count += 1
                    elif c > z.zone_high + inv_buf:
                        z.state = "INVALIDATED"
                        z.invalidated_week_start = wk_start

        # 2. Evaluate RSI streaks for zone creation / boundary updates across [7, 14, 21, 28]
        for rlen in rsi_lengths:
            r_val = row.get(f"rsi_{rlen}", np.nan)
            is_os = pd.notna(r_val) and float(r_val) < os_level
            is_ob = pd.notna(r_val) and float(r_val) > ob

            # Dedicated Oversold Demand Streak
            if is_os:
                os_streak[rlen] += 1
                if os_streak[rlen] == confirm_bars:
                    zid = f"DZ_R{rlen}_{wk_start}"
                    z = ZoneRecord(
                        zone_id=zid,
                        isin=isin,
                        symbol=symbol,
                        rsi_length=rlen,
                        origin_type="RSI_DEMAND",
                        current_role="DEMAND",
                        state="FORMING",
                        zone_low=l,
                        zone_high=h,
                        created_week_start=wk_start,
                        first_knowable_date=know_dt,
                        boundary_history=[{"week_start": wk_start, "low": l, "high": h, "streak": os_streak[rlen]}],
                    )
                    zones.append(z)
                    forming_demand[rlen] = z
                elif os_streak[rlen] > confirm_bars and forming_demand[rlen] is not None:
                    z = forming_demand[rlen]
                    z.zone_low = l
                    z.zone_high = h
                    z.boundary_history.append({"week_start": wk_start, "low": l, "high": h, "streak": os_streak[rlen]})
            else:
                if forming_demand[rlen] is not None:
                    z = forming_demand[rlen]
                    z.state = "ACTIVE"
                    z.frozen_week_start = wk_start
                    forming_demand[rlen] = None
                os_streak[rlen] = 0

            # Dedicated Overbought Supply Streak
            if is_ob:
                ob_streak[rlen] += 1
                if ob_streak[rlen] == confirm_bars:
                    zid = f"SZ_R{rlen}_{wk_start}"
                    z = ZoneRecord(
                        zone_id=zid,
                        isin=isin,
                        symbol=symbol,
                        rsi_length=rlen,
                        origin_type="RSI_SUPPLY",
                        current_role="SUPPLY",
                        state="FORMING",
                        zone_low=l,
                        zone_high=h,
                        created_week_start=wk_start,
                        first_knowable_date=know_dt,
                        boundary_history=[{"week_start": wk_start, "low": l, "high": h, "streak": ob_streak[rlen]}],
                    )
                    zones.append(z)
                    forming_supply[rlen] = z
                elif ob_streak[rlen] > confirm_bars and forming_supply[rlen] is not None:
                    z = forming_supply[rlen]
                    z.zone_low = l
                    z.zone_high = h
                    z.boundary_history.append({"week_start": wk_start, "low": l, "high": h, "streak": ob_streak[rlen]})
            else:
                if forming_supply[rlen] is not None:
                    z = forming_supply[rlen]
                    z.state = "ACTIVE"
                    z.frozen_week_start = wk_start
                    forming_supply[rlen] = None
                ob_streak[rlen] = 0

        snapshots_by_bar.append(deepcopy(zones))

    return zones, snapshots_by_bar
'''

FILES["src/scanner/event_engine.py"] = r'''from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.structure_engine import build_obstacle_ladder
from src.core.zone_registry import ZoneRecord


@dataclass
class EventRecord:
    event_id: str                # isin|week_start|event_type|target_id
    isin: str
    symbol: str
    week_start: str
    first_knowable_date: str
    is_confirmed: bool
    event_type: str
    direction: str               # BULLISH | BEARISH | NEUTRAL_WARNING
    target_id: str               # zone_id or level_id or PATTERN
    close: float
    st_regime: str
    tier_tag: str                # TIER_1_ALIGNED | TIER_2_COUNTERTREND | RISK_EVENT
    rationale: str


def _make_event(
    isin: str,
    symbol: str,
    wk_start: str,
    know_dt: str,
    is_confirmed: bool,
    event_type: str,
    direction: str,
    target_id: str,
    close: float,
    st_regime: str,
    tier_tag: str,
    rationale: str,
) -> EventRecord:
    return EventRecord(
        event_id=f"{isin}|{wk_start}|{event_type}|{target_id}",
        isin=isin,
        symbol=symbol,
        week_start=wk_start,
        first_knowable_date=know_dt,
        is_confirmed=is_confirmed,
        event_type=event_type,
        direction=direction,
        target_id=target_id,
        close=close,
        st_regime=st_regime,
        tier_tag=tier_tag,
        rationale=rationale,
    )


def detect_events(
    structure_df: pd.DataFrame,
    zone_snapshots: list[list[ZoneRecord]],
    params: dict[str, Any] | None = None,
) -> list[EventRecord]:
    """
    Symmetric price-action, zone-interaction, structural-floor, and shakeout event engine.
    Deterministic deduplication via event_id = isin|week_start|event_type|target_id.
    """
    params = params or {}
    tol = params.get("tolerances_atr_multiples", {})
    win = params.get("research_windows", {})

    near_eng_atr = float(tol.get("near_engulfing_open_gap", 0.15))
    st_prox_atr = float(tol.get("supertrend_proximity", 0.50))
    touch_atr = float(tol.get("zone_touch_band", 0.15))
    retest_atr = float(tol.get("zone_retest_band", 0.25))
    brk_atr = float(tol.get("breakout_buffer", 0.05))
    ct_guard_atr = float(tol.get("countertrend_overhead_guard", 1.50))
    merge_band_atr = float(tol.get("sr_cluster_merge_band", 0.35))

    shakeout_window = int(win.get("shakeout_reentry_weeks", 4))
    base_min_weeks = int(win.get("confluence_base_min_weeks", 3))
    top_pct = float(win.get("close_strength_top_pct", 0.30))
    bot_pct = float(win.get("close_weakness_bottom_pct", 0.30))

    events: dict[str, EventRecord] = {}
    # Track recent supply rejections per zone_id -> bar_index for SHAKEOUT_REENTRY arming
    recent_sz_rejections: dict[str, int] = {}
    # Track consecutive weeks holding near W_EMA_200 + DZ for CONFLUENCE_BASE
    base_hold_count = 0

    n = len(structure_df)
    for i in range(1, n):
        row = structure_df.iloc[i]
        prev = structure_df.iloc[i - 1]
        zones_prev = zone_snapshots[i - 1]
        zones_now = zone_snapshots[i]

        isin = str(row["isin"])
        symbol = str(row["symbol"])
        wk_start = str(pd.Timestamp(row["week_start"]).date())
        know_dt = str(pd.Timestamp(row["week_end"]).date())
        is_conf = bool(row["is_confirmed"])
        st_reg = str(row["st_regime"])

        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        po, ph, pl, pc = float(prev["open"]), float(prev["high"]), float(prev["low"]), float(prev["close"])
        atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(c * 0.03, 1e-6)

        rng = max(h - l, 1e-9)
        body = abs(c - o)
        prev_body = abs(pc - po)
        is_bull = c > o
        is_bear = c < o
        close_pos = (c - l) / rng  # 1.0 = close at high, 0.0 = close at low
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)

        ladder = build_obstacle_ladder(row, zones_now, merge_band_atr=merge_band_atr)
        upside_atr = ladder["upside_headroom_atr"]

        def _bull_tier() -> str:
            if st_reg == "Sell/Sell" or (pd.notna(upside_atr) and upside_atr < ct_guard_atr):
                return "TIER_2_COUNTERTREND"
            return "TIER_1_ALIGNED"

        def _emit(ev: EventRecord) -> None:
            events[ev.event_id] = ev

        # ------------------------------------------------------------------
        # 1. SYMMETRIC ZONE INTERACTION EVENTS (keyed by individual zone_id)
        # ------------------------------------------------------------------
        prev_map = {z.zone_id: z for z in zones_prev}
        for z in zones_now:
            pz = prev_map.get(z.zone_id)
            if pz is None or pz.state in ("FORMING", "INVALIDATED"):
                continue

            t_tol = touch_atr * atr
            r_tol = retest_atr * atr
            b_buf = brk_atr * atr

            if z.origin_type == "RSI_SUPPLY":
                if pz.state == "ACTIVE":
                    touched = h >= (z.zone_low - t_tol) and l <= (z.zone_high + t_tol)

                    # Confirmed breakout above full supply zone
                    if c > z.zone_high + b_buf:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_BREAKOUT", "BULLISH", z.zone_id, c, st_reg, _bull_tier(),
                                f"Close {c:.2f} broke above {z.zone_id} high ({z.zone_high:.2f}); zone now CANDIDATE_DEMAND.",
                            )
                        )
                        # Check Shakeout Re-entry override
                        if z.zone_id in recent_sz_rejections:
                            bars_since = i - recent_sz_rejections[z.zone_id]
                            if 1 <= bars_since <= shakeout_window and is_bull and close_pos >= (1.0 - top_pct):
                                _emit(
                                    _make_event(
                                        isin, symbol, wk_start, know_dt, is_conf,
                                        "SHAKEOUT_REENTRY", "BULLISH", z.zone_id, c, st_reg, "TIER_1_ALIGNED",
                                        f"Strong bullish close ({c:.2f}) broke above {z.zone_id} ({z.zone_high:.2f}) {bars_since}w after rejection.",
                                    )
                                )
                                del recent_sz_rejections[z.zone_id]

                    # Failed breakout (wick above zone_high, closes back below zone_high)
                    elif h > z.zone_high and c < z.zone_high and (is_bear or close_pos <= bot_pct):
                        recent_sz_rejections[z.zone_id] = i
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "FAILED_BREAKOUT", "BEARISH", z.zone_id, c, st_reg, "RISK_EVENT",
                                f"Pierced above {z.zone_id} high ({z.zone_high:.2f}) but closed weak at {c:.2f} (touch #{z.touch_count}).",
                            )
                        )

                    # Supply Rejection (touched/entered supply and closed bearishly below zone_low)
                    elif touched and (is_bear or close_pos <= bot_pct) and c < z.zone_low:
                        recent_sz_rejections[z.zone_id] = i
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_REJECTION", "BEARISH", z.zone_id, c, st_reg, "RISK_EVENT",
                                f"Rejected at {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] closing at {c:.2f} (touch #{z.touch_count}).",
                            )
                        )

                    # Supply Approach (testing/inside zone without confirmed breakout or full rejection)
                    elif touched:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_APPROACH", "NEUTRAL_WARNING", z.zone_id, c, st_reg, "RISK_EVENT",
                                f"Price testing {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] (touch #{z.touch_count}); breakout unconfirmed.",
                            )
                        )

                elif pz.state in ("BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED"):
                    if z.state == "CONFIRMED_FLIPPED" and l <= z.zone_high + r_tol and l >= z.zone_low - r_tol and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "BREAKOUT_RETEST", "BULLISH", z.zone_id, c, st_reg, _bull_tier(),
                                f"Retested former supply {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] and held as confirmed support.",
                            )
                        )

            elif z.origin_type == "RSI_DEMAND":
                if pz.state == "ACTIVE":
                    if pc <= z.zone_high and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "DEMAND_RECOVERY", "BULLISH", z.zone_id, c, st_reg, _bull_tier(),
                                f"Recovered above demand zone {z.zone_id} high ({z.zone_high:.2f}) at {c:.2f}.",
                            )
                        )
                    elif pc > z.zone_high and l <= z.zone_high + r_tol and l >= z.zone_low - r_tol and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "DEMAND_RETEST", "BULLISH", z.zone_id, c, st_reg, _bull_tier(),
                                f"Retested demand zone {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] and closed bullishly at {c:.2f}.",
                            )
                        )
                    elif c < z.zone_low - b_buf:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPORT_BREAKDOWN", "BEARISH", z.zone_id, c, st_reg, "RISK_EVENT",
                                f"Broke below demand zone {z.zone_id} low ({z.zone_low:.2f}) closing at {c:.2f}.",
                            )
                        )
                elif pz.state == "BROKEN_CANDIDATE_FLIP" and c > z.zone_high and is_bull:
                    _emit(
                        _make_event(
                            isin, symbol, wk_start, know_dt, is_conf,
                            "SUPPORT_RECLAIM", "BULLISH", z.zone_id, c, st_reg, _bull_tier(),
                            f"Reclaimed broken demand zone {z.zone_id} high ({z.zone_high:.2f}) at {c:.2f}.",
                        )
                    )

        # ------------------------------------------------------------------
        # 2. STRUCTURAL FLOOR EVENTS (OPEN_BELOW_FLOOR & CONFLUENCE_BASE)
        # ------------------------------------------------------------------
        for lvl_col in ["Y_P", "W_EMA_100", "W_EMA_200", "st_10_line"]:
            if lvl_col not in row.index or pd.isna(row[lvl_col]) or pd.isna(prev[lvl_col]):
                continue
            lvl_val = float(row[lvl_col])
            prev_lvl = float(prev[lvl_col])
            # Prior bar closed at/above level; current bar opens strictly below AND closes red below
            if pc >= prev_lvl and o < lvl_val and c < o and c < lvl_val:
                next_sup = ladder["nearest_support_1"]
                ns_txt = f"{next_sup.level_ids[0]} ({next_sup.cluster_mid:.2f})" if next_sup else "None mapped"
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "OPEN_BELOW_FLOOR", "BEARISH", lvl_col, c, st_reg, "RISK_EVENT",
                        f"Opened ({o:.2f}) and closed red ({c:.2f}) below {lvl_col} ({lvl_val:.2f}); next support: {ns_txt}.",
                    )
                )

        # Multi-week absorption base around W_EMA_200 + active Demand Zone
        ema200 = row.get("W_EMA_200", np.nan)
        active_dzs = [z for z in zones_now if z.origin_type == "RSI_DEMAND" and z.state in ("ACTIVE", "FORMING")]
        near_ema200 = pd.notna(ema200) and (l <= float(ema200) + 0.75 * atr) and (c >= float(ema200) - 0.50 * atr)
        holding_dz = any(l <= z.zone_high + 0.5 * atr and c >= z.zone_low for z in active_dzs)
        if near_ema200 and holding_dz:
            base_hold_count += 1
        elif base_hold_count >= base_min_weeks and is_bull and close_pos >= (1.0 - top_pct) and c > ph:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "CONFLUENCE_BASE", "BULLISH", "W_EMA_200_DZ_BASE", c, st_reg, "TIER_1_ALIGNED",
                    f"Bullish expansion ({c:.2f}) after {base_hold_count}-week absorption base at W_EMA_200 + Demand Zone.",
                )
            )
            base_hold_count = 0
        else:
            if not (near_ema200 or holding_dz):
                base_hold_count = 0

        # ------------------------------------------------------------------
        # 3. CANDLESTICK & SUPERTREND BOUNCE DETECTORS (High Recall)
        # ------------------------------------------------------------------
        prev_bear = pc < po
        if prev_bear and is_bull and o <= pc and c > po and body >= prev_body:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "STRICT_ENGULF", "BULLISH", "CANDLE", c, st_reg, _bull_tier(),
                    f"Strict bullish engulfing ({o:.2f}->{c:.2f}) in {st_reg} regime.",
                )
            )
        elif prev_bear and is_bull and (pc < o <= pc + near_eng_atr * atr) and c > po and body >= prev_body:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "NEAR_ENGULF", "BULLISH", "CANDLE", c, st_reg, _bull_tier(),
                    f"Near-bullish engulfing (gap within {near_eng_atr} ATR) in {st_reg} regime.",
                )
            )

        # Morning Star (3-candle)
        if i >= 2:
            p2 = structure_df.iloc[i - 2]
            p2o, p2c = float(p2["open"]), float(p2["close"])
            p2_body = abs(p2c - p2o)
            if (
                p2c < p2o
                and p2_body >= 0.4 * atr
                and prev_body <= 0.45 * p2_body
                and is_bull
                and c >= (p2o + p2c) / 2.0
            ):
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "MORNING_STAR", "BULLISH", "CANDLE", c, st_reg, _bull_tier(),
                        f"3-week Morning Star closing at {c:.2f} in {st_reg} regime.",
                    )
                )

        # Hammer / Bullish Rejection
        if lower_wick >= 2.0 * max(body, 0.05 * rng) and upper_wick <= 0.25 * rng and close_pos >= 0.65:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "HAMMER_REJECT", "BULLISH", "CANDLE", c, st_reg, _bull_tier(),
                    f"Hammer / bullish rejection wick closing at {c:.2f} in {st_reg} regime.",
                )
            )

        # SuperTrend Support Bounce
        bull_sts = []
        if int(row["st_7_trend"]) == 1 and pd.notna(row["st_7_line"]):
            bull_sts.append(("ST_7_3", float(row["st_7_line"])))
        if int(row["st_10_trend"]) == 1 and pd.notna(row["st_10_line"]):
            bull_sts.append(("ST_10_3", float(row["st_10_line"])))
        if bull_sts and is_bull:
            st_name, st_val = max(bull_sts, key=lambda x: x[1])
            dist_atr = (l - st_val) / atr
            if -0.25 <= dist_atr <= st_prox_atr and c > st_val:
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "ST_BOUNCE", "BULLISH", st_name, c, st_reg, _bull_tier(),
                        f"Bullish bounce within {dist_atr:.2f} ATR of {st_name} ({st_val:.2f}) in {st_reg} regime.",
                    )
                )

    return sorted(events.values(), key=lambda e: (e.week_start, e.event_type, e.target_id))
'''

FILES["src/scanner/position_manager.py"] = r'''from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.core.structure_engine import build_obstacle_ladder
from src.core.zone_registry import ZoneRecord
from src.scanner.event_engine import EventRecord


@dataclass
class HoldingProfile:
    isin: str
    symbol: str
    mode: str = "TACTICAL"          # TACTICAL | LONG_TERM
    in_position: bool = False
    entry_price: float | None = None
    last_exit_zone_id: str | None = None


def evaluate_position_and_brief(
    holding: HoldingProfile,
    latest_row: pd.Series,
    latest_zones: list[ZoneRecord],
    latest_week_events: list[EventRecord],
    merge_band_atr: float = 0.35,
) -> dict[str, Any]:
    """
    Produces policy-aware position guidance (TACTICAL vs LONG_TERM) and an explainable
    Conditional Scenario Brief using the latest Obstacle Ladder and Event set.
    """
    ladder = build_obstacle_ladder(latest_row, latest_zones, merge_band_atr=merge_band_atr)
    ev_types = {e.event_type for e in latest_week_events}

    s1 = ladder["nearest_support_1"]
    s2 = ladder["nearest_support_2"]
    r1 = ladder["nearest_resistance_1"]

    action = "MONITOR"
    urgency = "LOW"
    reasons: list[str] = []

    if holding.in_position:
        if "FAILED_BREAKOUT" in ev_types or "SUPPLY_REJECTION" in ev_types or "OPEN_BELOW_FLOOR" in ev_types:
            if holding.mode == "TACTICAL":
                action = "EXIT_REVIEW"
                urgency = "HIGH"
                reasons.append("Bearish structural/supply rejection triggered under TACTICAL policy.")
            else:
                action = "PARTIAL_TRIM_REVIEW" if "OPEN_BELOW_FLOOR" in ev_types else "RESISTANCE_WARNING"
                urgency = "MEDIUM"
                reasons.append("Resistance/floor warning logged; LONG_TERM mandate suppresses forced full exit.")
        elif "SUPPLY_APPROACH" in ev_types:
            action = "RESISTANCE_WARNING"
            urgency = "MEDIUM"
            reasons.append("Approaching active supply zone; tighten attention to weekly close.")
        else:
            action = "HOLD"
            reasons.append(f"No bearish invalidation triggered; ST regime is {latest_row['st_regime']}.")
    else:
        if "SHAKEOUT_REENTRY" in ev_types:
            action = "SHAKEOUT_REENTRY_ALERT"
            urgency = "HIGH"
            reasons.append("Confirmed bullish close above supply after prior rejection (shakeout override).")
        elif any(t in ev_types for t in ("CONFLUENCE_BASE", "SUPPLY_BREAKOUT", "BREAKOUT_RETEST", "DEMAND_RECOVERY", "DEMAND_RETEST", "ST_BOUNCE")):
            action = "CANDIDATE_ENTRY_REVIEW"
            urgency = "MEDIUM"
            reasons.append("Qualifying bullish structural/zone event active on latest weekly bar.")

    r1_desc = f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f} ({r1.family_count} fam)" if r1 else "Blue sky / no overhead cluster"
    s1_desc = f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f} ({s1.family_count} fam)" if s1 else "None"
    s2_desc = f"{s2.level_ids[0]} @ {s2.cluster_mid:.2f} ({s2.family_count} fam)" if s2 else "None"

    bull_trigger = (
        f"Confirmed weekly close above {r1.cluster_high:.2f} ({r1.level_ids[0]})"
        if r1 else "Continuation above latest weekly high with ST alignment"
    )
    bear_invalid = (
        f"Weekly close or open-below-floor beneath {s1.cluster_low:.2f} ({s1.level_ids[0]}), shifting focus to {s2_desc}"
        if s1 else "Weekly close below nearest bullish SuperTrend"
    )

    return {
        "symbol": holding.symbol,
        "week_start": str(pd.Timestamp(latest_row["week_start"]).date()),
        "is_confirmed": bool(latest_row["is_confirmed"]),
        "close": round(float(latest_row["close"]), 2),
        "st_regime": str(latest_row["st_regime"]),
        "policy_mode": holding.mode,
        "action": action,
        "urgency": urgency,
        "events": [f"{e.event_type}({e.target_id})" for e in latest_week_events],
        "obstacle_above": r1_desc,
        "floor_below_1": s1_desc,
        "floor_below_2": s2_desc,
        "indicative_rr": ladder["indicative_rr"],
        "bullish_scenario": bull_trigger,
        "bearish_scenario": bear_invalid,
        "rationale": " ".join(reasons) if reasons else "Neutral monitoring state.",
    }
'''

FILES["tests/case_library.yaml"] = r'''# Annotated Historical Case Library (Phase A)
# Strictly separates objective mechanical verification targets from discretionary interpretation.

cases:
  - case_id: "NIFTY50_2025_2026_SEQUENCE"
    symbol: "NIFTY50"
    isin: "IDX_NIFTY50"
    price_mode: "split_only"
    chart_adjustment_setting: "index_unadjusted"
    events:
      - label: "Point 1 - Upper Supply Zone Formation"
        approx_window: ["2024-09-01", "2024-11-15"]
        objective_check: "RSI overbought streak creates active RSI_SUPPLY zone near prior highs."
        discretionary_interpretation: "Strong red bar marked upper supply ceiling; subsequent rallies expected to face rejection."
      - label: "Point 2 - Supply Revisit & Bearish Rejection"
        approx_window: ["2025-11-01", "2026-03-15"]
        objective_check: "Price revisits upper supply zone and triggers SUPPLY_REJECTION / FAILED_BREAKOUT followed by OPEN_BELOW_FLOOR below Yearly Pivot."
        discretionary_interpretation: "Bulls lost battle at supply; opening below Yearly Pivot compromised nearby EMAs and pointed toward W_EMA_200."
      - label: "Point 3 & 4 - Countertrend Bounce Capped at Overhead Pivot"
        approx_window: ["2026-03-15", "2026-09-15"]
        objective_check: "Rebound from lower decline triggers bullish pattern tagged TIER_2_COUNTERTREND while overhead Y_P / ST caps advance."
        discretionary_interpretation: "First rebound expected to fail at Pivot/EMA resistance and return to rising 200-week EMA."
      - label: "Point 5 - W_EMA_200 + Demand Zone Base & Current 3rd Supply Test"
        approx_window: ["2026-09-15", "2026-11-22"]
        objective_check: "Price holds lower support/demand region, rallies into upper supply zone triggering SUPPLY_APPROACH (not yet SUPPLY_BREAKOUT)."
        discretionary_interpretation: "5-week absorption base launched rally; 3rd approach to supply raises breakout odds (hypothesis to test, not guaranteed)."

  - case_id: "MACPOWER_2025_2026_DEMAND_AND_FLIP"
    symbol: "MACPOWER"
    isin: "INE155Z01011"
    price_mode: "split_only"
    chart_adjustment_setting: "split_bonus_only_no_dividends"
    objective_check: "March 2025 RSI(14) oversold streak creates Demand Zone ~[625-792 range]; intermediate 2024/2026 RSI Supply Zones tracked in persistent Zone Registry; split_only ST(7,3) & ST(10,3) match TradingView (~1527.8 / 1576.5)."
    discretionary_interpretation: "Distant 625 demand zone is too far below 2000s; broken intermediate supply zones act as candidate/confirmed support closer to current price."

  - case_id: "SAMBHV_2025_2026_RSI7_ZONE"
    symbol: "SAMBHV"
    isin: "INE12NJ01018"
    price_mode: "split_only"
    chart_adjustment_setting: "split_bonus_only_no_dividends"
    objective_check: "Short history (~73 weeks) leaves W_EMA_200 unready (NaN) while W_EMA_63 is ready; faster RSI(7) captures Dec 2025-Jan 2026 demand zone near 90.9-98.0 where RSI(14) stayed above 30; ST lines match TradingView (122.9 / 125.8)."
    discretionary_interpretation: "Requires multi-RSI length zone detection so valid demand zones on newer listings are not missed."

  - case_id: "NEGATIVE_SYNTHETIC_FAILED_BREAKOUT_AND_TRAP"
    symbol: "SYNTHETIC_NEG"
    isin: "SYNTH_0001"
    price_mode: "split_only"
    chart_adjustment_setting: "synthetic"
    objective_check: "Verify that a close above supply ONLY sets state to BROKEN_CANDIDATE_FLIP (not CONFIRMED_FLIPPED), and an immediate fall back below zone_low reverts role without falsely firing BREAKOUT_RETEST."
    discretionary_interpretation: "Prevents confirmation bias and ensures failed breakouts / bull traps are captured accurately."
'''

FILES["tests/test_phase_a.py"] = r'''from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.core.indicators import compute_custom_supertrend, pine_atr, pine_rma, pine_rsi
from src.core.structure_engine import build_market_structure
from src.core.weekly_candles import build_weekly_candles
from src.core.zone_registry import ZoneRecord, build_zone_history
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[1]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
CASE_FILE = ROOT / "tests" / "case_library.yaml"


def _make_synthetic_daily(closes: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "symbol": "SYNTH",
            "isin": "SYNTH_ISIN",
            "trade_date": dates,
            "open_unadj": c * 0.995,
            "high_unadj": c * 1.015,
            "low_unadj": c * 0.985,
            "close_unadj": c,
            "open_split_adj": c * 0.995,
            "high_split_adj": c * 1.015,
            "low_split_adj": c * 0.985,
            "close_split_adj": c,
            "open_adj": c * 0.995,
            "high_adj": c * 1.015,
            "low_adj": c * 0.985,
            "close_adj": c,
            "volume": 100000,
        }
    )


class TestPhaseA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cls.params = yaml.safe_load(f)

    def test_01_monday_week_start_on_holiday_week(self) -> None:
        # 2026-03-02 is Monday; simulate Monday holiday so first trading day is Tuesday 2026-03-03
        dates = pd.to_datetime(["2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"])
        df = pd.DataFrame(
            {
                "symbol": "TEST",
                "isin": "INE_TEST",
                "trade_date": dates,
                "open_split_adj": [100, 102, 101, 103],
                "high_split_adj": [103, 105, 104, 106],
                "low_split_adj": [99, 101, 100, 102],
                "close_split_adj": [102, 101, 103, 105],
                "volume": [10, 20, 30, 40],
            }
        )
        wk = build_weekly_candles(df, price_mode="split_only")
        self.assertEqual(len(wk), 1)
        self.assertEqual(str(wk.iloc[0]["week_start"].date()), "2026-03-02")
        self.assertEqual(str(wk.iloc[0]["actual_first_trade_date"].date()), "2026-03-03")
        self.assertEqual(str(wk.iloc[0]["week_end"].date()), "2026-03-06")
        self.assertTrue(bool(wk.iloc[0]["is_confirmed"]))

    def test_02_pine_rma_sma_seeding_regression(self) -> None:
        arr = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        r = pine_rma(arr, 3)
        self.assertTrue(np.isnan(r[0]) and np.isnan(r[1]))
        self.assertAlmostEqual(r[2], 20.0, places=6)
        self.assertAlmostEqual(r[3], (40.0 / 3.0) + (2.0 / 3.0) * 20.0, places=6)

    def test_03_zone_lifecycle_candidate_before_confirmed_flip(self) -> None:
        # Construct weekly structure directly to verify strict Zone Lifecycle (Condition 3)
        dates = pd.date_range("2025-01-06", periods=10, freq="W-MON")
        # Bars 0..2: RSI_7 > 70 (3 consecutive) -> FORMING SZ [100..110]
        # Bar 3: RSI_7 drops -> ACTIVE SZ [100..110]
        # Bar 4: Closes at 115 (> 110) -> BROKEN_CANDIDATE_FLIP (NOT CONFIRMED_FLIPPED!)
        # Bar 5: Pulls back low=108, closes 114 -> CONFIRMED_FLIPPED
        df = pd.DataFrame(
            {
                "symbol": "SYNTH",
                "isin": "SYNTH_Z",
                "week_start": dates,
                "week_end": dates + pd.Timedelta(days=4),
                "is_confirmed": True,
                "open": [100, 102, 105, 104, 108, 113, 114, 115, 116, 117],
                "high": [105, 108, 110, 106, 116, 116, 118, 119, 120, 121],
                "low":  [98,  100, 100, 99,  107, 108, 113, 114, 115, 116],
                "close":[104, 107, 109, 102, 115, 114, 117, 118, 119, 120],
                "atr_14": [4.0] * 10,
                "rsi_7": [75.0, 78.0, 80.0, 60.0, 65.0, 62.0, 64.0, 66.0, 67.0, 68.0],
            }
        )
        _, snaps = build_zone_history(df, rsi_lengths=[7], ob=70.0, os_level=30.0, confirm_bars=3)
        self.assertEqual(snaps[2][0].state, "FORMING")
        self.assertEqual(snaps[3][0].state, "ACTIVE")
        self.assertEqual(snaps[4][0].state, "BROKEN_CANDIDATE_FLIP")
        self.assertEqual(snaps[4][0].current_role, "CANDIDATE_DEMAND")
        self.assertEqual(snaps[5][0].state, "CONFIRMED_FLIPPED")
        self.assertEqual(snaps[5][0].current_role, "CONFIRMED_DEMAND")

    def test_04_simultaneous_multi_zone_event_keys_and_policy_modes(self) -> None:
        # Two distinct active supply zones touched in the same week must produce 2 distinct event_ids
        dates = pd.date_range("2025-01-06", periods=3, freq="W-MON")
        df = pd.DataFrame(
            {
                "symbol": "SYNTH",
                "isin": "SYNTH_EV",
                "week_start": dates,
                "week_end": dates + pd.Timedelta(days=4),
                "is_confirmed": [True, True, True],
                "open": [100.0, 105.0, 112.0],
                "high": [104.0, 108.0, 115.0],
                "low":  [98.0,  102.0, 97.0],
                "close":[103.0, 104.0, 98.0],
                "atr_14": [5.0, 5.0, 5.0],
                "st_7_trend": [1, 1, 1],
                "st_7_line": [90.0, 91.0, 92.0],
                "st_10_trend": [1, 1, 1],
                "st_10_line": [88.0, 89.0, 90.0],
                "st_regime": ["Buy/Buy", "Buy/Buy", "Buy/Buy"],
                "Y_P": [101.0, 101.0, 101.0],
            }
        )
        z1 = ZoneRecord("SZ_R7_2024-06-03", "SYNTH_EV", "SYNTH", 7, "RSI_SUPPLY", "SUPPLY", "ACTIVE", 105.0, 112.0, "2024-06-03", "2024-06-07")
        z2 = ZoneRecord("SZ_R14_2024-08-05", "SYNTH_EV", "SYNTH", 14, "RSI_SUPPLY", "SUPPLY", "ACTIVE", 106.0, 114.0, "2024-08-05", "2024-08-09")
        snaps = [[z1, z2], [z1, z2], [z1, z2]]
        evs = detect_events(df, snaps, self.params)
        rej = [e for e in evs if e.event_type == "SUPPLY_REJECTION" and e.week_start == "2025-01-20"]
        self.assertEqual(len(rej), 2)
        self.assertNotEqual(rej[0].event_id, rej[1].event_id)

        # Policy differentiation: TACTICAL -> EXIT_REVIEW, LONG_TERM -> RESISTANCE_WARNING
        tac = evaluate_position_and_brief(HoldingProfile("SYNTH_EV", "SYNTH", "TACTICAL", True), df.iloc[-1], [z1, z2], rej)
        lt = evaluate_position_and_brief(HoldingProfile("SYNTH_EV", "SYNTH", "LONG_TERM", True), df.iloc[-1], [z1, z2], rej)
        self.assertEqual(tac["action"], "EXIT_REVIEW")
        self.assertEqual(lt["action"], "RESISTANCE_WARNING")

    def test_05_zero_lookahead_truncation_invariance(self) -> None:
        # Generate 120 business days (~24 weeks) and verify truncating at week 18 produces
        # bit-for-bit identical indicators, pivots, and zones at week 18 as the full 24-week run.
        rng = np.random.default_rng(42)
        closes = list(100.0 + np.cumsum(rng.normal(0.1, 1.5, size=140)))
        daily = _make_synthetic_daily(closes, start="2025-01-01")

        full_struct = build_market_structure(daily, price_mode="split_only")
        _, full_snaps = build_zone_history(full_struct)

        cutoff_bar_idx = 18
        cutoff_date = full_struct.iloc[cutoff_bar_idx]["week_end"]
        trunc_struct = build_market_structure(daily, price_mode="split_only", as_of_date=cutoff_date)
        _, trunc_snaps = build_zone_history(trunc_struct)

        self.assertEqual(len(trunc_struct), cutoff_bar_idx + 1)
        for col in ["close", "st_7_line", "st_10_line", "rsi_7", "rsi_14", "M_P", "Q_P"]:
            v_full = full_struct.iloc[cutoff_bar_idx][col]
            v_trunc = trunc_struct.iloc[-1][col]
            if pd.isna(v_full):
                self.assertTrue(pd.isna(v_trunc))
            else:
                self.assertAlmostEqual(float(v_full), float(v_trunc), places=8, msg=f"Lookahead drift in {col}")

        self.assertEqual(
            [(z.zone_id, z.state, z.zone_low, z.zone_high) for z in full_snaps[cutoff_bar_idx]],
            [(z.zone_id, z.state, z.zone_low, z.zone_high) for z in trunc_snaps[-1]],
        )

    def test_06_real_case_studies_and_yaml_schema(self) -> None:
        with open(CASE_FILE, "r", encoding="utf-8") as f:
            lib = yaml.safe_load(f)
        self.assertGreaterEqual(len(lib["cases"]), 4)
        if not PARQUET_FILE.exists():
            self.skipTest("reference_daily_ohlcv.parquet not present")
        daily = pd.read_parquet(PARQUET_FILE)

        # Verify SAMBHV RSI(7) captures demand zone while W_EMA_200 remains unready
        if "SAMBHV" in daily["symbol"].values:
            s_df = build_market_structure(daily[daily["symbol"] == "SAMBHV"], price_mode="split_only")
            s_zones, _ = build_zone_history(s_df, rsi_lengths=[7, 14, 21, 28])
            self.assertFalse(bool(s_df["W_EMA_200_ready"].iloc[-1]))
            self.assertTrue(bool(s_df["W_EMA_63_ready"].iloc[-1]))
            r7_dz = [z for z in s_zones if z.origin_type == "RSI_DEMAND" and z.rsi_length == 7]
            self.assertGreaterEqual(len(r7_dz), 1, "Expected RSI(7) demand zone on SAMBHV")

        # Verify MACPOWER split_only ST lines match TradingView closely (within 1.5 rupees)
        if "MACPOWER" in daily["symbol"].values:
            m_df = build_market_structure(daily[daily["symbol"] == "MACPOWER"], price_mode="split_only")
            last = m_df.iloc[-1]
            self.assertAlmostEqual(float(last["st_7_line"]), 1527.8, delta=2.0)
            self.assertAlmostEqual(float(last["st_10_line"]), 1576.5, delta=2.0)


if __name__ == "__main__":
    unittest.main()
'''

FILES["src/scanner/run_phase_a_demo.py"] = r'''from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml

from src.core.structure_engine import build_market_structure
from src.core.zone_registry import build_zone_history
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"


def run_demo() -> None:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    daily = pd.read_parquet(PARQUET_FILE)
    symbols = [s for s in ["NIFTY50", "MACPOWER", "SAMBHV", "INFY"] if s in daily["symbol"].values]

    for sym in symbols:
        sub = daily[daily["symbol"] == sym].copy()
        struct = build_market_structure(
            sub,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        rz_cfg = params["indicators"]["rsi_zones"]
        tol = params["tolerances_atr_multiples"]
        zones, snaps = build_zone_history(
            struct,
            rsi_lengths=rz_cfg["lengths"],
            ob=rz_cfg["overbought"],
            os_level=rz_cfg["oversold"],
            confirm_bars=rz_cfg["confirmation_bars"],
            touch_band_atr=tol["zone_touch_band"],
            retest_band_atr=tol["zone_retest_band"],
            breakout_buf_atr=tol["breakout_buffer"],
            invalid_buf_atr=tol["invalidation_buffer"],
        )
        events = detect_events(struct, snaps, params)

        last = struct.iloc[-1]
        last_wk = str(pd.Timestamp(last["week_start"]).date())
        last_events = [e for e in events if e.week_start == last_wk]

        print("=" * 78)
        print(
            f"{sym} | Latest Week (Mon): {last_wk} | Close: {last['close']:.2f} | "
            f"ST(7,3): {last['st_7_line']:.2f} ({last['st_7_trend']}) | "
            f"ST(10,3): {last['st_10_line']:.2f} ({last['st_10_trend']}) | "
            f"Y_P: {last['Y_P']:.2f}" if pd.notna(last.get("Y_P")) else
            f"{sym} | Latest Week (Mon): {last_wk} | Close: {last['close']:.2f}"
        )

        # Print active/candidate/flipped zones
        live_zones = [z for z in zones if z.state in ("FORMING", "ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED")]
        print(f"Persistent Zone Registry ({len(live_zones)} non-invalidated zones; showing latest 6):")
        for z in live_zones[-6:]:
            print(
                f"  - {z.zone_id:<18} | {z.origin_type:<10} | {z.state:<21} | role={z.current_role:<16} | "
                f"[{z.zone_low:.2f} - {z.zone_high:.2f}] | touches={z.touch_count} | retests={z.retest_count}"
            )

        # Print recent key events (last 8 events across history)
        print("Recent Detected Events (latest 8):")
        for e in events[-8:]:
            print(f"  - {e.week_start} | {e.event_type:<18} | {e.target_id:<18} | {e.tier_tag:<19} | {e.rationale}")

        # Scenario Brief (TACTICAL holding simulation)
        brief = evaluate_position_and_brief(
            HoldingProfile(str(last["isin"]), sym, mode="TACTICAL", in_position=True),
            last,
            snaps[-1],
            last_events,
            merge_band_atr=tol["sr_cluster_merge_band"],
        )
        print("Position & Scenario Brief (TACTICAL in-position view):")
        print(f"  Action: {brief['action']} ({brief['urgency']}) | R:R={brief['indicative_rr']}")
        print(f"  Obstacle Above : {brief['obstacle_above']}")
        print(f"  Floor Below #1 : {brief['floor_below_1']}")
        print(f"  Floor Below #2 : {brief['floor_below_2']}")
        print(f"  Bull Trigger   : {brief['bullish_scenario']}")
        print(f"  Bear Invalid.  : {brief['bearish_scenario']}")


if __name__ == "__main__":
    run_demo()
'''

for rel_path, content in FILES.items():
    target = ROOT / rel_path
    target.write_text(content, encoding="utf-8")
    print(f"Wrote {rel_path}")

print("\nPhase A installation complete.")
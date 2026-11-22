from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "src" / "research"
RES.mkdir(parents=True, exist_ok=True)
(RES / "__init__.py").touch()

PATTERNS_CODE = '''from __future__ import annotations

import numpy as np
import pandas as pd


def detect_weekly_patterns(
    df: pd.DataFrame,
    near_engulf_atr_tol: float = 0.15,
    st_prox_atr: float = 0.50,
    zone_retest_atr: float = 0.25,
) -> pd.DataFrame:
    """
    Detects weekly bullish formations without lookahead bias.
    All tolerances are scaled by ATR(14) (approximated via avg of ATR7/ATR10 if ATR14 absent).
    """
    out = df.copy().reset_index(drop=True)
    n = len(out)

    o = out["open"].to_numpy(dtype=np.float64)
    h = out["high"].to_numpy(dtype=np.float64)
    l = out["low"].to_numpy(dtype=np.float64)
    c = out["close"].to_numpy(dtype=np.float64)

    atr = ((out["atr_7"] + out["atr_10"]) / 2.0).to_numpy(dtype=np.float64)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-9)
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    is_bull = c > o

    strict_engulf = np.zeros(n, dtype=bool)
    near_engulf = np.zeros(n, dtype=bool)
    hammer_reject = np.zeros(n, dtype=bool)
    dz_recovery = np.zeros(n, dtype=bool)
    dz_retest = np.zeros(n, dtype=bool)
    st_support_bounce = np.zeros(n, dtype=bool)

    dz_h = out["demand_zone_high"].to_numpy(dtype=np.float64)
    dz_l = out["demand_zone_low"].to_numpy(dtype=np.float64)
    st7_t = out["st_7_trend"].to_numpy(dtype=np.int8)
    st7_l = out["st_7_line"].to_numpy(dtype=np.float64)
    st10_t = out["st_10_trend"].to_numpy(dtype=np.int8)
    st10_l = out["st_10_line"].to_numpy(dtype=np.float64)

    for i in range(1, n):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue

        prev_bear = c[i - 1] < o[i - 1]
        prev_body = abs(c[i - 1] - o[i - 1])

        # 1. Strict Bullish Engulfing
        if (
            prev_bear
            and is_bull[i]
            and o[i] <= c[i - 1]
            and c[i] > o[i - 1]
            and body[i] >= prev_body
        ):
            strict_engulf[i] = True

        # 2. Near-Bullish Engulfing (small upward gap within ATR tolerance, still closes above prior open)
        elif (
            prev_bear
            and is_bull[i]
            and (c[i - 1] < o[i] <= c[i - 1] + near_engulf_atr_tol * atr[i])
            and c[i] > o[i - 1]
            and body[i] >= prev_body
        ):
            near_engulf[i] = True

        # 3. Hammer / Bullish Rejection Candle
        if (
            lower_wick[i] >= 2.0 * np.maximum(body[i], 0.05 * rng[i])
            and upper_wick[i] <= 0.25 * rng[i]
            and (c[i] - l[i]) / rng[i] >= 0.65
        ):
            hammer_reject[i] = True

        # 4. Demand-Zone Fresh Recovery & Retest
        if not np.isnan(dz_h[i]) and not np.isnan(dz_l[i]):
            if c[i - 1] <= dz_h[i] and c[i] > dz_h[i] and is_bull[i]:
                dz_recovery[i] = True
            elif (
                c[i - 1] > dz_h[i]
                and l[i] <= dz_h[i] + zone_retest_atr * atr[i]
                and l[i] >= dz_l[i] - zone_retest_atr * atr[i]
                and c[i] > dz_h[i]
                and is_bull[i]
            ):
                dz_retest[i] = True

        # 5. SuperTrend Support Bounce (at least one ST bullish, low approaches within st_prox_atr, closes above)
        bull_lines = []
        if st7_t[i] == 1 and not np.isnan(st7_l[i]):
            bull_lines.append(st7_l[i])
        if st10_t[i] == 1 and not np.isnan(st10_l[i]):
            bull_lines.append(st10_l[i])

        if bull_lines and is_bull[i]:
            nearest_st = max(bull_lines)
            dist_atr = (l[i] - nearest_st) / atr[i]
            if -0.25 <= dist_atr <= st_prox_atr and c[i] > nearest_st:
                st_support_bounce[i] = True

    out["pat_strict_engulf"] = strict_engulf
    out["pat_near_engulf"] = near_engulf
    out["pat_hammer_reject"] = hammer_reject
    out["pat_dz_recovery"] = dz_recovery
    out["pat_dz_retest"] = dz_retest
    out["pat_st_bounce"] = st_support_bounce
    out["any_bull_signal"] = (
        strict_engulf | near_engulf | hammer_reject | dz_recovery | dz_retest | st_support_bounce
    )

    # Regime & normalized distance to slower ST(10,3)
    regime = np.where(
        (st7_t == 1) & (st10_t == 1),
        "Buy/Buy",
        np.where(
            (st7_t == -1) & (st10_t == -1),
            "Sell/Sell",
            np.where((st7_t == 1) & (st10_t == -1), "Buy/Sell", "Sell/Buy"),
        ),
    )
    out["st_regime"] = regime
    out["dist_st10_atr"] = (out["low"] - out["st_10_line"]) / atr
    return out
'''

HYPOTHESIS_CODE = '''from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.core.weekly_candles import build_weekly_candles
from src.core.indicators import enrich_weekly_indicators
from src.research.patterns import detect_weekly_patterns

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"


def evaluate_forward_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly unbiased forward returns entering at NEXT week's open (t+1)
    to prevent same-bar confirmation lookahead.
    """
    out = df.copy()
    next_open = out["open"].shift(-1)

    for horizon in [4, 8, 12]:
        fwd_close = out["close"].shift(-horizon)
        fwd_max_high = (
            out["high"].shift(-1).rolling(horizon, min_periods=horizon).max().shift(-(horizon - 1))
        )
        out[f"ret_{horizon}w_pct"] = ((fwd_close - next_open) / next_open) * 100.0
        out[f"mfe_{horizon}w_pct"] = ((fwd_max_high - next_open) / next_open) * 100.0
    return out


def measure_provisional_stability(daily_sym: pd.DataFrame, lookback_weeks: int = 40) -> dict:
    """
    Simulates Wednesday close vs Friday close across the last `lookback_weeks`
    to measure how often a mid-week signal disappears before weekly confirmation.
    """
    full_wk = detect_weekly_patterns(enrich_weekly_indicators(build_weekly_candles(daily_sym)))
    recent_weeks = full_wk.tail(lookback_weeks)["week_id"].tolist()

    daily = daily_sym.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    iso = daily["trade_date"].dt.isocalendar()
    daily["week_id"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)

    wed_signals = 0
    survived_to_fri = 0

    for wid in recent_weeks:
        wk_days = daily[daily["week_id"] == wid].sort_values("trade_date")
        if len(wk_days) < 4:
            continue
        mid_date = wk_days.iloc[2]["trade_date"]  # 3rd trading day (typically Wednesday)
        prov_wk = detect_weekly_patterns(
            enrich_weekly_indicators(build_weekly_candles(daily, as_of_date=mid_date))
        )
        if prov_wk.empty:
            continue
        prov_sig = bool(prov_wk.iloc[-1]["any_bull_signal"])
        conf_row = full_wk[full_wk["week_id"] == wid]
        conf_sig = bool(conf_row.iloc[-1]["any_bull_signal"]) if not conf_row.empty else False

        if prov_sig:
            wed_signals += 1
            if conf_sig:
                survived_to_fri += 1

    retention_pct = round((survived_to_fri / wed_signals) * 100.0, 1) if wed_signals else np.nan
    return {
        "weeks_tested": len(recent_weeks),
        "wed_provisional_signals": wed_signals,
        "confirmed_by_week_end": survived_to_fri,
        "retention_rate_pct": retention_pct,
    }


def run_milestone_1c() -> None:
    daily = pd.read_parquet(PARQUET_FILE)
    all_signals = []

    print("=== MILESTONE 1C: PATTERN DETECTION & PROVISIONAL STABILITY ===")
    for sym in daily["symbol"].unique():
        sub = daily[daily["symbol"] == sym].copy()
        wk = build_weekly_candles(sub, price_mode="adj")
        enriched = enrich_weekly_indicators(wk)
        pat_df = detect_weekly_patterns(enriched)
        eval_df = evaluate_forward_outcomes(pat_df)

        stability = measure_provisional_stability(sub, lookback_weeks=50)
        print(f"\nSymbol: {sym} | Provisional Mid-Week Stability: {stability}")

        sigs = eval_df[eval_df["any_bull_signal"]].copy()
        all_signals.append(sigs)

    combined_sigs = pd.concat(all_signals, ignore_index=True)
    print(f"\nTotal Confirmed Weekly Bullish Signals Across Reference Stocks: {len(combined_sigs)}")

    summary = (
        combined_sigs.groupby("st_regime", dropna=False)
        .agg(
            signals=("symbol", "count"),
            avg_4w_ret=("ret_4w_pct", "mean"),
            med_4w_ret=("ret_4w_pct", "median"),
            win_4w_pct=("ret_4w_pct", lambda s: (s > 0).mean() * 100.0),
            avg_8w_ret=("ret_8w_pct", "mean"),
            win_8w_pct=("ret_8w_pct", lambda s: (s > 0).mean() * 100.0),
            avg_8w_mfe=("mfe_8w_pct", "mean"),
        )
        .round(2)
    )
    print("\n--- Forward Outcome Matrix by SuperTrend Regime (Next-Week Open Entry) ---")
    print(summary.to_string())

    # Proximity bucket test inside Buy/Buy regime
    bb = combined_sigs[combined_sigs["st_regime"] == "Buy/Buy"].copy()
    if not bb.empty:
        bb["prox_bucket"] = pd.cut(
            bb["dist_st10_atr"],
            bins=[-np.inf, 0.0, 0.5, 1.0, 2.0, np.inf],
            labels=["<=0 ATR (Touch/Pierce)", "0-0.5 ATR", "0.5-1.0 ATR", "1.0-2.0 ATR", ">2.0 ATR"],
        )
        prox_summary = (
            bb.groupby("prox_bucket", observed=False)
            .agg(
                signals=("symbol", "count"),
                avg_4w_ret=("ret_4w_pct", "mean"),
                win_4w_pct=("ret_4w_pct", lambda s: (s > 0).mean() * 100.0),
                avg_8w_ret=("ret_8w_pct", "mean"),
                win_8w_pct=("ret_8w_pct", lambda s: (s > 0).mean() * 100.0),
            )
            .round(2)
        )
        print("\n--- Buy/Buy Regime: Distance from ST(10,3) Proximity Test ---")
        print(prox_summary.to_string())


if __name__ == "__main__":
    run_milestone_1c()
'''

(RES / "patterns.py").write_text(PATTERNS_CODE, encoding="utf-8")
(RES / "hypothesis_test.py").write_text(HYPOTHESIS_CODE, encoding="utf-8")
print("Generated src/research/patterns.py and src/research/hypothesis_test.py successfully.")
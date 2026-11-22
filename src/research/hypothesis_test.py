from __future__ import annotations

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
        print(f"
Symbol: {sym} | Provisional Mid-Week Stability: {stability}")

        sigs = eval_df[eval_df["any_bull_signal"]].copy()
        all_signals.append(sigs)

    combined_sigs = pd.concat(all_signals, ignore_index=True)
    print(f"
Total Confirmed Weekly Bullish Signals Across Reference Stocks: {len(combined_sigs)}")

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
    print("
--- Forward Outcome Matrix by SuperTrend Regime (Next-Week Open Entry) ---")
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
        print("
--- Buy/Buy Regime: Distance from ST(10,3) Proximity Test ---")
        print(prox_summary.to_string())


if __name__ == "__main__":
    run_milestone_1c()

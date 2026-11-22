from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.core.weekly_candles import build_weekly_candles
from src.core.indicators import enrich_weekly_indicators

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"


def run_milestone_1b() -> None:
    daily = pd.read_parquet(PARQUET_FILE)

    for sym in ["MACPOWER", "SAMBHV"]:
        sub = daily[daily["symbol"] == sym].copy()
        wk = build_weekly_candles(sub, price_mode="adj")
        enriched = enrich_weekly_indicators(wk)

        print()
        print(f"==================== {sym} (WEEKLY PARITY SNAPSHOT) ====================")
        print(
            f"Total Weeks: {len(enriched)} | "
            f"W_EMA63 Ready: {bool(enriched['w_ema_63_ready'].iloc[-1])} | "
            f"W_EMA200 Ready: {bool(enriched['w_ema_200_ready'].iloc[-1])}"
        )

        dz_events = enriched[enriched["os_streak"] >= 3][
            ["week_start", "week_end", "close", "rsi_14", "os_streak", "demand_zone_low", "demand_zone_high"]
        ]
        print()
        print("--- Dedicated RSI(14) Oversold Demand Zone Qualifying Weeks (streak >= 3) ---")
        if dz_events.empty:
            print("None")
        else:
            print(dz_events.tail(10).to_string(index=False))

        cols = [
            "week_start", "week_end", "close",
            "st_7_trend", "st_7_line",
            "st_10_trend", "st_10_line",
            "rsi_14", "demand_zone_low", "demand_zone_high",
            "w_ema_63",
        ]
        print()
        print("--- Latest 8 Weekly Bars (Compare Against TradingView Weekly Chart) ---")
        print(enriched[cols].tail(8).round(2).to_string(index=False))

        wed_wk = build_weekly_candles(sub, price_mode="adj", as_of_date=pd.Timestamp("2026-11-18"))
        wed_enriched = enrich_weekly_indicators(wed_wk)
        last_wed = wed_enriched.iloc[-1]
        print()
        print("--- Point-in-Time Wednesday (2026-11-18) Provisional Bar Check ---")
        print(
            f"week_end={last_wed['week_end'].date()} | confirmed={last_wed['is_confirmed']} | "
            f"close={last_wed['close']:.2f} | ST7={last_wed['st_7_line']:.2f} ({last_wed['st_7_trend']}) | "
            f"ST10={last_wed['st_10_line']:.2f} ({last_wed['st_10_trend']}) | RSI14={last_wed['rsi_14']:.2f}"
        )


if __name__ == "__main__":
    run_milestone_1b()
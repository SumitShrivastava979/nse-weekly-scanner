from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "src" / "core"
CORE.mkdir(parents=True, exist_ok=True)
(CORE / "__init__.py").touch()

WEEKLY_CANDLES_CODE = '''from __future__ import annotations

import pandas as pd


def build_weekly_candles(
    daily_df: pd.DataFrame,
    price_mode: str = "adj",
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)

    iso = df["trade_date"].dt.isocalendar()
    df["week_id"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    df["true_week_last_date"] = df.groupby("week_id")["trade_date"].transform("max")

    if as_of_date is not None:
        cutoff = pd.to_datetime(as_of_date)
        df = df[df["trade_date"] <= cutoff].copy()
        if df.empty:
            return pd.DataFrame()

    o_col = f"open_{price_mode}"
    h_col = f"high_{price_mode}"
    l_col = f"low_{price_mode}"
    c_col = f"close_{price_mode}"

    weekly = (
        df.groupby("week_id", sort=True)
        .agg(
            symbol=("symbol", "first"),
            isin=("isin", "first"),
            week_start=("trade_date", "min"),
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

INDICATORS_CODE = '''from __future__ import annotations

import numpy as np
import pandas as pd


def pine_rma(series: np.ndarray, length: int) -> np.ndarray:
    n = len(series)
    out = np.full(n, np.nan, dtype=np.float64)
    if length <= 0 or n == 0:
        return out
    valid_idx = np.where(~np.isnan(series))[0]
    if len(valid_idx) < length:
        return out
    first_valid = valid_idx[0]
    seed_idx = first_valid + length - 1
    if seed_idx >= n:
        return out
    window = series[first_valid : seed_idx + 1]
    if np.isnan(window).any():
        return out
    out[seed_idx] = np.mean(window)
    alpha = 1.0 / length
    for i in range(seed_idx + 1, n):
        out[i] = alpha * series[i] + (1.0 - alpha) * out[i - 1]
    return out


def pine_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return pine_rma(tr, length)


def pine_rsi(close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return out
    diff = np.diff(close, prepend=np.nan)
    up = np.where(np.isnan(diff), np.nan, np.maximum(diff, 0.0))
    down = np.where(np.isnan(diff), np.nan, np.maximum(-diff, 0.0))
    avg_up = pine_rma(up, length)
    avg_down = pine_rma(down, length)
    for i in range(n):
        if np.isnan(avg_up[i]) or np.isnan(avg_down[i]):
            continue
        if avg_down[i] == 0.0:
            out[i] = 100.0 if avg_up[i] > 0.0 else 50.0
        else:
            rs = avg_up[i] / avg_down[i]
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def pine_ema(close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length:
        return out
    out[length - 1] = np.mean(close[:length])
    alpha = 2.0 / (length + 1.0)
    for i in range(length, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_custom_supertrend(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int, factor: float = 3.0
) -> pd.DataFrame:
    n = len(close)
    atr_vals = pine_atr(high, low, close, length)
    hl2 = (high + low) / 2.0
    basic_upper = hl2 - (factor * atr_vals)
    basic_lower = hl2 + (factor * atr_vals)

    final_upper = np.full(n, np.nan, dtype=np.float64)
    final_lower = np.full(n, np.nan, dtype=np.float64)
    is_trend = np.ones(n, dtype=np.int8)
    st_line = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        bu, bl = basic_upper[i], basic_lower[i]
        if i == 0:
            final_upper[i], final_lower[i], is_trend[i] = bu, bl, 1
        else:
            prev_fu, prev_fl, prev_c = final_upper[i - 1], final_lower[i - 1], close[i - 1]
            if np.isnan(prev_fu):
                final_upper[i] = bu
            elif prev_c > prev_fu:
                final_upper[i] = max(bu, prev_fu) if not np.isnan(bu) else prev_fu
            else:
                final_upper[i] = bu

            if np.isnan(prev_fl):
                final_lower[i] = bl
            elif prev_c < prev_fl:
                final_lower[i] = min(bl, prev_fl) if not np.isnan(bl) else prev_fl
            else:
                final_lower[i] = bl

            if not np.isnan(prev_fl) and close[i] > prev_fl:
                is_trend[i] = 1
            elif not np.isnan(prev_fu) and close[i] < prev_fu:
                is_trend[i] = -1
            else:
                is_trend[i] = is_trend[i - 1]
        st_line[i] = final_upper[i] if is_trend[i] == 1 else final_lower[i]

    flip_up = np.zeros(n, dtype=bool)
    flip_down = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if np.isnan(st_line[i]) or np.isnan(st_line[i - 1]):
            continue
        if close[i - 1] <= st_line[i - 1] and close[i] > st_line[i]:
            flip_up[i] = True
        if close[i - 1] >= st_line[i - 1] and close[i] < st_line[i]:
            flip_down[i] = True

    return pd.DataFrame(
        {
            f"atr_{length}": atr_vals,
            f"st_{length}_trend": is_trend,
            f"st_{length}_line": st_line,
            f"st_{length}_flip_up": flip_up,
            f"st_{length}_flip_down": flip_down,
            f"st_{length}_ready": ~np.isnan(st_line),
        }
    )


def compute_rsi_sd_zones(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    rsi_length: int = 14, ob: float = 70.0, os_level: float = 30.0, confirm_bars: int = 3
) -> pd.DataFrame:
    n = len(close)
    rsi_vals = pine_rsi(close, rsi_length)
    os_streak = np.zeros(n, dtype=np.int32)
    ob_streak = np.zeros(n, dtype=np.int32)
    both_streak = np.zeros(n, dtype=np.int32)

    dz_high = np.full(n, np.nan, dtype=np.float64)
    dz_low = np.full(n, np.nan, dtype=np.float64)
    sz_high = np.full(n, np.nan, dtype=np.float64)
    sz_low = np.full(n, np.nan, dtype=np.float64)
    comb_high = np.full(n, np.nan, dtype=np.float64)
    comb_low = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        r = rsi_vals[i]
        if np.isnan(r):
            continue
        is_os, is_ob = r < os_level, r > ob
        os_streak[i] = (os_streak[i - 1] + 1) if (is_os and i > 0) else (1 if is_os else 0)
        ob_streak[i] = (ob_streak[i - 1] + 1) if (is_ob and i > 0) else (1 if is_ob else 0)
        both_streak[i] = (both_streak[i - 1] + 1) if ((is_os or is_ob) and i > 0) else (1 if (is_os or is_ob) else 0)

        if os_streak[i] >= confirm_bars:
            dz_high[i], dz_low[i] = high[i], low[i]
        elif i > 0:
            dz_high[i], dz_low[i] = dz_high[i - 1], dz_low[i - 1]

        if ob_streak[i] >= confirm_bars:
            sz_high[i], sz_low[i] = high[i], low[i]
        elif i > 0:
            sz_high[i], sz_low[i] = sz_high[i - 1], sz_low[i - 1]

        if both_streak[i] >= confirm_bars:
            comb_high[i], comb_low[i] = high[i], low[i]
        elif i > 0:
            comb_high[i], comb_low[i] = comb_high[i - 1], comb_low[i - 1]

    return pd.DataFrame(
        {
            f"rsi_{rsi_length}": rsi_vals,
            "os_streak": os_streak,
            "ob_streak": ob_streak,
            "demand_zone_high": dz_high,
            "demand_zone_low": dz_low,
            "supply_zone_high": sz_high,
            "supply_zone_low": sz_low,
            "combined_sd_high": comb_high,
            "combined_sd_low": comb_low,
        }
    )


def enrich_weekly_indicators(weekly_df: pd.DataFrame) -> pd.DataFrame:
    df = weekly_df.copy().reset_index(drop=True)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    st7 = compute_custom_supertrend(h, l, c, length=7, factor=3.0)
    st10 = compute_custom_supertrend(h, l, c, length=10, factor=3.0)
    rsi_sd = compute_rsi_sd_zones(h, l, c, rsi_length=14, ob=70.0, os_level=30.0, confirm_bars=3)

    ema_cols = {}
    for length in [20, 50, 63, 100, 200]:
        vals = pine_ema(c, length)
        ema_cols[f"w_ema_{length}"] = vals
        ema_cols[f"w_ema_{length}_ready"] = ~np.isnan(vals)

    return pd.concat([df, st7, st10, rsi_sd, pd.DataFrame(ema_cols)], axis=1)
'''

VERIFY_M1B_CODE = '''from __future__ import annotations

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

        print(f"\n==================== {sym} (WEEKLY PARITY SNAPSHOT) ====================")
        print(
            f"Total Weeks: {len(enriched)} | "
            f"W_EMA63 Ready: {bool(enriched['w_ema_63_ready'].iloc[-1])} | "
            f"W_EMA200 Ready: {bool(enriched['w_ema_200_ready'].iloc[-1])}"
        )

        dz_events = enriched[enriched["os_streak"] >= 3][
            ["week_start", "week_end", "close", "rsi_14", "os_streak", "demand_zone_low", "demand_zone_high"]
        ]
        print("\n--- Dedicated RSI(14) Oversold Demand Zone Qualifying Weeks (streak >= 3) ---")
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
        print("\n--- Latest 8 Weekly Bars (Compare Against TradingView Weekly Chart) ---")
        print(enriched[cols].tail(8).round(2).to_string(index=False))

        wed_wk = build_weekly_candles(sub, price_mode="adj", as_of_date=pd.Timestamp("2026-11-18"))
        wed_enriched = enrich_weekly_indicators(wed_wk)
        last_wed = wed_enriched.iloc[-1]
        print(
            f"\n--- Point-in-Time Wednesday (2026-11-18) Provisional Bar Check ---\n"
            f"week_end={last_wed['week_end'].date()} | confirmed={last_wed['is_confirmed']} | "
            f"close={last_wed['close']:.2f} | ST7={last_wed['st_7_line']:.2f} ({last_wed['st_7_trend']}) | "
            f"ST10={last_wed['st_10_line']:.2f} ({last_wed['st_10_trend']}) | RSI14={last_wed['rsi_14']:.2f}"
        )


if __name__ == "__main__":
    run_milestone_1b()
'''

(CORE / "weekly_candles.py").write_text(WEEKLY_CANDLES_CODE, encoding="utf-8")
(CORE / "indicators.py").write_text(INDICATORS_CODE, encoding="utf-8")
(CORE / "verify_m1b.py").write_text(VERIFY_M1B_CODE, encoding="utf-8")
print("Generated src/core/weekly_candles.py, indicators.py, and verify_m1b.py successfully.")
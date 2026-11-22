from __future__ import annotations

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

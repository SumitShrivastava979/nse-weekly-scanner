from __future__ import annotations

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

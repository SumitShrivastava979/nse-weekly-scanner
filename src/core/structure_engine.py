from __future__ import annotations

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

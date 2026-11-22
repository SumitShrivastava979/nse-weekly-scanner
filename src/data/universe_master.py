from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.nse_session import NSEClient

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"

# Equity-like series on NSE Cash Market (excludes debt/NCD/govt-sec series)
EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "ST", "T0"}


def build_universe_master(lookback_sessions: int = 5) -> pd.DataFrame:
    """
    Builds an ISIN-indexed NSE Cash Equity Universe Master from recent NSE CM-UDiFF Bhavcopy
    and MTO Deliverable Positions files.
    Separates:
      - `is_research_universe`: All active NSE cash equities (EQ, BE, BZ, SM, ST, T0)
      - `is_tradable_universe`: EQ series only + meets provisional minimum turnover floor
    """
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    min_turnover = float(params["universe"]["provisional_min_median_turnover_inr"])

    nse = NSEClient(pause_seconds=0.8)
    cursor = date.today()
    collected_days: list[pd.DataFrame] = []
    checked = 0

    while len(collected_days) < lookback_sessions and checked < 20:
        bhav = nse.fetch_udiff_bhavcopy(cursor)
        if bhav is not None and not bhav.empty:
            mto = nse.fetch_mto_delivery(cursor)
            df = bhav[bhav["SctySrs"].isin(EQUITY_SERIES)].copy()
            # Filter out ETFs/Index funds where ISIN starts with INF (mutual fund / ETF prefix in India)
            df = df[df["ISIN"].astype(str).str.startswith("INE")].copy()
            df["trade_date"] = cursor
            if mto is not None and not mto.empty:
                df = df.merge(
                    mto[["symbol", "series", "delivery_pct"]],
                    left_on=["TckrSymb", "SctySrs"],
                    right_on=["symbol", "series"],
                    how="left",
                )
            else:
                df["delivery_pct"] = np.nan
            collected_days.append(df)
            print(f"Loaded {cursor}: {len(df)} NSE equity rows")
        cursor -= timedelta(days=1)
        checked += 1

    if not collected_days:
        raise RuntimeError("Could not download any NSE Bhavcopy files for Universe Master.")

    panel = pd.concat(collected_days, ignore_index=True)
    panel["turnover_inr"] = pd.to_numeric(panel["ClsPric"], errors="coerce") * pd.to_numeric(
        panel["TtlTradgVol"], errors="coerce"
    )
    panel = panel.sort_values(["ISIN", "trade_date"])

    master = (
        panel.groupby("ISIN", as_index=False)
        .agg(
            symbol=("TckrSymb", "last"),
            series=("SctySrs", "last"),
            latest_date=("trade_date", "max"),
            sessions_seen=("trade_date", "count"),
            latest_close=("ClsPric", "last"),
            median_volume=("TtlTradgVol", "median"),
            median_turnover_inr=("turnover_inr", "median"),
            median_delivery_pct=("delivery_pct", "median"),
        )
        .sort_values("median_turnover_inr", ascending=False)
        .reset_index(drop=True)
    )

    master["is_research_universe"] = True
    master["is_eq_series"] = master["series"] == "EQ"
    master["meets_liquidity_floor"] = master["median_turnover_inr"] >= min_turnover
    master["is_tradable_universe"] = master["is_eq_series"] & master["meets_liquidity_floor"]

    # Assign liquidity quartile among EQ stocks for stratified sampling
    eq_mask = master["is_eq_series"]
    master["liquidity_tier"] = "NON_EQ"
    if eq_mask.sum() >= 4:
        master.loc[eq_mask, "liquidity_tier"] = pd.qcut(
            master.loc[eq_mask, "median_turnover_inr"].rank(method="first"),
            q=4,
            labels=["Q4_MICRO", "Q3_SMALL", "Q2_MID", "Q1_LARGE"],
        ).astype(str)

    master.to_parquet(UNIVERSE_FILE, index=False)
    print(f"\nSaved Universe Master -> {UNIVERSE_FILE}")
    print(f"  Total NSE Research Equities (INE*): {len(master)}")
    print(f"  EQ Series Count                   : {int(master['is_eq_series'].sum())}")
    print(f"  Operationally Tradable (>= ₹1 Cr) : {int(master['is_tradable_universe'].sum())}")
    print("\nBreakdown by Liquidity Tier:")
    print(master["liquidity_tier"].value_counts().to_string())
    return master


if __name__ == "__main__":
    build_universe_master(lookback_sessions=5)

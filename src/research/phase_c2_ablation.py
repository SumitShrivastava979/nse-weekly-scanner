from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
EVENTS_FILE = PARQUET_DIR / "phase_c_events.parquet"


def run_ablation() -> None:
    ev = pd.read_parquet(EVENTS_FILE)
    trad = ev[ev["is_tradable"]].copy()

    # Extract RSI length from target_id where applicable (e.g., SZ_R14_2024-09-23 -> R14)
    trad["rsi_bucket"] = trad["target_id"].str.extract(r"_(R\d+)_")[0].fillna("NON_RSI")

    print("=== 1. SUPPLY_REJECTION & FAILED_BREAKOUT BY RSI LENGTH & REGIME ===")
    risk = trad[trad["event_type"].isin(["SUPPLY_REJECTION", "FAILED_BREAKOUT", "OPEN_BELOW_FLOOR"])]
    t1 = (
        risk.groupby(["event_type", "rsi_bucket", "st_regime"])
        .agg(
            n=("ret_8w", "count"),
            neg_4w_pct=("ret_4w", lambda s: (s < 0).mean() * 100),
            avg_4w=("ret_4w", "mean"),
            med_4w=("ret_4w", "median"),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
        )
        .round(2)
    )
    print(t1.to_string())

    print("\n=== 2. SHAKEOUT_REENTRY & SUPPLY_BREAKOUT BY RSI LENGTH (Buy/Buy) ===")
    brk = trad[
        (trad["tier_tag"] == "TIER_1_ALIGNED")
        & (trad["event_type"].isin(["SUPPLY_BREAKOUT", "SHAKEOUT_REENTRY", "BREAKOUT_RETEST"]))
    ]
    t2 = (
        brk.groupby(["event_type", "rsi_bucket"])
        .agg(
            n=("ret_8w", "count"),
            win_4w=("ret_4w", lambda s: (s > 0).mean() * 100),
            win_8w=("ret_8w", lambda s: (s > 0).mean() * 100),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
            avg_st_exit=("ret_until_st10_flip", "mean"),
        )
        .round(2)
    )
    print(t2.to_string())

    print("\n=== 3. HIGH-CONVICTION COMBINED SETUPS (Same Stock + Same Week Confluence) ===")
    t1_bull = trad[(trad["tier_tag"] == "TIER_1_ALIGNED") & (trad["direction"] == "BULLISH")].copy()
    grp = (
        t1_bull.groupby(["isin", "week_start"], as_index=False)
        .agg(
            sig_count=("event_type", "nunique"),
            has_breakout=("event_type", lambda s: "SUPPLY_BREAKOUT" in set(s)),
            has_shakeout=("event_type", lambda s: "SHAKEOUT_REENTRY" in set(s)),
            has_candle=("event_type", lambda s: bool(set(s) & {"STRICT_ENGULF", "NEAR_ENGULF", "MORNING_STAR", "HAMMER_REJECT"})),
            has_retest=("event_type", lambda s: bool(set(s) & {"BREAKOUT_RETEST", "DEMAND_RETEST", "ST_BOUNCE"})),
            ret_4w=("ret_4w", "first"),
            ret_8w=("ret_8w", "first"),
            ret_12w=("ret_12w", "first"),
            ret_st_exit=("ret_until_st10_flip", "first"),
        )
    )
    grp["combo_label"] = np.where(
        grp["has_shakeout"],
        "Shakeout_Reentry",
        np.where(
            grp["has_breakout"] & grp["has_candle"],
            "Breakout + Bull_Candle",
            np.where(
                grp["has_retest"] & grp["has_candle"],
                "Support/Flip_Retest + Bull_Candle",
                np.where(grp["sig_count"] >= 2, "Other_Multi_Signal (2+)", "Single_Signal_Only"),
            ),
        ),
    )
    t3 = (
        grp.groupby("combo_label")
        .agg(
            n=("ret_8w", "count"),
            win_4w=("ret_4w", lambda s: (s > 0).mean() * 100),
            win_8w=("ret_8w", lambda s: (s > 0).mean() * 100),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
            avg_12w=("ret_12w", "mean"),
            avg_st_exit=("ret_st_exit", "mean"),
        )
        .sort_values("avg_8w", ascending=False)
        .round(2)
    )
    print(t3.to_string())


if __name__ == "__main__":
    run_ablation()
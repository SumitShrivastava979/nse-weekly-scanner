from __future__ import annotations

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

    @property
    def zone_signature(self) -> str:
        return f"{self.isin}|{self.origin_type}|{self.zone_low:.2f}|{self.zone_high:.2f}"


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

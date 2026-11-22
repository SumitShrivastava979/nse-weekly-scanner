from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.core.structure_engine import build_obstacle_ladder
from src.core.zone_registry import ZoneRecord
from src.scanner.event_engine import EventRecord


@dataclass
class HoldingProfile:
    isin: str
    symbol: str
    mode: str = "TACTICAL"          # TACTICAL | LONG_TERM
    in_position: bool = False
    entry_price: float | None = None
    last_exit_zone_id: str | None = None


def evaluate_position_and_brief(
    holding: HoldingProfile,
    latest_row: pd.Series,
    latest_zones: list[ZoneRecord],
    latest_week_events: list[EventRecord],
    merge_band_atr: float = 0.35,
) -> dict[str, Any]:
    ladder = build_obstacle_ladder(latest_row, latest_zones, merge_band_atr=merge_band_atr)
    ev_types = {e.event_type for e in latest_week_events}
    st_reg = str(latest_row["st_regime"])

    s1 = ladder["nearest_support_1"]
    s2 = ladder["nearest_support_2"]
    r1 = ladder["nearest_resistance_1"]

    action = "MONITOR"
    urgency = "LOW"
    reasons: list[str] = []

    if holding.in_position:
        hard_floor_break = "OPEN_BELOW_FLOOR" in ev_types or "SUPPORT_BREAKDOWN" in ev_types
        sz_fail = "FAILED_BREAKOUT" in ev_types or "SUPPLY_REJECTION" in ev_types

        if hard_floor_break or (sz_fail and st_reg != "Buy/Buy"):
            if holding.mode == "TACTICAL":
                action = "EXIT_REVIEW"
                urgency = "HIGH"
                reasons.append(f"Structural breakdown / supply failure in {st_reg} regime under TACTICAL policy.")
            else:
                action = "PARTIAL_TRIM_REVIEW"
                urgency = "MEDIUM"
                reasons.append("Floor/supply breakdown logged; LONG_TERM mandate suppresses forced full exit.")
        elif sz_fail and st_reg == "Buy/Buy":
            action = "PROFIT_LOCK_WARNING"
            urgency = "MEDIUM"
            reasons.append("Supply rejection inside intact Buy/Buy trend; tighten trailing stop rather than full exit.")
        elif "SUPPLY_APPROACH" in ev_types:
            action = "RESISTANCE_WARNING"
            urgency = "LOW"
            reasons.append("Testing active supply zone; awaiting weekly close confirmation.")
        else:
            action = "HOLD"
            reasons.append(f"No bearish invalidation triggered; ST regime is {st_reg}.")
    else:
        if "SHAKEOUT_REENTRY" in ev_types:
            action = "SHAKEOUT_REENTRY_ALERT"
            urgency = "HIGH"
            reasons.append("Bullish close above supply after prior rejection (shakeout override).")
        elif any(
            t in ev_types
            for t in (
                "CONFLUENCE_BASE",
                "SUPPLY_BREAKOUT",
                "BREAKOUT_RETEST",
                "DEMAND_RECOVERY",
                "DEMAND_RETEST",
                "ST_BOUNCE",
                "STRICT_ENGULF",
                "NEAR_ENGULF",
                "MORNING_STAR",
            )
        ):
            action = "CANDIDATE_ENTRY_REVIEW"
            urgency = "MEDIUM"
            reasons.append("Qualifying bullish setup active on latest weekly bar.")

    r1_desc = f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f} ({r1.family_count} fam)" if r1 else "Blue sky / no overhead cluster"
    s1_desc = f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f} ({s1.family_count} fam)" if s1 else "None"
    s2_desc = f"{s2.level_ids[0]} @ {s2.cluster_mid:.2f} ({s2.family_count} fam)" if s2 else "None"

    bull_trigger = (
        f"Confirmed weekly close above {r1.cluster_high:.2f} ({r1.level_ids[0]})"
        if r1 else "Continuation above latest weekly high with ST alignment"
    )
    bear_invalid = (
        f"Weekly close or open-below-floor beneath {s1.cluster_low:.2f} ({s1.level_ids[0]}), shifting focus to {s2_desc}"
        if s1 else "Weekly close below nearest bullish SuperTrend"
    )

    return {
        "symbol": holding.symbol,
        "week_start": str(pd.Timestamp(latest_row["week_start"]).date()),
        "is_confirmed": bool(latest_row["is_confirmed"]),
        "close": round(float(latest_row["close"]), 2),
        "st_regime": st_reg,
        "policy_mode": holding.mode,
        "action": action,
        "urgency": urgency,
        "events": [f"{e.event_type}({e.target_id})" for e in latest_week_events],
        "obstacle_above": r1_desc,
        "floor_below_1": s1_desc,
        "floor_below_2": s2_desc,
        "indicative_rr": ladder["indicative_rr"],
        "bullish_scenario": bull_trigger,
        "bearish_scenario": bear_invalid,
        "rationale": " ".join(reasons) if reasons else "Neutral monitoring state.",
    }

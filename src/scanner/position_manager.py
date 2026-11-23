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
    stop_loss: float | None = None
    target_1: float | None = None
    target_2: float | None = None
    target_3: float | None = None
    status: str = "ACTIVE"          # ACTIVE | EXITED_WATCH
    exit_date: str | None = None
    exit_price: float | None = None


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
    close = float(latest_row["close"])

    s1 = ladder["nearest_support_1"]
    s2 = ladder["nearest_support_2"]
    r1 = ladder["nearest_resistance_1"]

    eff_sl = holding.stop_loss if (holding.stop_loss is not None and pd.notna(holding.stop_loss) and holding.stop_loss > 0) else ladder["suggested_sl"]
    eff_t1 = holding.target_1 if (holding.target_1 is not None and pd.notna(holding.target_1) and holding.target_1 > 0) else ladder["suggested_t1"]
    eff_t2 = holding.target_2 if (holding.target_2 is not None and pd.notna(holding.target_2) and holding.target_2 > 0) else ladder["suggested_t2"]
    eff_t3 = holding.target_3 if (holding.target_3 is not None and pd.notna(holding.target_3) and holding.target_3 > 0) else ladder["suggested_t3"]

    d_hm_bear = bool(latest_row.get("d_hm_bear_confirm", False))
    d_hm_caut = bool(latest_row.get("d_hm_bear_caution", False))
    w_hm_bear = bool(latest_row.get("hm_bear_confirm", False)) or ("HM_BEAR_EXIT" in ev_types)
    w_hm_caut = bool(latest_row.get("hm_bear_caution", False)) or ("HM_BEAR_CAUTION" in ev_types)
    ema_bear = any(t in ev_types for t in ("EMA_50_100_BEAR", "EMA_50_200_BEAR", "EMA_100_200_BEAR"))
    candle_bear = any(t in ev_types for t in ("BEARISH_ENGULF", "SHOOTING_STAR"))

    action = "MONITOR"
    urgency = "LOW"
    reasons: list[str] = []

    is_exited_watch = (holding.status == "EXITED_WATCH") or (not holding.in_position)

    if not is_exited_watch:
        hard_floor_break = "OPEN_BELOW_FLOOR" in ev_types or "SUPPORT_BREAKDOWN" in ev_types
        sz_fail = "FAILED_BREAKOUT" in ev_types or "SUPPLY_REJECTION" in ev_types

        if eff_sl and close <= eff_sl:
            action = "SL_BREACHED_EXIT"
            urgency = "CRITICAL"
            reasons.append(f"EOD close ({close:.2f}) breached Stop Loss ({eff_sl:.2f}); exit to protect capital.")
        elif hard_floor_break or (sz_fail and st_reg != "Buy/Buy"):
            action = "EXIT_REVIEW" if holding.mode == "TACTICAL" else "PARTIAL_TRIM_REVIEW"
            urgency = "HIGH"
            reasons.append(f"Structural floor break / supply failure in {st_reg} regime.")
        elif w_hm_bear or ema_bear:
            action = "EXIT_OR_PARTIAL_BOOK"
            urgency = "HIGH"
            trig = "Weekly HM crossed into red zone" if w_hm_bear else "Bearish Weekly EMA crossover"
            reasons.append(f"{trig}; exit or book partial profits before deeper drawdown.")
        elif candle_bear or d_hm_bear:
            action = "FOCUS_EXIT_WATCH"
            urgency = "MEDIUM"
            trig = "Bearish weekly candle" if candle_bear else "Daily HM crossed into red zone"
            reasons.append(f"{trig} detected; tighten SL to {eff_sl:.2f} and watch closely.")
        elif eff_t3 and close >= eff_t3:
            action = "TARGET_3_HIT"
            urgency = "HIGH"
            reasons.append(f"Reached T3 ({eff_t3:.2f}); book major profits or trail SL tightly.")
        elif eff_t2 and close >= eff_t2:
            action = "TARGET_2_HIT"
            urgency = "MEDIUM"
            reasons.append(f"Reached T2 ({eff_t2:.2f}); trail SL above T1 ({eff_t1:.2f}).")
        elif eff_t1 and close >= eff_t1:
            action = "TARGET_1_HIT"
            urgency = "MEDIUM"
            reasons.append(f"Reached confluence target T1 ({eff_t1:.2f}); book partial or watch breakout.")
        elif d_hm_caut or w_hm_caut or "SUPPLY_APPROACH" in ev_types:
            action = "CAUTION_WATCH"
            urgency = "LOW"
            reasons.append("HM momentum cooling / testing overhead resistance; monitor EOD close.")
        else:
            action = "HOLD"
            reasons.append(f"Intact structure ({st_reg}); SL @ {eff_sl:.2f}, T1 @ {eff_t1:.2f}.")
    else:
        w_hm_bull = bool(latest_row.get("hm_bull_zone", False)) or bool(latest_row.get("hm_early_white", False))
        d_hm_bull = bool(latest_row.get("d_hm_bull_zone", False)) or bool(latest_row.get("d_hm_early_white", False))
        ema_bull = any(t in ev_types for t in ("EMA_50_100_BULL", "EMA_50_200_BULL", "EMA_100_200_BULL"))

        if "SHAKEOUT_REENTRY" in ev_types:
            action = "REENTRY_SHAKEOUT"
            urgency = "HIGH"
            reasons.append("Shakeout re-entry triggered above prior rejection zone.")
        elif any(t in ev_types for t in ("SUPPLY_BREAKOUT", "BREAKOUT_RETEST", "CONFLUENCE_BASE", "SUPPORT_RECLAIM")) or ema_bull:
            action = "REENTRY_TRIGGERED"
            urgency = "HIGH"
            reasons.append("Bullish breakout / EMA golden cross re-entry trigger active.")
        elif any(t in ev_types for t in ("STRICT_ENGULF", "NEAR_ENGULF", "MORNING_STAR", "HAMMER_REJECT", "ST_BOUNCE")) and (w_hm_bull or d_hm_bull):
            action = "REENTRY_RADAR"
            urgency = "MEDIUM"
            reasons.append("Bullish reversal candle + HM recovery; ready for staged re-entry.")
        elif d_hm_bull and st_reg == "Buy/Buy":
            action = "EARLY_HM_RADAR"
            urgency = "LOW"
            reasons.append("Daily HM bullish inside Buy/Buy regime; watch for trigger candle.")
        else:
            action = "WAIT_FOR_SETUP"
            reasons.append("No confirmed re-entry trigger yet.")

    r1_desc = f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f}" if r1 else "Blue sky"
    s1_desc = f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f}" if s1 else "None"
    s2_desc = f"{s2.level_ids[0]} @ {s2.cluster_mid:.2f}" if s2 else "None"

    bull_trigger = (
        f"Confirmed close above {r1.cluster_high:.2f} ({r1.level_ids[0]})"
        if r1 else "Continuation above weekly high"
    )
    bear_invalid = (
        f"EOD close below SL {eff_sl:.2f} / {s1_desc}"
        if eff_sl else f"Close below {s1_desc}"
    )

    pnl_pct = round((close - holding.entry_price) / holding.entry_price * 100.0, 2) if (holding.entry_price and pd.notna(holding.entry_price) and holding.entry_price > 0) else None

    return {
        "isin": holding.isin,
        "symbol": holding.symbol,
        "status": "EXITED_WATCH" if is_exited_watch else "ACTIVE",
        "week_start": str(pd.Timestamp(latest_row["week_start"]).date()),
        "is_confirmed": bool(latest_row["is_confirmed"]),
        "close": round(close, 2),
        "entry_price": holding.entry_price,
        "pnl_pct": pnl_pct,
        "stop_loss": eff_sl,
        "target_1": eff_t1,
        "target_2": eff_t2,
        "target_3": eff_t3,
        "st_regime": st_reg,
        "policy_mode": holding.mode,
        "action": action,
        "urgency": urgency,
        "events": ", ".join(f"{e.event_type}[{e.target_id}]" for e in latest_week_events),
        "obstacle_above": r1_desc,
        "floor_below_1": s1_desc,
        "floor_below_2": s2_desc,
        "indicative_rr": ladder["indicative_rr"],
        "bullish_scenario": bull_trigger,
        "bearish_scenario": bear_invalid,
        "rationale": " ".join(reasons),
    }

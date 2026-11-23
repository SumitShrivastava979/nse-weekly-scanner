from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.structure_engine import build_obstacle_ladder
from src.core.zone_registry import ZoneRecord


@dataclass
class EventRecord:
    event_id: str
    isin: str
    symbol: str
    week_start: str
    first_knowable_date: str
    is_confirmed: bool
    event_type: str
    direction: str               # BULLISH | BEARISH | NEUTRAL_WARNING
    target_id: str
    zone_signature: str
    close: float
    st_regime: str
    tier_tag: str
    overhead_tight_flag: bool
    rationale: str


def _make_event(
    isin: str,
    symbol: str,
    wk_start: str,
    know_dt: str,
    is_confirmed: bool,
    event_type: str,
    direction: str,
    target_id: str,
    zone_signature: str,
    close: float,
    st_regime: str,
    tier_tag: str,
    overhead_tight_flag: bool,
    rationale: str,
) -> EventRecord:
    return EventRecord(
        event_id=f"{isin}|{wk_start}|{event_type}|{target_id}",
        isin=isin,
        symbol=symbol,
        week_start=wk_start,
        first_knowable_date=know_dt,
        is_confirmed=is_confirmed,
        event_type=event_type,
        direction=direction,
        target_id=target_id,
        zone_signature=zone_signature,
        close=close,
        st_regime=st_regime,
        tier_tag=tier_tag,
        overhead_tight_flag=overhead_tight_flag,
        rationale=rationale,
    )


def detect_events(
    structure_df: pd.DataFrame,
    zone_snapshots: list[list[ZoneRecord]],
    params: dict[str, Any] | None = None,
) -> list[EventRecord]:
    params = params or {}
    tol = params.get("tolerances_atr_multiples", {})
    win = params.get("research_windows", {})

    near_eng_atr = float(tol.get("near_engulfing_open_gap", 0.15))
    st_prox_atr = float(tol.get("supertrend_proximity", 0.50))
    touch_atr = float(tol.get("zone_touch_band", 0.15))
    retest_atr = float(tol.get("zone_retest_band", 0.25))
    brk_atr = float(tol.get("breakout_buffer", 0.05))
    ct_guard_atr = float(tol.get("countertrend_overhead_guard", 1.50))
    merge_band_atr = float(tol.get("sr_cluster_merge_band", 0.35))

    shakeout_window = int(win.get("shakeout_reentry_weeks", 4))
    base_min_weeks = int(win.get("confluence_base_min_weeks", 3))
    top_pct = float(win.get("close_strength_top_pct", 0.30))
    bot_pct = float(win.get("close_weakness_bottom_pct", 0.30))

    events: dict[str, EventRecord] = {}
    recent_sz_rejections: dict[str, int] = {}
    base_hold_count = 0

    n = len(structure_df)
    for i in range(1, n):
        row = structure_df.iloc[i]
        prev = structure_df.iloc[i - 1]
        zones_prev = zone_snapshots[i - 1]
        zones_now = zone_snapshots[i]

        isin = str(row["isin"])
        symbol = str(row["symbol"])
        wk_start = str(pd.Timestamp(row["week_start"]).date())
        know_dt = str(pd.Timestamp(row["week_end"]).date())
        is_conf = bool(row["is_confirmed"])
        st_reg = str(row["st_regime"])

        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        po, ph, pl, pc = float(prev["open"]), float(prev["high"]), float(prev["low"]), float(prev["close"])
        atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(c * 0.03, 1e-6)

        rng = max(h - l, 1e-9)
        body = abs(c - o)
        prev_body = abs(pc - po)
        is_bull = c > o
        is_bear = c < o
        close_pos = (c - l) / rng
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)

        ladder = build_obstacle_ladder(row, zones_now, merge_band_atr=merge_band_atr)
        upside_atr = ladder["upside_headroom_atr"]
        tight_overhead = bool(pd.notna(upside_atr) and upside_atr < ct_guard_atr)
        regime_tier = "TIER_1_ALIGNED" if st_reg == "Buy/Buy" else "TIER_2_COUNTERTREND"

        def _emit(ev: EventRecord) -> None:
            events[ev.event_id] = ev

        # 1. SYMMETRIC ZONE INTERACTION EVENTS
        prev_map = {z.zone_id: z for z in zones_prev}
        for z in zones_now:
            pz = prev_map.get(z.zone_id)
            if pz is None or pz.state in ("FORMING", "INVALIDATED"):
                continue

            t_tol = touch_atr * atr
            r_tol = retest_atr * atr
            b_buf = brk_atr * atr
            z_sig = z.zone_signature

            if z.origin_type == "RSI_SUPPLY":
                if pz.state == "ACTIVE":
                    touched = h >= (z.zone_low - t_tol) and l <= (z.zone_high + t_tol)

                    if c > z.zone_high + b_buf:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_BREAKOUT", "BULLISH", z.zone_id, z_sig, c, st_reg, regime_tier, tight_overhead,
                                f"Close {c:.2f} broke above {z.zone_id} high ({z.zone_high:.2f}); zone now CANDIDATE_DEMAND.",
                            )
                        )
                        if z.zone_id in recent_sz_rejections:
                            bars_since = i - recent_sz_rejections[z.zone_id]
                            if 1 <= bars_since <= shakeout_window and is_bull and close_pos >= (1.0 - top_pct):
                                _emit(
                                    _make_event(
                                        isin, symbol, wk_start, know_dt, is_conf,
                                        "SHAKEOUT_REENTRY", "BULLISH", z.zone_id, z_sig, c, st_reg, "TIER_1_ALIGNED", tight_overhead,
                                        f"Strong bullish close ({c:.2f}) broke above {z.zone_id} ({z.zone_high:.2f}) {bars_since}w after rejection.",
                                    )
                                )
                                del recent_sz_rejections[z.zone_id]

                    elif h > z.zone_high and c < z.zone_high and (is_bear or close_pos <= bot_pct):
                        recent_sz_rejections[z.zone_id] = i
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "FAILED_BREAKOUT", "BEARISH", z.zone_id, z_sig, c, st_reg, "RISK_EVENT", tight_overhead,
                                f"Pierced above {z.zone_id} high ({z.zone_high:.2f}) but closed weak at {c:.2f} (touch #{z.touch_count}).",
                            )
                        )

                    elif touched and (is_bear or close_pos <= bot_pct) and c < z.zone_low:
                        recent_sz_rejections[z.zone_id] = i
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_REJECTION", "BEARISH", z.zone_id, z_sig, c, st_reg, "RISK_EVENT", tight_overhead,
                                f"Rejected at {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] closing at {c:.2f} (touch #{z.touch_count}).",
                            )
                        )

                    elif touched:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPLY_APPROACH", "NEUTRAL_WARNING", z.zone_id, z_sig, c, st_reg, "RISK_EVENT", tight_overhead,
                                f"Price testing {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] (touch #{z.touch_count}); breakout unconfirmed.",
                            )
                        )

                elif pz.state in ("BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED"):
                    if z.state == "CONFIRMED_FLIPPED" and l <= z.zone_high + r_tol and l >= z.zone_low - r_tol and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "BREAKOUT_RETEST", "BULLISH", z.zone_id, z_sig, c, st_reg, regime_tier, tight_overhead,
                                f"Retested former supply {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] and held as confirmed support.",
                            )
                        )

            elif z.origin_type == "RSI_DEMAND":
                if pz.state == "ACTIVE":
                    if pc <= z.zone_high and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "DEMAND_RECOVERY", "BULLISH", z.zone_id, z_sig, c, st_reg, regime_tier, tight_overhead,
                                f"Recovered above demand zone {z.zone_id} high ({z.zone_high:.2f}) at {c:.2f}.",
                            )
                        )
                    elif pc > z.zone_high and l <= z.zone_high + r_tol and l >= z.zone_low - r_tol and c > z.zone_high and is_bull:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "DEMAND_RETEST", "BULLISH", z.zone_id, z_sig, c, st_reg, regime_tier, tight_overhead,
                                f"Retested demand zone {z.zone_id} [{z.zone_low:.2f}-{z.zone_high:.2f}] and closed bullishly at {c:.2f}.",
                            )
                        )
                    elif c < z.zone_low - b_buf:
                        _emit(
                            _make_event(
                                isin, symbol, wk_start, know_dt, is_conf,
                                "SUPPORT_BREAKDOWN", "BEARISH", z.zone_id, z_sig, c, st_reg, "RISK_EVENT", tight_overhead,
                                f"Broke below demand zone {z.zone_id} low ({z.zone_low:.2f}) closing at {c:.2f}.",
                            )
                        )
                elif pz.state == "BROKEN_CANDIDATE_FLIP" and c > z.zone_high and is_bull:
                    _emit(
                        _make_event(
                            isin, symbol, wk_start, know_dt, is_conf,
                            "SUPPORT_RECLAIM", "BULLISH", z.zone_id, z_sig, c, st_reg, regime_tier, tight_overhead,
                            f"Reclaimed broken demand zone {z.zone_id} high ({z.zone_high:.2f}) at {c:.2f}.",
                        )
                    )

        # 2. STRUCTURAL FLOOR & EMA CROSSOVER EVENTS
        for lvl_col in ["Y_P", "W_EMA_100", "W_EMA_200", "st_10_line"]:
            if lvl_col not in row.index or pd.isna(row[lvl_col]) or pd.isna(prev[lvl_col]):
                continue
            lvl_val = float(row[lvl_col])
            prev_lvl = float(prev[lvl_col])
            if pc >= prev_lvl and o < lvl_val and c < o and c < lvl_val:
                next_sup = ladder["nearest_support_1"]
                ns_txt = f"{next_sup.level_ids[0]} ({next_sup.cluster_mid:.2f})" if next_sup else "None mapped"
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "OPEN_BELOW_FLOOR", "BEARISH", lvl_col, lvl_col, c, st_reg, "RISK_EVENT", tight_overhead,
                        f"Opened ({o:.2f}) and closed red ({c:.2f}) below {lvl_col} ({lvl_val:.2f}); next support: {ns_txt}.",
                    )
                )

        for fast_e, slow_e in [(50, 100), (50, 200), (100, 200)]:
            b_col = f"ema_{fast_e}_{slow_e}_bull_cross"
            r_col = f"ema_{fast_e}_{slow_e}_bear_cross"
            if b_col in row.index and bool(row[b_col]):
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        f"EMA_{fast_e}_{slow_e}_BULL", "BULLISH", f"EMA_{fast_e}_{slow_e}", f"EMA_{fast_e}_{slow_e}", c, st_reg, regime_tier, tight_overhead,
                        f"Weekly EMA {fast_e} crossed above EMA {slow_e} (Golden Cross).",
                    )
                )
            if r_col in row.index and bool(row[r_col]):
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        f"EMA_{fast_e}_{slow_e}_BEAR", "BEARISH", f"EMA_{fast_e}_{slow_e}", f"EMA_{fast_e}_{slow_e}", c, st_reg, "RISK_EVENT", tight_overhead,
                        f"Weekly EMA {fast_e} crossed below EMA {slow_e} (Bearish Death Cross).",
                    )
                )

        # Hilega-Milega Weekly Bearish & Early Reversal Signals
        if bool(row.get("hm_bear_confirm", False)):
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "HM_BEAR_EXIT", "BEARISH", "HM_W", "HM_W", c, st_reg, "RISK_EVENT", tight_overhead,
                    f"Weekly HM EMA(5) crossed below WMA(21) into red zone (RSI9={row.get('hm_rsi9', 0):.1f}).",
                )
            )
        elif bool(row.get("hm_bear_caution", False)):
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "HM_BEAR_CAUTION", "NEUTRAL_WARNING", "HM_W", "HM_W", c, st_reg, "RISK_EVENT", tight_overhead,
                    f"Weekly HM momentum fading out of green zone (RSI9={row.get('hm_rsi9', 0):.1f}).",
                )
            )

        ema200 = row.get("W_EMA_200", np.nan)
        active_dzs = [z for z in zones_now if z.origin_type == "RSI_DEMAND" and z.state in ("ACTIVE", "FORMING")]
        near_ema200 = pd.notna(ema200) and (l <= float(ema200) + 0.75 * atr) and (c >= float(ema200) - 0.50 * atr)
        holding_dz = any(l <= z.zone_high + 0.5 * atr and c >= z.zone_low for z in active_dzs)
        if near_ema200 and holding_dz:
            base_hold_count += 1
        elif base_hold_count >= base_min_weeks and is_bull and close_pos >= (1.0 - top_pct) and c > ph:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "CONFLUENCE_BASE", "BULLISH", "W_EMA_200_DZ_BASE", "W_EMA_200_DZ_BASE", c, st_reg, "TIER_1_ALIGNED", tight_overhead,
                    f"Bullish expansion ({c:.2f}) after {base_hold_count}-week absorption base at W_EMA_200 + Demand Zone.",
                )
            )
            base_hold_count = 0
        else:
            if not (near_ema200 or holding_dz):
                base_hold_count = 0

        # 3. BULLISH & BEARISH CANDLESTICK DETECTORS
        prev_bear = pc < po
        prev_bull = pc > po

        if prev_bear and is_bull and o <= pc and c > po and body >= prev_body:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "STRICT_ENGULF", "BULLISH", "CANDLE", "CANDLE", c, st_reg, regime_tier, tight_overhead,
                    f"Strict bullish engulfing ({o:.2f}->{c:.2f}) in {st_reg} regime.",
                )
            )
        elif prev_bear and is_bull and (pc < o <= pc + near_eng_atr * atr) and c > po and body >= prev_body:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "NEAR_ENGULF", "BULLISH", "CANDLE", "CANDLE", c, st_reg, regime_tier, tight_overhead,
                    f"Near-bullish engulfing (gap within {near_eng_atr} ATR) in {st_reg} regime.",
                )
            )

        if prev_bull and is_bear and o >= pc and c < po and body >= prev_body:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "BEARISH_ENGULF", "BEARISH", "CANDLE", "CANDLE", c, st_reg, "RISK_EVENT", tight_overhead,
                    f"Bearish engulfing ({o:.2f}->{c:.2f}) warning.",
                )
            )

        if i >= 2:
            p2 = structure_df.iloc[i - 2]
            p2o, p2c = float(p2["open"]), float(p2["close"])
            p2_body = abs(p2c - p2o)
            if (
                p2c < p2o
                and p2_body >= 0.4 * atr
                and prev_body <= 0.45 * p2_body
                and is_bull
                and c >= (p2o + p2c) / 2.0
            ):
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "MORNING_STAR", "BULLISH", "CANDLE", "CANDLE", c, st_reg, regime_tier, tight_overhead,
                        f"3-week Morning Star closing at {c:.2f} in {st_reg} regime.",
                    )
                )

        if lower_wick >= 2.0 * max(body, 0.05 * rng) and upper_wick <= 0.25 * rng and close_pos >= 0.65:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "HAMMER_REJECT", "BULLISH", "CANDLE", "CANDLE", c, st_reg, regime_tier, tight_overhead,
                    f"Hammer / bullish rejection wick closing at {c:.2f} in {st_reg} regime.",
                )
            )

        if upper_wick >= 2.0 * max(body, 0.05 * rng) and lower_wick <= 0.25 * rng and close_pos <= 0.35:
            _emit(
                _make_event(
                    isin, symbol, wk_start, know_dt, is_conf,
                    "SHOOTING_STAR", "BEARISH", "CANDLE", "CANDLE", c, st_reg, "RISK_EVENT", tight_overhead,
                    f"Shooting star upper-wick rejection at {h:.2f} closing at {c:.2f}.",
                )
            )

        bull_sts = []
        if int(row["st_7_trend"]) == 1 and pd.notna(row["st_7_line"]):
            bull_sts.append(("ST_7_3", float(row["st_7_line"])))
        if int(row["st_10_trend"]) == 1 and pd.notna(row["st_10_line"]):
            bull_sts.append(("ST_10_3", float(row["st_10_line"])))
        if bull_sts and is_bull:
            st_name, st_val = max(bull_sts, key=lambda x: x[1])
            dist_atr = (l - st_val) / atr
            if -0.25 <= dist_atr <= st_prox_atr and c > st_val:
                _emit(
                    _make_event(
                        isin, symbol, wk_start, know_dt, is_conf,
                        "ST_BOUNCE", "BULLISH", st_name, st_name, c, st_reg, regime_tier, tight_overhead,
                        f"Bullish bounce within {dist_atr:.2f} ATR of {st_name} ({st_val:.2f}) in {st_reg} regime.",
                    )
                )

    return sorted(events.values(), key=lambda e: (e.week_start, e.event_type, e.target_id))

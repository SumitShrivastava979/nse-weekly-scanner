from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / "data" / "parquet" / "daily_by_isin").mkdir(parents=True, exist_ok=True)

FILES: dict[str, str] = {}

# 1. Add zone_signature to ZoneRecord in src/core/zone_registry.py
zr_path = ROOT / "src" / "core" / "zone_registry.py"
zr_text = zr_path.read_text(encoding="utf-8")
if "zone_signature" not in zr_text:
    zr_text = zr_text.replace(
        "    boundary_history: list[dict[str, Any]] = field(default_factory=list)",
        "    boundary_history: list[dict[str, Any]] = field(default_factory=list)\n\n"
        "    @property\n"
        "    def zone_signature(self) -> str:\n"
        "        return f\"{self.isin}|{self.origin_type}|{self.zone_low:.2f}|{self.zone_high:.2f}\"",
    )
    zr_path.write_text(zr_text, encoding="utf-8")
    print("Updated src/core/zone_registry.py with zone_signature.")

# 2. Update src/scanner/event_engine.py to separate regime tiering from overhead_tight_flag
FILES["src/scanner/event_engine.py"] = r'''from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.structure_engine import build_obstacle_ladder
from src.core.zone_registry import ZoneRecord


@dataclass
class EventRecord:
    event_id: str                # isin|week_start|event_type|target_id
    isin: str
    symbol: str
    week_start: str
    first_knowable_date: str
    is_confirmed: bool
    event_type: str
    direction: str               # BULLISH | BEARISH | NEUTRAL_WARNING
    target_id: str               # zone_id or level_id or PATTERN
    zone_signature: str          # Groups coincident multi-RSI zones for clean display
    close: float
    st_regime: str
    tier_tag: str                # TIER_1_ALIGNED | TIER_2_COUNTERTREND | RISK_EVENT
    overhead_tight_flag: bool    # True if nearest resistance < countertrend_overhead_guard ATR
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

        # 2. STRUCTURAL FLOOR EVENTS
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

        # 3. CANDLESTICK & SUPERTREND BOUNCE DETECTORS
        prev_bear = pc < po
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
'''

# 3. Build src/data/universe_master.py
FILES["src/data/universe_master.py"] = r'''from __future__ import annotations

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
'''

# 4. Build src/data/bulk_backfill.py
FILES["src/data/bulk_backfill.py"] = r'''from __future__ import annotations

import argparse
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_BY_ISIN_DIR = PARQUET_DIR / "daily_by_isin"
DAILY_BY_ISIN_DIR.mkdir(parents=True, exist_ok=True)


class HistoricalDataProvider(ABC):
    @abstractmethod
    def fetch_daily(self, symbol: str, isin: str, start: str) -> pd.DataFrame:
        raise NotImplementedError


class YahooHistoricalProvider(HistoricalDataProvider):
    def fetch_daily(self, symbol: str, isin: str, start: str = "2016-01-01") -> pd.DataFrame:
        hist = yf.Ticker(f"{symbol}.NS").history(start=start, auto_adjust=False, actions=True)
        if hist.empty:
            return pd.DataFrame()

        hist = hist.reset_index()
        dt = pd.to_datetime(hist["Date"])
        if dt.dt.tz is not None:
            dt = dt.dt.tz_localize(None)
        hist["trade_date"] = dt.dt.date
        hist["symbol"] = symbol
        hist["isin"] = isin

        hist = hist.rename(
            columns={
                "Open": "open_unadj",
                "High": "high_unadj",
                "Low": "low_unadj",
                "Close": "close_unadj",
                "Adj Close": "close_adj",
                "Volume": "volume",
                "Dividends": "yf_dividend",
                "Stock Splits": "yf_split",
            }
        )
        hist["adj_factor"] = hist["close_adj"] / hist["close_unadj"]
        for col in ["open", "high", "low", "close"]:
            hist[f"{col}_adj"] = hist[f"{col}_unadj"] * hist["adj_factor"]
            hist[f"{col}_split_adj"] = hist[f"{col}_unadj"]

        cols = [
            "symbol", "isin", "trade_date",
            "open_unadj", "high_unadj", "low_unadj", "close_unadj",
            "open_split_adj", "high_split_adj", "low_split_adj", "close_split_adj",
            "open_adj", "high_adj", "low_adj", "close_adj",
            "adj_factor", "volume", "yf_dividend", "yf_split",
        ]
        return hist[cols].drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)


def select_stratified_sample(master: pd.DataFrame, total_stocks: int = 100) -> pd.DataFrame:
    """
    Selects a stratified multi-cap sample across Q1_LARGE, Q2_MID, Q3_SMALL, and Q4_MICRO
    so hypothesis testing is never biased toward Nifty 50 survivors alone.
    """
    eq = master[master["is_eq_series"]].copy()
    per_tier = max(1, total_stocks // 4)
    chunks = []
    for tier in ["Q1_LARGE", "Q2_MID", "Q3_SMALL", "Q4_MICRO"]:
        sub = eq[eq["liquidity_tier"] == tier]
        take = min(len(sub), per_tier)
        if take > 0:
            chunks.append(sub.sample(n=take, random_state=42))
    sample_df = pd.concat(chunks, ignore_index=True)

    # Always ensure MACPOWER and SAMBHV are included in the validation sample
    must_have = eq[eq["symbol"].isin(["MACPOWER", "SAMBHV"])]
    sample_df = pd.concat([must_have, sample_df], ignore_index=True).drop_duplicates(subset=["ISIN"])
    return sample_df.head(total_stocks).reset_index(drop=True)


def run_backfill(
    sample_size: int | None = 100,
    start_date: str = "2016-01-01",
    pause_seconds: float = 0.35,
    force_refresh: bool = False,
) -> None:
    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError("Run `python -m src.data.universe_master` first.")

    master = pd.read_parquet(UNIVERSE_FILE)
    if sample_size is not None:
        targets = select_stratified_sample(master, total_stocks=sample_size)
        print(f"Selected stratified sample of {len(targets)} EQ stocks across all 4 liquidity tiers.")
    else:
        targets = master[master["is_research_universe"]].copy().reset_index(drop=True)
        print(f"Selected FULL NSE Research Universe: {len(targets)} stocks.")

    provider = YahooHistoricalProvider()
    downloaded, skipped, failed = 0, 0, 0

    for idx, row in targets.iterrows():
        isin = str(row["ISIN"])
        sym = str(row["symbol"])
        out_path = DAILY_BY_ISIN_DIR / f"{isin}.parquet"

        if out_path.exists() and not force_refresh:
            skipped += 1
            continue

        try:
            df = provider.fetch_daily(sym, isin, start=start_date)
            if df.empty:
                failed += 1
                print(f"[{idx + 1}/{len(targets)}] EMPTY  {sym} ({isin})")
            else:
                df.to_parquet(out_path, index=False)
                downloaded += 1
                if downloaded % 10 == 0 or downloaded <= 5:
                    print(
                        f"[{idx + 1}/{len(targets)}] SAVED  {sym:<14} ({isin}) | "
                        f"bars={len(df):<4} | {df['trade_date'].min()} -> {df['trade_date'].max()}"
                    )
        except Exception as exc:
            failed += 1
            print(f"[{idx + 1}/{len(targets)}] ERROR  {sym} ({isin}): {exc}")

        time.sleep(pause_seconds)

    print(
        f"\nBackfill batch finished | Downloaded: {downloaded} | "
        f"Already Cached (Resumed): {skipped} | Empty/Failed: {failed}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NSE ISIN-indexed historical backfill")
    parser.add_argument("--sample", type=int, default=100, help="Stratified sample size (use 0 for full universe)")
    parser.add_argument("--start", type=str, default="2016-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="Re-download existing ISIN parquet files")
    args = parser.parse_args()

    sz = None if args.sample == 0 else args.sample
    run_backfill(sample_size=sz, start_date=args.start, force_refresh=args.force)
'''

for rel_path, content in FILES.items():
    target = ROOT / rel_path
    target.write_text(content, encoding="utf-8")
    print(f"Wrote {rel_path}")

print("\nPhase B setup complete.")
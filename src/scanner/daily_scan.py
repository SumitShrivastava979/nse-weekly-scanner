from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from src.core.structure_engine import build_market_structure, build_obstacle_ladder
from src.core.zone_registry import build_zone_history
from src.data.screener_fundamentals import refresh_fundamentals_cache
from src.portfolio import evaluate_portfolio_holdings, load_portfolio
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
DB_FILE = ROOT / "data" / "scanner_state.duckdb"

PRIMARY_REVERSAL_SET = {
    "STRICT_ENGULF",
    "NEAR_ENGULF",
    "PARTIAL_ENGULF",
    "MORNING_STAR",
    "NEAR_MORNING_STAR",
    "SHAKEOUT_RECLAIM",
}
SECONDARY_CANDLE_SET = {"HAMMER_REJECT"}
CANDLE_SET = PRIMARY_REVERSAL_SET | SECONDARY_CANDLE_SET
RETEST_SET = {"BREAKOUT_RETEST", "DEMAND_RETEST", "ST_BOUNCE", "DEMAND_RECOVERY", "SUPPORT_RECLAIM"}
GOLDEN_CROSS_SET = {"EMA_50_100_BULL", "EMA_50_200_BULL", "EMA_100_200_BULL"}


def compute_granular_score(
    struct_df: pd.DataFrame,
    bar_idx: int,
    ev_types: set[str],
    ladder: dict[str, Any],
    deliv_pct: float,
    params: dict[str, Any] | None = None,
    latest_zones: list[Any] | None = None,
    clean_events: list[Any] | None = None,
) -> tuple[float, str]:
    tol = (params or {}).get("tolerances_atr_multiples", {})
    max_body_atr = float(tol.get("max_candle_body_atr", 2.2))
    max_ema20_ext_atr = float(tol.get("max_ema20_extension_atr", 2.8))
    max_brk_ext_atr = float(tol.get("max_breakout_extension_atr", 1.5))

    row = struct_df.iloc[bar_idx]
    o = float(row["open"])
    c = float(row["close"])
    l = float(row["low"])
    body = abs(c - o)
    atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(c * 0.03, 1e-6)
    st_reg = str(row["st_regime"])

    w_rsi9 = row.get("hm_rsi9", np.nan)
    prev_w_rsi9 = struct_df.iloc[bar_idx - 1].get("hm_rsi9", np.nan) if bar_idx >= 1 else np.nan
    hm_green = pd.notna(w_rsi9) and float(w_rsi9) >= 50.0
    hm_turned_green = pd.notna(prev_w_rsi9) and float(prev_w_rsi9) < 50.0 and hm_green
    w_bull = bool(row.get("hm_bull_zone", False))
    w_white = bool(row.get("hm_early_white", False))
    w_cross = bool(row.get("hm_bull_cross", False))

    closed_above_sd_zone = bool(
        ev_types & {"SUPPLY_BREAKOUT", "DEMAND_RECOVERY", "SUPPORT_RECLAIM", "BREAKOUT_RETEST", "DEMAND_RETEST"}
    ) or any(
        c > float(z.zone_high) and l <= float(z.zone_high) + 0.5 * atr
        for z in (latest_zones or [])
        if getattr(z, "state", None) in ("ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED")
    )

    has_brk = "SUPPLY_BREAKOUT" in ev_types
    has_shk = "SHAKEOUT_REENTRY" in ev_types
    has_reclaim = "SHAKEOUT_RECLAIM" in ev_types
    has_primary_rev = bool(ev_types & PRIMARY_REVERSAL_SET)
    qualifying_cnd = set(ev_types & PRIMARY_REVERSAL_SET)
    if hm_green or hm_turned_green or closed_above_sd_zone:
        qualifying_cnd |= (ev_types & SECONDARY_CANDLE_SET)
    has_cnd = bool(qualifying_cnd)
    has_ret = bool(ev_types & RETEST_SET)
    has_base = "CONFLUENCE_BASE" in ev_types

    lookback_start = max(0, bar_idx - 3)
    recent_slice = struct_df.iloc[lookback_start : bar_idx + 1]
    recent_gc = any(
        col in recent_slice.columns and bool(recent_slice[col].fillna(False).any())
        for col in ["ema_50_100_bull_cross", "ema_50_200_bull_cross", "ema_100_200_bull_cross"]
    )

    key_levels = [
        row.get(k)
        for k in ["W_EMA_100", "W_EMA_200", "Y_P", "HY_P", "Y_Fib_S1", "Y_Fib_S2", "HY_Fib_S1"]
        if k in row.index and pd.notna(row.get(k))
    ]
    at_major_support = any(abs(l - float(lv)) <= 0.45 * atr and c >= float(lv) - 0.20 * atr for lv in key_levels)
    near_any_ema = any(
        k in row.index and pd.notna(row.get(k)) and abs(l - float(row[k])) <= 0.40 * atr and c >= float(row[k])
        for k in ["W_EMA_20", "W_EMA_50", "W_EMA_100", "W_EMA_200"]
    )

    is_post_downtrend_rev = (st_reg != "Buy/Buy") and (
        has_primary_rev or ((has_cnd or has_base) and (at_major_support or recent_gc))
    )

    # Gate 1: Must be Buy/Buy OR verified post-downtrend reversal / golden cross
    if st_reg != "Buy/Buy" and not is_post_downtrend_rev and not (st_reg == "Buy/Sell" and recent_gc and (has_cnd or has_ret)):
        return 0.0, "NONE"

    # Gate 2: Require decisive trigger (reject standalone secondary candles & mid-air retests)
    if not (
        has_shk
        or has_brk
        or has_base
        or recent_gc
        or has_primary_rev
        or (has_cnd and (has_ret or at_major_support or near_any_ema))
    ):
        return 0.0, "NONE"

    # Gate 3: Active Weekly HM support & not overextended (>= 75)
    if pd.isna(w_rsi9) or float(w_rsi9) >= 75.0 or not (w_bull or hm_green or hm_turned_green or w_white or w_cross):
        return 0.0, "NONE"

    # Gate 4: Minimum overhead room (avoid buying directly into an immediate resistance ceiling)
    rr = ladder.get("indicative_rr", np.nan)
    up_atr = ladder.get("upside_headroom_atr", np.nan)
    has_room = (pd.notna(rr) and rr >= 0.45) or (pd.notna(up_atr) and up_atr >= 0.65)
    if not has_room and not (has_shk or has_brk):
        return 0.0, "NONE"

    # Gate 5: Anti-chase Extension Guard
    if body > max_body_atr * atr:
        return 0.0, "NONE"
    e20 = row.get("W_EMA_20", np.nan)
    if pd.notna(e20) and (c - float(e20)) > max_ema20_ext_atr * atr:
        return 0.0, "NONE"
    if has_brk and clean_events and latest_zones:
        brk_ids = {e.target_id for e in clean_events if e.event_type == "SUPPLY_BREAKOUT"}
        brk_zones = [z for z in latest_zones if z.zone_id in brk_ids]
        if brk_zones and all((c - float(z.zone_high)) > max_brk_ext_atr * atr for z in brk_zones):
            return 0.0, "NONE"

    # --- PILLAR 1: SuperTrend Regime (24 pts) ---
    p1_st = 0.0
    if st_reg == "Buy/Buy":
        p1_st = 21.0
        if bar_idx >= 3:
            prev_regs = set(struct_df.iloc[bar_idx - 3 : bar_idx]["st_regime"].astype(str))
            if any(r != "Buy/Buy" for r in prev_regs):
                p1_st += 3.0
    elif st_reg == "Buy/Sell":
        p1_st = 16.0 if (has_primary_rev or recent_gc or at_major_support) else 11.0
    else:
        p1_st = (14.0 if has_primary_rev else 12.0) if is_post_downtrend_rev else 0.0

    # --- PILLAR 2: Weekly EMAs 50/100/200 & Golden Crosses (18 pts) ---
    e50 = row.get("W_EMA_50", np.nan)
    e100 = row.get("W_EMA_100", np.nan)
    e200 = row.get("W_EMA_200", np.nan)
    p2_ema = 0.0
    if pd.notna(e50) and pd.notna(e100) and pd.notna(e200) and c > e50 > e100 > e200:
        p2_ema += 11.0
    elif pd.notna(e50) and pd.notna(e200) and c > e50 > e200:
        p2_ema += 8.5
    elif pd.notna(e50) and c > e50:
        p2_ema += 5.5
    elif at_major_support or has_primary_rev:
        p2_ema += 4.5

    if recent_gc:
        p2_ema += 5.0
    if near_any_ema and (has_cnd or has_ret):
        p2_ema += 2.0
    p2_ema = min(18.0, p2_ema)

    # --- PILLAR 3: Structural Trigger, Fib/Pivot Headroom & Delivery (28 pts) ---
    p3_trig = 0.0
    setup_label = "NONE"
    strict_rev_hits = qualifying_cnd & {"STRICT_ENGULF", "MORNING_STAR"}
    near_rev_hits = qualifying_cnd & {"PARTIAL_ENGULF", "NEAR_ENGULF", "NEAR_MORNING_STAR"}

    if has_shk:
        p3_trig = 18.0
        setup_label = "SHAKEOUT_REENTRY"
    elif has_brk and has_cnd:
        p3_trig = 17.0
        setup_label = "BREAKOUT + BULL_CANDLE"
    elif has_reclaim:
        p3_trig = 16.0
        setup_label = "SHAKEOUT_RECLAIM" if st_reg == "Buy/Buy" else "REVERSAL_SHAKEOUT_RECLAIM"
    elif has_brk:
        p3_trig = 15.5
        setup_label = "SUPPLY_BREAKOUT"
    elif has_base:
        p3_trig = 15.0
        setup_label = "CONFLUENCE_BASE"
    elif strict_rev_hits:
        cnd_name = sorted(strict_rev_hits)[0]
        p3_trig = 16.0 if has_ret else 15.5
        setup_label = f"REVERSAL_{cnd_name}" if st_reg != "Buy/Buy" else cnd_name
    elif near_rev_hits:
        cnd_name = sorted(near_rev_hits)[0]
        p3_trig = 15.5 if has_ret else 14.5
        setup_label = f"REVERSAL_{cnd_name}" if st_reg != "Buy/Buy" else cnd_name
    elif is_post_downtrend_rev:
        p3_trig = 14.5
        cnd_name = sorted(qualifying_cnd)[0] if qualifying_cnd else "BASE"
        setup_label = f"REVERSAL_{cnd_name}"
    elif has_cnd and has_ret:
        p3_trig = 14.5
        setup_label = "SUPPORT_RETEST + CANDLE"
    elif recent_gc and (has_cnd or has_ret):
        p3_trig = 14.0
        setup_label = "GOLDEN_CROSS_TRIGGER"
    elif has_cnd and (at_major_support or near_any_ema):
        p3_trig = 13.0
        setup_label = sorted(qualifying_cnd)[0]
    elif recent_gc:
        p3_trig = 11.5
        setup_label = sorted(ev_types & GOLDEN_CROSS_SET)[0] if (ev_types & GOLDEN_CROSS_SET) else "EMA_GOLDEN_CROSS"

    p3_room = 1.5
    if pd.notna(rr) and rr >= 1.8:
        p3_room = 7.0
    elif (pd.notna(rr) and rr >= 1.0) or (pd.notna(up_atr) and up_atr >= 1.5):
        p3_room = 5.0
    elif (pd.notna(rr) and rr >= 0.5) or (pd.notna(up_atr) and up_atr >= 0.8):
        p3_room = 3.0

    p3_deliv = 3.0 if (pd.notna(deliv_pct) and deliv_pct >= 50.0) else (1.5 if (pd.notna(deliv_pct) and deliv_pct >= 40.0) else 0.0)
    p3_struct = min(28.0, p3_trig + p3_room + p3_deliv)

    # --- PILLAR 4: Hilega-Milega Multi-TF (25 pts: Weekly 16 + Monthly 5 + Daily 4) ---
    p4_w = 16.0 if w_bull else (13.0 if hm_green else (11.0 if (w_cross or w_white) else 0.0))

    m_rsi9 = row.get("m_hm_rsi9", np.nan)
    m_bull = bool(row.get("m_hm_bull_zone", False))
    m_white = bool(row.get("m_hm_early_white", False))
    p4_m = 0.0
    if pd.notna(m_rsi9):
        if m_rsi9 >= 83.0:
            p4_m = 0.0
        elif m_bull and m_rsi9 < 75.0:
            p4_m = 5.0
        elif m_rsi9 > 50.0 or m_white:
            p4_m = 3.0

    d_bull = bool(row.get("d_hm_bull_zone", False))
    d_white = bool(row.get("d_hm_early_white", False))
    d_rsi9 = row.get("d_hm_rsi9", np.nan)
    p4_d = 4.0 if d_bull else (2.5 if (pd.notna(d_rsi9) and d_rsi9 > 50.0) or d_white else 0.0)
    p4_hm = min(25.0, p4_w + p4_m + p4_d)

    # --- PILLAR 5: Ehlers Fisher Transform(10) (5 pts) ---
    ef_bull = bool(row.get("ef_10_bull", False))
    ef_zero = bool(row.get("ef_10_zero_cross", False))
    p5_ef = (3.0 if ef_bull else 0.0) + (2.0 if ef_zero else 0.0)

    harmony = 2.0 if (st_reg == "Buy/Buy" and w_bull and pd.notna(e50) and pd.notna(e200) and c > e50 > e200) else 0.0
    total = round(min(100.0, p1_st + p2_ema + p3_struct + p4_hm + p5_ef + harmony), 1)
    return total, setup_label


def _score_symbol(args: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any] | None]) -> dict[str, Any] | None:
    fp_str, meta, params, hold_dict = args
    try:
        daily = pd.read_parquet(fp_str)
        if len(daily) < 25:
            return None

        struct = build_market_structure(
            daily,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        if struct.empty:
            return None

        rz_cfg = params["indicators"]["rsi_zones"]
        tol = params["tolerances_atr_multiples"]
        zones, snaps = build_zone_history(
            struct,
            rsi_lengths=rz_cfg["lengths"],
            ob=rz_cfg["overbought"],
            os_level=rz_cfg["oversold"],
            confirm_bars=rz_cfg["confirmation_bars"],
            touch_band_atr=tol["zone_touch_band"],
            retest_band_atr=tol["zone_retest_band"],
            breakout_buf_atr=tol["breakout_buffer"],
            invalid_buf_atr=tol["invalidation_buffer"],
        )
        events = detect_events(struct, snaps, params)

        last_idx = len(struct) - 1
        last = struct.iloc[last_idx]
        last_wk = str(pd.Timestamp(last["week_start"]).date())
        wk_events = [e for e in events if e.week_start == last_wk]

        dedup_map: dict[tuple[str, str], Any] = {}
        for e in wk_events:
            k = (e.event_type, e.zone_signature)
            if k not in dedup_map or "_R21_" in e.target_id or "_R14_" in e.target_id:
                dedup_map[k] = e
        clean_events = list(dedup_map.values())

        ev_types = {e.event_type for e in clean_events}
        st_reg = str(last["st_regime"])
        is_conf = bool(last["is_confirmed"])
        deliv = meta.get("median_delivery_pct", np.nan)

        ladder = build_obstacle_ladder(last, snaps[-1], merge_band_atr=tol["sr_cluster_merge_band"])
        score, setup_label = compute_granular_score(
            struct,
            last_idx,
            ev_types,
            ladder,
            deliv,
            params=params,
            latest_zones=snaps[-1],
            clean_events=clean_events,
        )

        r1 = ladder["nearest_resistance_1"]
        s1 = ladder["nearest_support_1"]

        brief = None
        if hold_dict is not None:
            hp = HoldingProfile(
                isin=hold_dict["isin"],
                symbol=hold_dict["symbol"],
                mode=hold_dict["mode"],
                in_position=bool(hold_dict["in_position"]),
                entry_price=hold_dict.get("entry_price"),
            )
            brief = evaluate_position_and_brief(
                hp, last, snaps[-1], clean_events, merge_band_atr=tol["sr_cluster_merge_band"]
            )

        row_out = {
            "isin": str(last["isin"]),
            "symbol": str(last["symbol"]),
            "week_start": last_wk,
            "week_end": str(pd.Timestamp(last["week_end"]).date()),
            "is_confirmed": is_conf,
            "is_tradable": bool(meta["is_tradable_universe"]),
            "liquidity_tier": str(meta["liquidity_tier"]),
            "median_turnover_cr": round(float(meta["median_turnover_inr"]) / 1e7, 2) if pd.notna(meta["median_turnover_inr"]) else 0.0,
            "median_delivery_pct": round(float(deliv), 1) if pd.notna(deliv) else np.nan,
            "close": round(float(last["close"]), 2),
            "rsi_14": round(float(last["rsi_14"]), 1) if pd.notna(last.get("rsi_14")) else np.nan,
            "hm_rsi9": round(float(last["hm_rsi9"]), 1) if pd.notna(last.get("hm_rsi9")) else np.nan,
            "st_regime": st_reg,
            "st_7_line": round(float(last["st_7_line"]), 2) if pd.notna(last.get("st_7_line")) else np.nan,
            "st_10_line": round(float(last["st_10_line"]), 2) if pd.notna(last.get("st_10_line")) else np.nan,
            "setup_label": setup_label,
            "priority_score": score,
            "events_str": ", ".join(f"{e.event_type}[{e.target_id}]" for e in clean_events),
            "obstacle_above": f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f}" if r1 else "Blue Sky",
            "floor_below": f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f}" if s1 else "None",
            "indicative_rr": ladder["indicative_rr"],
            "suggested_sl": ladder["suggested_sl"],
            "suggested_t1": ladder["suggested_t1"],
            "suggested_t2": ladder["suggested_t2"],
            "suggested_t3": ladder["suggested_t3"],
            "bucket": (
                "CONFIRMED_PRIORITY" if (score >= 73.0 and is_conf)
                else ("DEVELOPING_PRIORITY" if (score >= 73.0 and not is_conf)
                else ("WATCH_CANDIDATE" if score >= 68.5 else "NONE"))
            ),
        }
        return {"scan_row": row_out, "brief": brief}
    except Exception:
        return None


def init_duckdb(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS watchlist_holdings (
            isin VARCHAR PRIMARY KEY,
            symbol VARCHAR,
            mode VARCHAR DEFAULT 'TACTICAL',
            in_position BOOLEAN DEFAULT FALSE,
            entry_price DOUBLE,
            stop_loss DOUBLE,
            target_1 DOUBLE,
            target_2 DOUBLE,
            target_3 DOUBLE,
            status VARCHAR DEFAULT 'ACTIVE',
            exit_date VARCHAR,
            exit_price DOUBLE,
            notes VARCHAR
        );
        """
    )
    for col_def in [
        "stop_loss DOUBLE",
        "target_1 DOUBLE",
        "target_2 DOUBLE",
        "target_3 DOUBLE",
        "status VARCHAR DEFAULT 'ACTIVE'",
        "exit_date VARCHAR",
        "exit_price DOUBLE",
    ]:
        con.execute(f"ALTER TABLE watchlist_holdings ADD COLUMN IF NOT EXISTS {col_def}")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS sent_alerts (
            alert_key VARCHAR PRIMARY KEY,
            sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            symbol VARCHAR,
            bucket VARCHAR
        );
        """
    )


def run_full_scan() -> pd.DataFrame:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    master = pd.read_parquet(UNIVERSE_FILE).set_index("ISIN")
    con = duckdb.connect(str(DB_FILE))
    init_duckdb(con)
    holdings_df = con.execute("SELECT * FROM watchlist_holdings").fetchdf()
    hold_map = {str(r["isin"]): dict(r) for _, r in holdings_df.iterrows()}

    files = sorted(DAILY_DIR.glob("*.parquet"))
    tasks = []
    for fp in files:
        isin = fp.stem
        if isin in master.index:
            m = master.loc[isin]
            meta = {
                "is_tradable_universe": bool(m["is_tradable_universe"]),
                "liquidity_tier": str(m["liquidity_tier"]),
                "median_turnover_inr": float(m["median_turnover_inr"]) if pd.notna(m["median_turnover_inr"]) else 0.0,
                "median_delivery_pct": float(m["median_delivery_pct"]) if pd.notna(m["median_delivery_pct"]) else np.nan,
            }
        else:
            meta = {"is_tradable_universe": False, "liquidity_tier": "UNKNOWN", "median_turnover_inr": 0.0, "median_delivery_pct": np.nan}
        tasks.append((str(fp), meta, params, hold_map.get(isin)))

    print(f"Scanning {len(tasks)} NSE equities with 5-pillar granular scoring (HM + EMA Crossovers + Structure + EF10)...")
    rows, briefs = [], []
    workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_score_symbol, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                rows.append(res["scan_row"])
                if res["brief"] is not None:
                    briefs.append(res["brief"])

    scan_df = pd.DataFrame(rows).sort_values(["priority_score", "median_turnover_cr"], ascending=[False, False]).reset_index(drop=True)
    briefs_df = pd.DataFrame(briefs) if briefs else pd.DataFrame()

    # Auto-sync Screener.in fundamentals for Primary Priority setups (>= 76.0)
    cand_syms = (
        scan_df.loc[(scan_df["is_tradable"]) & (scan_df["priority_score"] >= 76.0)]
        .sort_values(["priority_score", "median_turnover_cr"], ascending=[False, False])["symbol"]
        .tolist()
    )
    try:
        fund_df = refresh_fundamentals_cache(cand_syms, ttl_days=7, max_new_fetches=50, pause_sec=0.9)
        print(f"Fundamentals cache ready ({len(fund_df)} symbols cached).")
    except Exception as exc:
        print(f"Fundamentals cache skipped: {exc}")

    con.execute("CREATE OR REPLACE TABLE latest_scan AS SELECT * FROM scan_df")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS scan_history (
            isin VARCHAR,
            symbol VARCHAR,
            week_start VARCHAR,
            week_end VARCHAR,
            is_confirmed BOOLEAN,
            is_tradable BOOLEAN,
            liquidity_tier VARCHAR,
            median_turnover_cr DOUBLE,
            median_delivery_pct DOUBLE,
            close DOUBLE,
            rsi_14 DOUBLE,
            st_regime VARCHAR,
            setup_label VARCHAR,
            priority_score DOUBLE,
            events_str VARCHAR,
            obstacle_above VARCHAR,
            floor_below VARCHAR,
            indicative_rr DOUBLE,
            bucket VARCHAR,
            logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (isin, week_start)
        );
        """
    )
    for col_def in [
        "median_turnover_cr DOUBLE",
        "median_delivery_pct DOUBLE",
        "rsi_14 DOUBLE",
        "st_regime VARCHAR",
        "indicative_rr DOUBLE",
    ]:
        con.execute(f"ALTER TABLE scan_history ADD COLUMN IF NOT EXISTS {col_def}")

    con.execute(
        """
        INSERT OR REPLACE INTO scan_history (
            isin, symbol, week_start, week_end, is_confirmed, is_tradable,
            liquidity_tier, median_turnover_cr, median_delivery_pct, close,
            rsi_14, st_regime, setup_label, priority_score, events_str,
            obstacle_above, floor_below, indicative_rr, bucket
        )
        SELECT
            isin, symbol, week_start, week_end, is_confirmed, is_tradable,
            liquidity_tier, median_turnover_cr, median_delivery_pct, close,
            rsi_14, st_regime, setup_label, priority_score, events_str,
            obstacle_above, floor_below, indicative_rr, bucket
        FROM scan_df
        WHERE priority_score >= 68.5
        """
    )
    if not briefs_df.empty:
        con.execute("CREATE OR REPLACE TABLE latest_briefs AS SELECT * FROM briefs_df")

    try:
        portfolio_df = load_portfolio()
        portfolio_alerts_df = evaluate_portfolio_holdings(
            portfolio_df,
            params,
            scan_df=scan_df,
            universe_file=UNIVERSE_FILE,
            daily_dir=DAILY_DIR,
        )
        con.execute("CREATE OR REPLACE TABLE portfolio_alerts AS SELECT * FROM portfolio_alerts_df")
        if not portfolio_alerts_df.empty:
            crit_cnt = int(portfolio_alerts_df["is_critical"].sum())
            print(f"Portfolio monitor evaluated {len(portfolio_alerts_df)} held symbols ({crit_cnt} actionable/critical).")
    except Exception as exc:
        print(f"Portfolio monitoring skipped: {exc}")

    con.close()

    trad_prio = scan_df[(scan_df["is_tradable"]) & (scan_df["priority_score"] >= 76.0)]
    trad_watch = scan_df[(scan_df["is_tradable"]) & (scan_df["priority_score"] >= 60.0) & (scan_df["priority_score"] < 76.0)]
    print(f"\nScan Complete | Total Scanned: {len(scan_df)} | Primary (>=73): {len(trad_prio)} | Secondary Watch (68.5-72.9): {len(trad_watch)}")
    if not trad_prio.empty:
        cols = ["symbol", "close", "setup_label", "priority_score", "hm_rsi9", "median_turnover_cr", "obstacle_above"]
        print("\n--- Top 20 Primary Setups (>= 73) ---")
        print(trad_prio[cols].head(20).to_string(index=False))

    return scan_df


if __name__ == "__main__":
    run_full_scan()

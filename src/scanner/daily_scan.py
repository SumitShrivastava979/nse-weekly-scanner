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
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
DB_FILE = ROOT / "data" / "scanner_state.duckdb"

CANDLE_SET = {"STRICT_ENGULF", "NEAR_ENGULF", "MORNING_STAR", "HAMMER_REJECT"}
RETEST_SET = {"BREAKOUT_RETEST", "DEMAND_RETEST", "ST_BOUNCE", "DEMAND_RECOVERY", "SUPPORT_RECLAIM"}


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

        last = struct.iloc[-1]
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

        score = 0.0
        setup_label = "NONE"

        if st_reg == "Buy/Buy":
            has_brk = "SUPPLY_BREAKOUT" in ev_types
            has_shk = "SHAKEOUT_REENTRY" in ev_types
            has_cnd = bool(ev_types & CANDLE_SET)
            has_ret = bool(ev_types & RETEST_SET)
            has_base = "CONFLUENCE_BASE" in ev_types

            if has_shk:
                score = 92.0 + (4.0 if has_cnd else 0.0)
                setup_label = "SHAKEOUT_REENTRY"
            elif has_brk and has_cnd:
                score = 90.0
                setup_label = "BREAKOUT + BULL_CANDLE"
            elif has_brk:
                score = 82.0
                setup_label = "SUPPLY_BREAKOUT"
            elif has_base:
                score = 80.0
                setup_label = "CONFLUENCE_BASE"
            elif has_cnd and has_ret:
                score = 78.0
                setup_label = "SUPPORT_RETEST + CANDLE"
            elif has_cnd:
                score = 66.0
                setup_label = sorted(ev_types & CANDLE_SET)[0]
            elif has_ret:
                score = 56.0
                setup_label = sorted(ev_types & RETEST_SET)[0]

            deliv = meta.get("median_delivery_pct", np.nan)
            if pd.notna(deliv) and deliv >= 50.0 and score > 0:
                score += 3.0
        else:
            if "CONFLUENCE_BASE" in ev_types or "DEMAND_RECOVERY" in ev_types:
                score = 45.0
                setup_label = "COUNTERTREND_BASE_RECOVERY"

        ladder = build_obstacle_ladder(last, snaps[-1], merge_band_atr=tol["sr_cluster_merge_band"])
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
            "median_delivery_pct": round(float(meta["median_delivery_pct"]), 1) if pd.notna(meta["median_delivery_pct"]) else np.nan,
            "close": round(float(last["close"]), 2),
            "rsi_14": round(float(last["rsi_14"]), 1) if pd.notna(last.get("rsi_14")) else np.nan,
            "st_regime": st_reg,
            "st_7_line": round(float(last["st_7_line"]), 2) if pd.notna(last.get("st_7_line")) else np.nan,
            "st_10_line": round(float(last["st_10_line"]), 2) if pd.notna(last.get("st_10_line")) else np.nan,
            "setup_label": setup_label,
            "priority_score": round(score, 1),
            "events_str": ", ".join(f"{e.event_type}[{e.target_id}]" for e in clean_events),
            "obstacle_above": f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f}" if r1 else "Blue Sky",
            "floor_below": f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f}" if s1 else "None",
            "indicative_rr": ladder["indicative_rr"],
            "bucket": (
                "CONFIRMED_PRIORITY" if (score >= 75.0 and is_conf)
                else ("DEVELOPING_PRIORITY" if (score >= 75.0 and not is_conf)
                else ("WATCH_CANDIDATE" if score >= 55.0 else "NONE"))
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
            notes VARCHAR
        );
        """
    )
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
    cnt = con.execute("SELECT COUNT(*) FROM watchlist_holdings").fetchone()[0]
    if cnt == 0:
        con.execute(
            """
            INSERT INTO watchlist_holdings (isin, symbol, mode, in_position, entry_price, notes)
            VALUES
                ('INE155Z01011', 'MACPOWER', 'TACTICAL', TRUE, 1750.0, 'Reference breakout hold'),
                ('INE12NJ01018', 'SAMBHV', 'TACTICAL', FALSE, NULL, 'Watching 156.8-175.5 supply breakout'),
                ('INE009A01021', 'INFY', 'LONG_TERM', FALSE, NULL, 'Large-cap IT structure watch')
            """
        )


def run_full_scan() -> pd.DataFrame:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    master = pd.read_parquet(UNIVERSE_FILE).set_index("ISIN")
    cand_syms = (
        scan_df.loc[(scan_df['is_tradable']) & (scan_df['priority_score'] >= 75.0)]
        .sort_values(['priority_score', 'median_turnover_cr'], ascending=[False, False])['symbol']
        .tolist()
    )
    try:
        fund_df = refresh_fundamentals_cache(cand_syms, ttl_days=7, max_new_fetches=65, pause_sec=1.0)
        print(f'Fundamentals cache ready ({len(fund_df)} symbols cached).')
    except Exception as exc:
        print(f'Fundamentals cache skipped: {exc}')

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

    print(f"Scanning {len(tasks)} NSE equities with empirical Phase C2 scoring...")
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
        'median_turnover_cr DOUBLE',
        'median_delivery_pct DOUBLE',
        'rsi_14 DOUBLE',
        'st_regime VARCHAR',
        'indicative_rr DOUBLE',
    ]:
        con.execute(f'ALTER TABLE scan_history ADD COLUMN IF NOT EXISTS {col_def}')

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
        WHERE priority_score >= 55.0
        """
    )
    if not briefs_df.empty:
        con.execute("CREATE OR REPLACE TABLE latest_briefs AS SELECT * FROM briefs_df")
    con.close()

    trad_prio = scan_df[(scan_df["is_tradable"]) & (scan_df["priority_score"] >= 75.0)]
    print(f"\nScan Complete | Total Scanned: {len(scan_df)} | Tradable Priority Setups (>=75): {len(trad_prio)}")
    if not trad_prio.empty:
        cols = ["symbol", "week_start", "is_confirmed", "close", "setup_label", "priority_score", "median_turnover_cr", "obstacle_above"]
        print("\n--- Top 15 Tradable Priority Setups ---")
        print(trad_prio[cols].head(15).to_string(index=False))

    if not briefs_df.empty:
        print("\n--- Watchlist & Portfolio Position Briefs ---")
        print(briefs_df[["symbol", "policy_mode", "action", "urgency", "close", "obstacle_above", "floor_below_1"]].to_string(index=False))

    return scan_df


if __name__ == "__main__":
    run_full_scan()

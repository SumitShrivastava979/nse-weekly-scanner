from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from src.core.structure_engine import build_market_structure, build_obstacle_ladder
from src.core.zone_registry import build_zone_history
from src.scanner.daily_scan import compute_granular_score, init_duckdb
from src.scanner.event_engine import detect_events

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
DB_FILE = ROOT / "data" / "scanner_state.duckdb"


def _backfill_symbol(args: tuple[str, dict[str, Any], dict[str, Any], str]) -> list[dict[str, Any]]:
    fp_str, meta, params, start_week = args
    try:
        daily = pd.read_parquet(fp_str)
        if len(daily) < 25:
            return []

        struct = build_market_structure(
            daily,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        if struct.empty:
            return []

        rz_cfg = params["indicators"]["rsi_zones"]
        tol = params["tolerances_atr_multiples"]
        _, snaps = build_zone_history(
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

        ev_by_wk: dict[str, list[Any]] = defaultdict(list)
        for e in events:
            if e.week_start >= start_week:
                ev_by_wk[e.week_start].append(e)

        out_rows: list[dict[str, Any]] = []
        deliv = meta.get("median_delivery_pct", np.nan)
        turnover_cr = round(float(meta["median_turnover_inr"]) / 1e7, 2) if pd.notna(meta["median_turnover_inr"]) else 0.0

        for i in range(len(struct)):
            bar = struct.iloc[i]
            wk_str = str(pd.Timestamp(bar["week_start"]).date())
            if wk_str < start_week:
                continue

            wk_events = ev_by_wk.get(wk_str, [])
            if not wk_events:
                continue

            dedup_map: dict[tuple[str, str], Any] = {}
            for e in wk_events:
                k = (e.event_type, e.zone_signature)
                if k not in dedup_map or "_R21_" in e.target_id or "_R14_" in e.target_id:
                    dedup_map[k] = e
            clean_events = list(dedup_map.values())
            ev_types = {e.event_type for e in clean_events}
            is_conf = bool(bar["is_confirmed"])

            try:
                ladder = build_obstacle_ladder(bar, snaps[i], merge_band_atr=tol["sr_cluster_merge_band"])
            except Exception:
                ladder = {"indicative_rr": np.nan, "upside_headroom_atr": np.nan, "nearest_resistance_1": None, "nearest_support_1": None}

            score, setup_label = compute_granular_score(struct, i, ev_types, ladder, deliv)
            if score < 68.5:
                continue

            r1 = ladder.get("nearest_resistance_1")
            s1 = ladder.get("nearest_support_1")
            obs_str = f"{r1.level_ids[0]} @ {r1.cluster_mid:.2f}" if r1 else "Blue Sky"
            flr_str = f"{s1.level_ids[0]} @ {s1.cluster_mid:.2f}" if s1 else "None"

            out_rows.append(
                {
                    "isin": str(bar["isin"]),
                    "symbol": str(bar["symbol"]),
                    "week_start": wk_str,
                    "week_end": str(pd.Timestamp(bar["week_end"]).date()),
                    "is_confirmed": is_conf,
                    "is_tradable": bool(meta["is_tradable_universe"]),
                    "liquidity_tier": str(meta["liquidity_tier"]),
                    "median_turnover_cr": turnover_cr,
                    "median_delivery_pct": round(float(deliv), 1) if pd.notna(deliv) else np.nan,
                    "close": round(float(bar["close"]), 2),
                    "rsi_14": round(float(bar["rsi_14"]), 1) if pd.notna(bar.get("rsi_14")) else np.nan,
                    "st_regime": str(bar["st_regime"]),
                    "setup_label": setup_label,
                    "priority_score": score,
                    "events_str": ", ".join(f"{e.event_type}[{e.target_id}]" for e in clean_events),
                    "obstacle_above": obs_str,
                    "floor_below": flr_str,
                    "indicative_rr": ladder.get("indicative_rr", np.nan),
                    "bucket": (
                        "CONFIRMED_PRIORITY" if (score >= 73.0 and is_conf)
                        else ("DEVELOPING_PRIORITY" if (score >= 73.0 and not is_conf)
                        else "WATCH_CANDIDATE")
                    ),
                }
            )
        return out_rows
    except Exception:
        return []


def run_backfill(start_week: str = "2025-01-01") -> None:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    master = pd.read_parquet(UNIVERSE_FILE).set_index("ISIN")
    tasks = []
    for fp in sorted(DAILY_DIR.glob("*.parquet")):
        isin = fp.stem
        if isin not in master.index:
            continue
        m = master.loc[isin]
        if not bool(m["is_tradable_universe"]):
            continue
        meta = {
            "is_tradable_universe": True,
            "liquidity_tier": str(m["liquidity_tier"]),
            "median_turnover_inr": float(m["median_turnover_inr"]) if pd.notna(m["median_turnover_inr"]) else 0.0,
            "median_delivery_pct": float(m["median_delivery_pct"]) if pd.notna(m["median_delivery_pct"]) else np.nan,
        }
        tasks.append((str(fp), meta, params, start_week))

    print(f"Backfilling weekly scan history from {start_week} across {len(tasks)} tradable NSE equities...")
    all_rows: list[dict[str, Any]] = []
    workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_backfill_symbol, t) for t in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    hist_df = pd.DataFrame(all_rows)
    con = duckdb.connect(str(DB_FILE))
    init_duckdb(con)
    con.execute("DELETE FROM scan_history WHERE week_start >= ?", [start_week])
    if not hist_df.empty:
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
            FROM hist_df
            """
        )
    tot = con.execute("SELECT COUNT(*), COUNT(DISTINCT week_start) FROM scan_history").fetchone()
    con.close()
    print(f"Backfill complete: {tot[0]:,} historical setups across {tot[1]} weeks saved to scan_history.")


if __name__ == "__main__":
    run_backfill()

from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / "src" / "research").mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)

PHASE_C_CODE = r'''from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.core.structure_engine import build_market_structure
from src.core.zone_registry import build_zone_history
from src.scanner.event_engine import detect_events

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
REPORT_FILE = ROOT / "reports" / "phase_c_empirical_summary.md"

ROUND_TRIP_COST_PCT = 0.35  # Conservative NSE delivery STT + brokerage + stamp + slippage


def _process_single_isin(args: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
    parquet_path_str, meta, params = args
    p = Path(parquet_path_str)
    try:
        daily = pd.read_parquet(p)
        if len(daily) < 40:
            return None

        struct = build_market_structure(
            daily,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        if len(struct) < 20:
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

        # Forward returns entering strictly at NEXT week's open (t+1)
        wk = struct.copy()
        wk["wk_str"] = wk["week_start"].dt.strftime("%Y-%m-%d")
        wk["next_open"] = wk["open"].shift(-1)
        for h in [4, 8, 12, 24]:
            fwd_c = wk["close"].shift(-h)
            fwd_max_h = wk["high"].shift(-1).rolling(h, min_periods=h).max().shift(-(h - 1))
            wk[f"ret_{h}w"] = ((fwd_c - wk["next_open"]) / wk["next_open"]) * 100.0 - ROUND_TRIP_COST_PCT
            wk[f"mfe_{h}w"] = ((fwd_max_h - wk["next_open"]) / wk["next_open"]) * 100.0

        # Distance from ST(10,3) in ATR units
        atr = wk["atr_14"].replace(0, np.nan)
        wk["dist_st10_atr"] = (wk["low"] - wk["st_10_line"]) / atr

        # Exit until ST(10,3) flip return from next_open
        st10_t = wk["st_10_trend"].to_numpy()
        next_op = wk["next_open"].to_numpy()
        closes = wk["close"].to_numpy()
        st_exit_ret = np.full(len(wk), np.nan)
        for idx in range(len(wk) - 1):
            if np.isnan(next_op[idx]) or next_op[idx] <= 0:
                continue
            exit_idx = len(wk) - 1
            for j in range(idx + 1, len(wk)):
                if st10_t[j] == -1:
                    exit_idx = j
                    break
            st_exit_ret[idx] = ((closes[exit_idx] - next_op[idx]) / next_op[idx]) * 100.0 - ROUND_TRIP_COST_PCT
        wk["ret_until_st10_flip"] = st_exit_ret

        wk_lookup = wk.set_index("wk_str")

        ev_rows = []
        for e in events:
            if e.week_start not in wk_lookup.index:
                continue
            r = wk_lookup.loc[e.week_start]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[-1]
            ev_rows.append(
                {
                    "isin": e.isin,
                    "symbol": e.symbol,
                    "is_tradable": meta["is_tradable_universe"],
                    "liquidity_tier": meta["liquidity_tier"],
                    "week_start": e.week_start,
                    "event_type": e.event_type,
                    "direction": e.direction,
                    "target_id": e.target_id,
                    "st_regime": e.st_regime,
                    "tier_tag": e.tier_tag,
                    "overhead_tight": e.overhead_tight_flag,
                    "dist_st10_atr": r["dist_st10_atr"],
                    "ret_4w": r["ret_4w"],
                    "ret_8w": r["ret_8w"],
                    "ret_12w": r["ret_12w"],
                    "ret_24w": r["ret_24w"],
                    "mfe_8w": r["mfe_8w"],
                    "ret_until_st10_flip": r["ret_until_st10_flip"],
                }
            )

        zone_rows = [
            {
                "isin": z.isin,
                "is_tradable": meta["is_tradable_universe"],
                "liquidity_tier": meta["liquidity_tier"],
                "rsi_length": z.rsi_length,
                "origin_type": z.origin_type,
                "state": z.state,
                "touch_count": z.touch_count,
                "rejection_count": z.rejection_count,
                "retest_count": z.retest_count,
                "was_broken": z.breakout_week_start is not None,
                "confirmed_flip": z.confirmed_flip_week_start is not None,
            }
            for z in zones
            if z.state != "FORMING"
        ]

        # Unconditional Buy/Buy baseline rows (sampled every 4 weeks to avoid autocorrelation inflation)
        bb_base = wk[(wk["st_regime"] == "Buy/Buy") & (wk.index % 4 == 0)][
            ["dist_st10_atr", "ret_4w", "ret_8w", "ret_12w", "ret_24w", "ret_until_st10_flip"]
        ].copy()
        bb_base["is_tradable"] = meta["is_tradable_universe"]

        return {"events": ev_rows, "zones": zone_rows, "bb_baseline": bb_base}
    except Exception:
        return None


def run_phase_c() -> None:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    master = pd.read_parquet(UNIVERSE_FILE).set_index("ISIN")
    files = sorted(DAILY_DIR.glob("*.parquet"))
    tasks = []
    for fp in files:
        isin = fp.stem
        if isin in master.index:
            m = master.loc[isin]
            meta = {
                "is_tradable_universe": bool(m["is_tradable_universe"]),
                "liquidity_tier": str(m["liquidity_tier"]),
            }
        else:
            meta = {"is_tradable_universe": False, "liquidity_tier": "UNKNOWN"}
        tasks.append((str(fp), meta, params))

    print(f"Running Phase C Empirical Hypothesis Matrix across {len(tasks)} NSE equities...")
    all_events, all_zones, all_bb = [], [], []
    workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_single_isin, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is not None:
                all_events.extend(res["events"])
                all_zones.extend(res["zones"])
                all_bb.append(res["bb_baseline"])
            if idx % 250 == 0 or idx == len(tasks):
                print(f"  Processed {idx}/{len(tasks)} stocks...")

    ev_df = pd.DataFrame(all_events)
    zn_df = pd.DataFrame(all_zones)
    bb_df = pd.concat(all_bb, ignore_index=True)

    ev_df.to_parquet(PARQUET_DIR / "phase_c_events.parquet", index=False)
    zn_df.to_parquet(PARQUET_DIR / "phase_c_zones.parquet", index=False)

    lines: list[str] = []
    def _log(txt: str = "") -> None:
        print(txt)
        lines.append(txt)

    _log("# Phase C: Full-Universe NSE Empirical Hypothesis Results")
    _log(f"Stocks Evaluated: {len(tasks)} | Total Events: {len(ev_df):,} | Total Historical Zones: {len(zn_df):,}")
    _log(f"Transaction Friction Deducted: {ROUND_TRIP_COST_PCT:.2f}% round-trip | Entry: Next-Week Open (t+1)\n")

    # 1. Bullish Event Matrix (Operationally Tradable >= Rs 1 Cr turnover, TIER_1_ALIGNED Buy/Buy)
    trad_bull = ev_df[(ev_df["is_tradable"]) & (ev_df["direction"] == "BULLISH")].copy()
    t1 = trad_bull[trad_bull["tier_tag"] == "TIER_1_ALIGNED"]
    _log("## 1. Tradable Universe (>= ₹1 Cr): Bullish Signals in Buy/Buy Regime (TIER_1_ALIGNED)")
    m1 = (
        t1.groupby("event_type")
        .agg(
            n=("ret_8w", "count"),
            win_4w=("ret_4w", lambda s: (s > 0).mean() * 100),
            med_4w=("ret_4w", "median"),
            win_8w=("ret_8w", lambda s: (s > 0).mean() * 100),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
            avg_12w=("ret_12w", "mean"),
            avg_st_exit=("ret_until_st10_flip", "mean"),
        )
        .sort_values("avg_8w", ascending=False)
        .round(2)
    )
    _log(m1.to_string())

    # 2. Tier 1 (Buy/Buy) vs Tier 2 (Countertrend / Mixed) Comparison
    _log("\n## 2. Regime Alignment Impact (TIER_1_ALIGNED vs TIER_2_COUNTERTREND)")
    m2 = (
        trad_bull.groupby(["tier_tag", "overhead_tight"])
        .agg(
            n=("ret_8w", "count"),
            win_4w=("ret_4w", lambda s: (s > 0).mean() * 100),
            avg_4w=("ret_4w", "mean"),
            win_8w=("ret_8w", lambda s: (s > 0).mean() * 100),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
        )
        .round(2)
    )
    _log(m2.to_string())

    # 3. SuperTrend Proximity Hypothesis (Buy/Buy Regime)
    _log("\n## 3. SuperTrend ST(10,3) Proximity Buckets in Buy/Buy Regime (Tradable Universe)")
    t1_prox = t1.copy()
    t1_prox["prox_bucket"] = pd.cut(
        t1_prox["dist_st10_atr"],
        bins=[-np.inf, 0.0, 0.5, 1.0, 2.0, np.inf],
        labels=["<=0 ATR (Touch/Pierce)", "0-0.5 ATR", "0.5-1.0 ATR", "1.0-2.0 ATR", ">2.0 ATR"],
    )
    m3 = (
        t1_prox.groupby("prox_bucket", observed=False)
        .agg(
            n=("ret_8w", "count"),
            win_4w=("ret_4w", lambda s: (s > 0).mean() * 100),
            avg_4w=("ret_4w", "mean"),
            win_8w=("ret_8w", lambda s: (s > 0).mean() * 100),
            avg_8w=("ret_8w", "mean"),
            med_8w=("ret_8w", "median"),
        )
        .round(2)
    )
    _log(m3.to_string())

    # 4. Supply Zone Touch-Count & Polarity Flip Conversion Rates
    _log("\n## 4. RSI Supply Zone Touch-Count & Role-Reversal Conversion Rates")
    sz = zn_df[zn_df["origin_type"] == "RSI_SUPPLY"].copy()
    sz["touch_bucket"] = pd.cut(
        sz["touch_count"], bins=[-1, 0, 2, 4, 100], labels=["0_Untested", "1-2_Touches", "3-4_Touches", "5+_Touches"]
    )
    m4 = (
        sz.groupby("touch_bucket", observed=False)
        .agg(
            zones=("isin", "count"),
            broke_above_pct=("was_broken", lambda s: s.mean() * 100),
            confirmed_flip_pct=("confirmed_flip", lambda s: s.mean() * 100),
            avg_rejections=("rejection_count", "mean"),
        )
        .round(2)
    )
    _log(m4.to_string())

    # 5. Bearish Risk Events (Post-Signal Forward Drift — Validates Exit / Avoidance Rules)
    _log("\n## 5. Bearish / Risk Events Forward Drift (Tradable Universe)")
    risk_ev = ev_df[(ev_df["is_tradable"]) & (ev_df["direction"] == "BEARISH")]
    m5 = (
        risk_ev.groupby("event_type")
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
    _log(m5.to_string())

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full markdown report -> {REPORT_FILE}")


if __name__ == "__main__":
    run_phase_c()
'''

(ROOT / "src" / "research" / "phase_c_matrix.py").write_text(PHASE_C_CODE, encoding="utf-8")
print("Generated src/research/phase_c_matrix.py successfully.")
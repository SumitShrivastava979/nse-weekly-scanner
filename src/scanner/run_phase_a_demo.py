from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml

from src.core.structure_engine import build_market_structure
from src.core.zone_registry import build_zone_history
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"


def run_demo() -> None:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    daily = pd.read_parquet(PARQUET_FILE)
    symbols = [s for s in ["NIFTY50", "MACPOWER", "SAMBHV", "INFY"] if s in daily["symbol"].values]

    for sym in symbols:
        sub = daily[daily["symbol"] == sym].copy()
        struct = build_market_structure(
            sub,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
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
        last_events = [e for e in events if e.week_start == last_wk]

        print("=" * 78)
        print(
            f"{sym} | Latest Week (Mon): {last_wk} | Close: {last['close']:.2f} | "
            f"ST(7,3): {last['st_7_line']:.2f} ({last['st_7_trend']}) | "
            f"ST(10,3): {last['st_10_line']:.2f} ({last['st_10_trend']}) | "
            f"Y_P: {last['Y_P']:.2f}" if pd.notna(last.get("Y_P")) else
            f"{sym} | Latest Week (Mon): {last_wk} | Close: {last['close']:.2f}"
        )

        # Print active/candidate/flipped zones
        live_zones = [z for z in zones if z.state in ("FORMING", "ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED")]
        print(f"Persistent Zone Registry ({len(live_zones)} non-invalidated zones; showing latest 6):")
        for z in live_zones[-6:]:
            print(
                f"  - {z.zone_id:<18} | {z.origin_type:<10} | {z.state:<21} | role={z.current_role:<16} | "
                f"[{z.zone_low:.2f} - {z.zone_high:.2f}] | touches={z.touch_count} | retests={z.retest_count}"
            )

        # Print recent key events (last 8 events across history)
        print("Recent Detected Events (latest 8):")
        for e in events[-8:]:
            print(f"  - {e.week_start} | {e.event_type:<18} | {e.target_id:<18} | {e.tier_tag:<19} | {e.rationale}")

        # Scenario Brief (TACTICAL holding simulation)
        brief = evaluate_position_and_brief(
            HoldingProfile(str(last["isin"]), sym, mode="TACTICAL", in_position=True),
            last,
            snaps[-1],
            last_events,
            merge_band_atr=tol["sr_cluster_merge_band"],
        )
        print("Position & Scenario Brief (TACTICAL in-position view):")
        print(f"  Action: {brief['action']} ({brief['urgency']}) | R:R={brief['indicative_rr']}")
        print(f"  Obstacle Above : {brief['obstacle_above']}")
        print(f"  Floor Below #1 : {brief['floor_below_1']}")
        print(f"  Floor Below #2 : {brief['floor_below_2']}")
        print(f"  Bull Trigger   : {brief['bullish_scenario']}")
        print(f"  Bear Invalid.  : {brief['bearish_scenario']}")


if __name__ == "__main__":
    run_demo()

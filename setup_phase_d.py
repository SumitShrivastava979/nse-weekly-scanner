from pathlib import Path

ROOT = Path(__file__).resolve().parent
for rel in ["src/scanner", "src/data", "src/app", "src/notify", "reports"]:
    p = ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    if rel.startswith("src"):
        (p / "__init__.py").touch()

FILES: dict[str, str] = {}

FILES["src/scanner/position_manager.py"] = '''from __future__ import annotations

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
'''

FILES["src/scanner/daily_scan.py"] = '''from __future__ import annotations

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
                score = 72.0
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
'''

FILES["src/data/daily_updater.py"] = '''from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.data.nse_session import NSEClient
from src.data.universe_master import EQUITY_SERIES
from src.scanner.daily_scan import run_full_scan

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"


def run_incremental_eod_update(lookback_days: int = 5) -> None:
    nse = NSEClient(pause_seconds=0.8)
    cursor = date.today()
    updated_dates: list[date] = []

    for _ in range(lookback_days):
        bhav = nse.fetch_udiff_bhavcopy(cursor)
        if bhav is not None and not bhav.empty:
            eq = bhav[(bhav["SctySrs"].isin(EQUITY_SERIES)) & (bhav["ISIN"].astype(str).str.startswith("INE"))].copy()
            appended = 0
            for _, r in eq.iterrows():
                isin = str(r["ISIN"]).strip()
                fp = DAILY_DIR / f"{isin}.parquet"
                if not fp.exists():
                    continue
                df = pd.read_parquet(fp)
                if cursor in set(pd.to_datetime(df["trade_date"]).dt.date):
                    continue

                o, h, l, c = float(r["OpnPric"]), float(r["HghPric"]), float(r["LwPric"]), float(r["ClsPric"])
                vol = int(r["TtlTradgVol"])
                last_adj_factor = float(df["adj_factor"].iloc[-1]) if "adj_factor" in df.columns else 1.0
                new_row = pd.DataFrame(
                    [
                        {
                            "symbol": str(r["TckrSymb"]).strip(),
                            "isin": isin,
                            "trade_date": cursor,
                            "open_unadj": o,
                            "high_unadj": h,
                            "low_unadj": l,
                            "close_unadj": c,
                            "open_split_adj": o,
                            "high_split_adj": h,
                            "low_split_adj": l,
                            "close_split_adj": c,
                            "open_adj": o * last_adj_factor,
                            "high_adj": h * last_adj_factor,
                            "low_adj": l * last_adj_factor,
                            "close_adj": c * last_adj_factor,
                            "adj_factor": last_adj_factor,
                            "volume": vol,
                            "yf_dividend": 0.0,
                            "yf_split": 0.0,
                        }
                    ]
                )
                df = pd.concat([df, new_row], ignore_index=True).sort_values("trade_date")
                df.to_parquet(fp, index=False)
                appended += 1

            if appended > 0:
                print(f"Appended {cursor} EOD bars to {appended} ISIN files.")
                updated_dates.append(cursor)
        cursor -= timedelta(days=1)

    print(f"EOD Sync complete. New trading dates ingested: {len(updated_dates)}")
    run_full_scan()


if __name__ == "__main__":
    run_incremental_eod_update(lookback_days=5)
'''

FILES["src/notify/email_digest.py"] = '''from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_FILE = ROOT / "data" / "scanner_state.duckdb"


def send_deduplicated_digest(dry_run: bool = True) -> None:
    con = duckdb.connect(str(DB_FILE))
    scan_df = con.execute(
        """
        SELECT * FROM latest_scan
        WHERE is_tradable = TRUE AND priority_score >= 75.0
        ORDER BY priority_score DESC, median_turnover_cr DESC
        """
    ).fetchdf()

    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    briefs_df = con.execute("SELECT * FROM latest_briefs").fetchdf() if "latest_briefs" in tables else pd.DataFrame()
    sent_keys = set(con.execute("SELECT alert_key FROM sent_alerts").fetchdf()["alert_key"].tolist())

    new_rows = []
    for _, r in scan_df.iterrows():
        akey = f"{r['isin']}|{r['week_start']}|{r['bucket']}|{r['setup_label']}"
        if akey not in sent_keys:
            new_rows.append((akey, r))

    actionable_briefs = (
        briefs_df[briefs_df["action"].isin(["EXIT_REVIEW", "PARTIAL_TRIM_REVIEW", "SHAKEOUT_REENTRY_ALERT", "PROFIT_LOCK_WARNING"])]
        if not briefs_df.empty
        else pd.DataFrame()
    )

    if not new_rows and actionable_briefs.empty:
        print("No new unsent Priority alerts or Watchlist triggers today.")
        con.close()
        return

    latest_dt = scan_df["week_end"].max() if not scan_df.empty else "Latest"
    subject = f"[NSE Scanner] {len(new_rows)} New Priority Setups | {len(actionable_briefs)} Watchlist Alerts ({latest_dt})"

    html_parts = [f"<h3>NSE Weekly Structure & Zone Scanner ({latest_dt})</h3>"]
    if not actionable_briefs.empty:
        html_parts.append("<h4>Watchlist & Portfolio Position Alerts</h4>")
        html_parts.append(actionable_briefs[["symbol", "policy_mode", "action", "urgency", "close", "obstacle_above", "floor_below_1", "rationale"]].to_html(index=False))

    if new_rows:
        df_new = pd.DataFrame([r for _, r in new_rows])
        cols = ["symbol", "week_start", "is_confirmed", "close", "setup_label", "priority_score", "median_turnover_cr", "obstacle_above", "floor_below"]
        html_parts.append("<h4>New High-Expectancy Setups (Buy/Buy Regime, >= Rs 1 Cr Turnover)</h4>")
        html_parts.append(df_new[cols].head(25).to_html(index=False))

    body_html = "\\n".join(html_parts)

    sender = os.getenv("SCANNER_GMAIL_USER", "")
    app_pw = os.getenv("SCANNER_GMAIL_APP_PASSWORD", "")
    recipient = os.getenv("SCANNER_RECIPIENT_EMAIL", sender)

    if dry_run or not sender or not app_pw:
        print(f"[DRY RUN / NO SMTP CREDS] Subject: {subject}")
        print(f"New deduplicated priority alerts queued: {len(new_rows)} | Watchlist alerts: {len(actionable_briefs)}")
        con.close()
        return

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(body_html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_pw)
        server.sendmail(sender, [recipient], msg.as_string())

    for akey, r in new_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [akey, str(r["symbol"]), str(r["bucket"])],
        )
    con.close()
    print(f"Sent Gmail digest to {recipient} ({len(new_rows)} alerts recorded in deduplication ledger).")


if __name__ == "__main__":
    send_deduplicated_digest(dry_run=False)
'''

FILES["src/app/dashboard.py"] = '''from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.core.structure_engine import build_market_structure
from src.core.zone_registry import build_zone_history
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[2]
DB_FILE = ROOT / "data" / "scanner_state.duckdb"
DAILY_DIR = ROOT / "data" / "parquet" / "daily_by_isin"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
REPORT_FILE = ROOT / "reports" / "phase_c_empirical_summary.md"

st.set_page_config(page_title="NSE Weekly Structure & Zone Engine", layout="wide")


@st.cache_data(ttl=300)
def load_scan_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(DB_FILE), read_only=True)
    scan = con.execute("SELECT * FROM latest_scan").fetchdf()
    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    briefs = con.execute("SELECT * FROM latest_briefs").fetchdf() if "latest_briefs" in tables else pd.DataFrame()
    con.close()
    return scan, briefs


def main() -> None:
    st.title("NSE Weekly Structure, Zone-Event & Position Engine")
    page = st.sidebar.radio(
        "Navigation",
        ["1. Daily Command Center", "2. Stock Deep-Dive & Scenario Brief", "3. Watchlist & Position Manager", "4. Empirical Research Lab"],
    )

    if not DB_FILE.exists():
        st.warning("Run `python -m src.scanner.daily_scan` first to populate scanner_state.duckdb.")
        return

    scan_df, briefs_df = load_scan_tables()

    if page == "1. Daily Command Center":
        only_tradable = st.sidebar.checkbox("Operationally Tradable Only (EQ, >= Rs 1 Cr)", value=True)
        df = scan_df[scan_df["is_tradable"]] if only_tradable else scan_df

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Universe Scanned", f"{len(df):,}")
        c2.metric("Confirmed Priority (>=75)", int((df["bucket"] == "CONFIRMED_PRIORITY").sum()))
        c3.metric("Developing Priority (Mid-Week)", int((df["bucket"] == "DEVELOPING_PRIORITY").sum()))
        c4.metric("Watch Candidates (55-74)", int((df["bucket"] == "WATCH_CANDIDATE").sum()))

        st.subheader("Priority Setups (Buy/Buy Regime)")
        prio = df[df["priority_score"] >= 75.0]
        st.dataframe(prio, use_container_width=True, hide_index=True)

        st.subheader("Secondary Watch Candidates (55 - 74)")
        watch = df[(df["priority_score"] >= 55.0) & (df["priority_score"] < 75.0)]
        st.dataframe(watch.head(100), use_container_width=True, hide_index=True)

    elif page == "2. Stock Deep-Dive & Scenario Brief":
        symbols = sorted(scan_df["symbol"].unique().tolist())
        default_idx = symbols.index("MACPOWER") if "MACPOWER" in symbols else 0
        sel_sym = st.selectbox("Select NSE Stock", symbols, index=default_idx)
        row_meta = scan_df[scan_df["symbol"] == sel_sym].iloc[0]
        isin = row_meta["isin"]

        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)

        daily = pd.read_parquet(DAILY_DIR / f"{isin}.parquet")
        struct = build_market_structure(daily, price_mode="split_only")
        zones, snaps = build_zone_history(struct)
        events = detect_events(struct, snaps, params)

        last = struct.iloc[-1]
        last_wk = str(pd.Timestamp(last["week_start"]).date())
        wk_evs = [e for e in events if e.week_start == last_wk]
        brief = evaluate_position_and_brief(HoldingProfile(isin, sel_sym, "TACTICAL", True), last, snaps[-1], wk_evs)

        col_a, col_b = st.columns([2, 1])
        with col_b:
            st.markdown("### Conditional Scenario Brief")
            st.info(f"**Action:** {brief['action']} ({brief['urgency']}) | **ST Regime:** {brief['st_regime']}")
            st.write(f"**Close ({last_wk}):** Rs {brief['close']} | **Confirmed:** {brief['is_confirmed']}")
            st.write(f"**Obstacle Above:** {brief['obstacle_above']}")
            st.write(f"**Floor Below #1:** {brief['floor_below_1']}")
            st.write(f"**Floor Below #2:** {brief['floor_below_2']}")
            st.success(f"**Bull Trigger:** {brief['bullish_scenario']}")
            st.error(f"**Bear Invalidation:** {brief['bearish_scenario']}")

        with col_a:
            plot_df = struct.tail(120).copy()
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=plot_df["week_start"],
                    open=plot_df["open"],
                    high=plot_df["high"],
                    low=plot_df["low"],
                    close=plot_df["close"],
                    name=sel_sym,
                )
            )
            fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["st_7_line"], name="ST(7,3)", line=dict(color="green", width=1.5)))
            fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["st_10_line"], name="ST(10,3)", line=dict(color="darkgreen", width=1.5, dash="dot")))
            if "W_EMA_200" in plot_df.columns:
                fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["W_EMA_200"], name="W_EMA_200", line=dict(color="blue", width=1.5)))

            for z in snaps[-1]:
                if z.state in ("ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED"):
                    fill_col = "rgba(0, 180, 120, 0.15)" if "DEMAND" in z.current_role else "rgba(30, 120, 240, 0.15)"
                    fig.add_hrect(y0=z.zone_low, y1=z.zone_high, fillcolor=fill_col, line_width=0)

            fig.update_layout(height=580, xaxis_rangeslider_visible=False, title=f"{sel_sym} - Weekly Chart (Monday Week Labels)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recent Detected Events")
        if events:
            st.dataframe(pd.DataFrame([vars(e) for e in events[-15:]]), use_container_width=True, hide_index=True)

    elif page == "3. Watchlist & Position Manager":
        st.subheader("Tracked Holdings & Watchlist Scenario Briefs")
        if not briefs_df.empty:
            st.dataframe(briefs_df, use_container_width=True, hide_index=True)

        st.markdown("#### Add / Update Watchlist Symbol")
        with st.form("add_watch"):
            sym_in = st.text_input("NSE Symbol (e.g., HAL, BSE, BEL)").strip().upper()
            mode_in = st.selectbox("Policy Mode", ["TACTICAL", "LONG_TERM"])
            in_pos = st.checkbox("Currently Holding Position", value=False)
            entry_px = st.number_input("Entry Price (optional)", min_value=0.0, value=0.0)
            notes_in = st.text_input("Notes")
            if st.form_submit_button("Save to Watchlist") and sym_in:
                match = scan_df[scan_df["symbol"] == sym_in]
                if match.empty:
                    st.error(f"Symbol {sym_in} not found in latest scan.")
                else:
                    isin_val = str(match.iloc[0]["isin"])
                    con = duckdb.connect(str(DB_FILE))
                    con.execute(
                        """
                        INSERT OR REPLACE INTO watchlist_holdings (isin, symbol, mode, in_position, entry_price, notes)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [isin_val, sym_in, mode_in, in_pos, entry_px if entry_px > 0 else None, notes_in],
                    )
                    con.close()
                    st.success(f"Saved {sym_in} ({isin_val}). Re-run `daily_scan` to refresh briefs.")

    elif page == "4. Empirical Research Lab":
        st.subheader("Phase C Full-Universe NSE Empirical Validation Summary")
        if REPORT_FILE.exists():
            st.markdown(REPORT_FILE.read_text(encoding="utf-8"))
        else:
            st.info("Run `python -m src.research.phase_c_matrix` to generate the report.")


if __name__ == "__main__":
    main()
'''

for rel_path, content in FILES.items():
    target = ROOT / rel_path
    target.write_text(content, encoding="utf-8")
    print(f"Wrote {rel_path}")

print("Phase D installation complete.")
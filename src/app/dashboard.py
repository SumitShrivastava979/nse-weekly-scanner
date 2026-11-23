from __future__ import annotations

import json
import urllib.request
import zipfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
EVENTS_FILE = ROOT / "data" / "parquet" / "phase_c_events.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
REPORT_FILE = ROOT / "reports" / "phase_c_empirical_summary.md"

st.set_page_config(page_title="NSE Weekly Structure & Zone Engine", layout="wide")


def _get_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, ""))
    except Exception:
        return ""


def init_cloud_dashboard() -> None:
    expected_pw = _get_secret("DASHBOARD_PASSWORD")
    if expected_pw and not st.session_state.get("authenticated"):
        st.title("NSE Weekly Structure & Zone Engine")
        pw = st.text_input("Enter Dashboard Password", type="password")
        if pw == expected_pw:
            st.session_state["authenticated"] = True
            st.rerun()
        elif pw:
            st.error("Incorrect password.")
        st.stop()

    gh_token = _get_secret("GITHUB_TOKEN")
    if not gh_token:
        return

    def fetch_release_state() -> None:
        api_url = "https://api.github.com/repos/SumitShrivastava979/nse-weekly-scanner/releases/tags/state-v1"
        req = urllib.request.Request(
            api_url,
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "nse-scanner-dashboard",
            },
        )
        with urllib.request.urlopen(req) as resp:
            release = json.loads(resp.read().decode())
        asset = next(a for a in release["assets"] if a["name"] == "scanner_state.zip")

        dl_req = urllib.request.Request(
            asset["url"],
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/octet-stream",
                "User-Agent": "nse-scanner-dashboard",
            },
        )
        zip_path = ROOT / "scanner_state.zip"
        with urllib.request.urlopen(dl_req) as resp, open(zip_path, "wb") as f:
            while chunk := resp.read(1024 * 1024):
                f.write(chunk)

        with zipfile.ZipFile(zip_path) as z:
            for info in z.infolist():
                clean = info.filename.replace("\\", "/").lstrip("/")
                if clean.endswith("/"):
                    continue
                target = ROOT / (clean if clean.startswith("data/") else f"data/{clean}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        zip_path.unlink(missing_ok=True)

    if not DB_FILE.exists():
        with st.spinner("Syncing latest NSE EOD state from GitHub Release..."):
            fetch_release_state()

    if st.sidebar.button("Refresh Cloud EOD Data"):
        with st.spinner("Downloading latest scanner_state.zip..."):
            fetch_release_state()
        st.cache_data.clear()
        st.rerun()


init_cloud_dashboard()


@st.cache_data(ttl=300)
def load_scan_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(DB_FILE), read_only=True)
    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    scan = con.execute("SELECT * FROM latest_scan").fetchdf()
    briefs = con.execute("SELECT * FROM latest_briefs").fetchdf() if "latest_briefs" in tables else pd.DataFrame()
    hist = con.execute("SELECT * FROM scan_history ORDER BY week_start DESC, priority_score DESC").fetchdf() if "scan_history" in tables else pd.DataFrame()
    con.close()
    return scan, briefs, hist


@st.cache_data(ttl=600)
def load_phase_c_history() -> pd.DataFrame:
    if not EVENTS_FILE.exists():
        return pd.DataFrame()
    df = pd.read_parquet(EVENTS_FILE)
    return df[df["direction"] == "BULLISH"].copy()


def main() -> None:
    st.title("NSE Weekly Structure, Zone-Event & Position Engine")
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Daily Command Center",
            "2. Stock Deep-Dive & Scenario Brief",
            "3. Watchlist & Position Manager",
            "4. Empirical Research Lab",
            "5. Historical Signals Log",
        ],
    )

    if not DB_FILE.exists():
        st.warning("Run python -m src.scanner.daily_scan first to populate scanner_state.duckdb.")
        return

    scan_df, briefs_df, hist_df = load_scan_tables()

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
        default_idx = symbols.index("DATAPATTNS") if "DATAPATTNS" in symbols else (symbols.index("MACPOWER") if "MACPOWER" in symbols else 0)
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
                    st.success(f"Saved {sym_in} ({isin_val}). Re-run daily_scan to refresh briefs.")

    elif page == "4. Empirical Research Lab":
        st.subheader("Phase C Full-Universe NSE Empirical Validation Summary")
        if REPORT_FILE.exists():
            st.markdown(REPORT_FILE.read_text(encoding="utf-8"))
        else:
            st.info("Run python -m src.research.phase_c_matrix to generate the report.")

    elif page == "5. Historical Signals Log":
        st.subheader("Historical Priority Alerts & Bullish Zone-Event Archive")
        latest_px = scan_df.set_index("isin")["close"].to_dict()

        if not hist_df.empty:
            st.markdown("#### Forward Cloud Scanner Ledger (scan_history, Score >= 75)")
            h_view = hist_df.copy()
            h_view["current_close"] = h_view["isin"].map(latest_px)
            h_view["return_since_pct"] = ((h_view["current_close"] - h_view["close"]) / h_view["close"] * 100.0).round(2)
            st.dataframe(h_view, use_container_width=True, hide_index=True)

        ev_df = load_phase_c_history()
        if not ev_df.empty:
            st.markdown("#### Full Historical Bullish Events (phase_c_events.parquet)")
            f1, f2, f3 = st.columns(3)
            sym_q = f1.text_input("Filter Symbol (e.g., DATAPATTNS)").strip().upper()
            wk_from = f2.text_input("Week Start From (YYYY-MM-DD)", value="2026-01-01").strip()
            only_t1 = f3.checkbox("Tier-1 Buy/Buy Aligned Only", value=True)

            sub = ev_df[ev_df["is_tradable"]]
            if sym_q:
                sub = sub[sub["symbol"].str.upper().str.contains(sym_q)]
            if wk_from:
                sub = sub[sub["week_start"].astype(str) >= wk_from]
            if only_t1 and "tier_tag" in sub.columns:
                sub = sub[sub["tier_tag"] == "TIER_1_ALIGNED"]

            sub = sub.sort_values(["week_start", "symbol"], ascending=[False, True])
            st.caption(f"Showing {len(sub):,} matching historical bullish events.")
            st.dataframe(sub.head(500), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Filtered History CSV",
                data=sub.to_csv(index=False).encode("utf-8"),
                file_name="nse_historical_signals.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()

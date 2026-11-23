from __future__ import annotations

import datetime as dt
import difflib
import html
import json
import sys
import urllib.request
import zipfile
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
from src.data.screener_fundamentals import CACHE_FILE as FUND_CACHE_FILE
from src.data.screener_fundamentals import refresh_fundamentals_cache
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

DB_FILE = ROOT / "data" / "scanner_state.duckdb"
DAILY_DIR = ROOT / "data" / "parquet" / "daily_by_isin"
EVENTS_FILE = ROOT / "data" / "parquet" / "phase_c_events.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
REPORT_FILE = ROOT / "reports" / "phase_c_empirical_summary.md"

st.set_page_config(page_title="NSE Weekly Structure & Zone Engine", layout="wide")


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1460px; }
        div[data-testid="stMetric"] {
            background: #1B2230;
            border: 1px solid #2A3447;
            border-radius: 8px;
            padding: 10px 14px;
        }
        table.nse-grid {
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
            font-size: 12.5px;
            line-height: 1.32;
            background: #181F2C;
            border: 1px solid #2A3447;
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 1rem;
        }
        table.nse-grid thead th {
            background: #20293A;
            color: #9FB0C7;
            font-weight: 600;
            font-size: 11.5px;
            text-align: left;
            padding: 8px 7px;
            border-bottom: 1px solid #2E3A50;
            white-space: normal;
            word-wrap: break-word;
            vertical-align: bottom;
        }
        table.nse-grid tbody td {
            padding: 7px 7px;
            border-bottom: 1px solid #232C3D;
            color: #DCE4EE;
            white-space: normal;
            word-wrap: break-word;
            vertical-align: middle;
        }
        table.nse-grid tbody tr:hover { background: #222B3C; }
        .sym-cell { font-weight: 700; color: #EEF2F6; font-size: 13px; }
        .tier-sub { display: block; font-size: 10.5px; color: #8B9BB4; font-weight: 400; }
        .setup-pill {
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            background: #243044;
            color: #C4D0DF;
            font-size: 11px;
            font-weight: 500;
        }
        .score-wrap { display: flex; align-items: center; gap: 6px; }
        .score-track {
            flex: 1;
            height: 6px;
            background: #283245;
            border-radius: 4px;
            overflow: hidden;
            min-width: 42px;
        }
        .score-fill { height: 100%; border-radius: 4px; }
        .score-num { font-weight: 600; font-size: 12px; min-width: 20px; text-align: right; }
        .fund-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 11px;
            font-weight: 600;
        }
        .fund-exc { background: rgba(94, 158, 132, 0.18); color: #7EC4A6; border: 1px solid rgba(126, 196, 166, 0.30); }
        .fund-good { background: rgba(96, 150, 186, 0.18); color: #82B8D9; border: 1px solid rgba(130, 184, 217, 0.30); }
        .fund-fair { background: rgba(194, 155, 82, 0.18); color: #D4B270; border: 1px solid rgba(212, 178, 112, 0.30); }
        .fund-weak { background: rgba(181, 101, 101, 0.18); color: #C98282; border: 1px solid rgba(201, 130, 130, 0.30); }
        .fund-na { color: #64748B; font-size: 11.5px; }
        .num-cell { text-align: right; font-variant-numeric: tabular-nums; }
        .lvl-cell { font-size: 11.5px; color: #C4D0DF; }
        </style>
        """,
        unsafe_allow_html=True,
    )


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
_inject_custom_css()


@st.cache_data(ttl=300)
def load_scan_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(DB_FILE), read_only=True)
    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    scan = con.execute("SELECT * FROM latest_scan").fetchdf()
    briefs = con.execute("SELECT * FROM latest_briefs").fetchdf() if "latest_briefs" in tables else pd.DataFrame()
    hist = con.execute("SELECT * FROM scan_history ORDER BY week_start DESC, priority_score DESC").fetchdf() if "scan_history" in tables else pd.DataFrame()
    con.close()
    return scan, briefs, hist


@st.cache_data(ttl=300)
def load_fundamentals_df() -> pd.DataFrame:
    if not FUND_CACHE_FILE.exists():
        return pd.DataFrame(columns=["symbol", "fund_rating", "fund_score"])
    return pd.read_parquet(FUND_CACHE_FILE)


@st.cache_data(ttl=600)
def load_phase_c_history() -> pd.DataFrame:
    if not EVENTS_FILE.exists():
        return pd.DataFrame()
    df = pd.read_parquet(EVENTS_FILE)
    return df[df["direction"] == "BULLISH"].copy()


def _jump_to_stock(symbol: str) -> None:
    st.session_state["selected_symbol"] = symbol
    st.session_state["nav_page"] = "2. Stock Deep-Dive & Scenario Brief"
    st.rerun()


def _fmt_cr(val: object) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"₹{float(val):,.1f} Cr"


@st.dialog("Screener.in Fundamental Scorecard", width="large")
def show_fundamental_modal(symbol: str) -> None:
    fund_df = load_fundamentals_df()
    match = fund_df[fund_df["symbol"] == symbol] if not fund_df.empty else pd.DataFrame()

    if match.empty:
        with st.spinner(f"Fetching live Screener.in data for {symbol}..."):
            updated = refresh_fundamentals_cache([symbol], ttl_days=7, max_new_fetches=1, pause_sec=0.0)
            st.cache_data.clear()
            match = updated[updated["symbol"] == symbol] if not updated.empty else pd.DataFrame()

    if match.empty:
        st.warning(f"Could not retrieve Screener.in fundamentals for **{symbol}**.")
        return

    r = match.iloc[0]
    rating = str(r.get("fund_rating", "N/A"))
    score = float(r.get("fund_score", 0.0))
    scope = str(r.get("scope", "consolidated")).title()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Rating", rating)
    c2.metric("Fundamental Score", f"{score:.1f} / 10")
    c3.metric("ROCE %", f"{r['roce_pct']:.1f}%" if pd.notna(r.get("roce_pct")) else "N/A")
    c4.metric("Stock P/E", f"{r['stock_pe']:.1f}" if pd.notna(r.get("stock_pe")) else "N/A")

    st.divider()

    fy_ok = bool(r.get("fy_higher"))
    yoy_ok = bool(r.get("yoy_q_higher"))
    qoq_ok = bool(r.get("qoq_q_higher"))
    de_val = r.get("debt_to_equity")
    cur_px = r.get("cur_price")
    iv_val = r.get("intrinsic_value")

    de_status = (
        f"✅ Low ({de_val:.2f})" if pd.notna(de_val) and de_val <= 0.5
        else (f"⚠️ Moderate ({de_val:.2f})" if pd.notna(de_val) and de_val <= 1.0
        else (f"❌ High ({de_val:.2f})" if pd.notna(de_val) else "N/A"))
    )

    if pd.notna(cur_px) and pd.notna(iv_val) and iv_val > 0:
        disc_pct = (iv_val - cur_px) / iv_val * 100.0
        if cur_px <= iv_val:
            iv_status = f"✅ Below IV (+{disc_pct:.0f}% margin)"
        elif cur_px <= iv_val * 1.15:
            iv_status = f"⚠️ Near IV ({abs(disc_pct):.0f}% above)"
        else:
            iv_status = f"❌ Above IV ({abs(disc_pct):.0f}% premium)"
    else:
        iv_status = "N/A"

    rows = [
        {
            "Criterion": "1. Current FY / TTM Profit > Prev FY Profit (3 pts)",
            "Status": "✅ Pass" if fy_ok else "❌ Fail",
            "Current": f"{r.get('curr_fy_label', '')}: {_fmt_cr(r.get('curr_fy_np'))}",
            "Comparison": f"{r.get('prev_fy_label', '')}: {_fmt_cr(r.get('prev_fy_np'))}",
        },
        {
            "Criterion": "2. Latest QE Profit > Same QE Last Year (3 pts)",
            "Status": "✅ Pass" if yoy_ok else "❌ Fail",
            "Current": f"{r.get('latest_q_label', '')}: {_fmt_cr(r.get('latest_q_np'))}",
            "Comparison": f"{r.get('yoy_q_label', '')}: {_fmt_cr(r.get('yoy_q_np'))}",
        },
        {
            "Criterion": "3. Debt-to-Equity Ratio (2 pts)",
            "Status": de_status,
            "Current": f"D/E = {de_val:.2f}" if pd.notna(de_val) else "N/A",
            "Comparison": "Target <= 0.50",
        },
        {
            "Criterion": "4. Latest QE Profit > Immediate Prev QE (1 pt)",
            "Status": "✅ Pass" if qoq_ok else "❌ Fail",
            "Current": f"{r.get('latest_q_label', '')}: {_fmt_cr(r.get('latest_q_np'))}",
            "Comparison": f"{r.get('prev_q_label', '')}: {_fmt_cr(r.get('prev_q_np'))}",
        },
        {
            "Criterion": "5. Price vs. Graham Intrinsic Value (1 pt)",
            "Status": iv_status,
            "Current": f"Price: ₹{cur_px:,.2f}" if pd.notna(cur_px) else "N/A",
            "Comparison": f"Intrinsic Val: ₹{iv_val:,.2f}" if pd.notna(iv_val) else "N/A",
        },
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"Source: Screener.in ({scope})  |  [Open on Screener.in](https://www.screener.in/company/{symbol}/)")


def render_weekly_chart(isin: str, symbol: str, height: int = 540) -> None:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    daily = pd.read_parquet(DAILY_DIR / f"{isin}.parquet")
    struct = build_market_structure(daily, price_mode="split_only")
    zones, snaps = build_zone_history(struct)
    events = detect_events(struct, snaps, params)

    last = struct.iloc[-1]
    last_wk = str(pd.Timestamp(last["week_start"]).date())
    wk_evs = [e for e in events if e.week_start == last_wk]
    brief = evaluate_position_and_brief(HoldingProfile(isin, symbol, "TACTICAL", True), last, snaps[-1], wk_evs)

    col_a, col_b = st.columns([2.2, 1])
    with col_b:
        st.markdown("### Conditional Scenario Brief")
        st.info(f"**Action:** {brief['action']} ({brief['urgency']}) | **Regime:** {brief['st_regime']}")
        st.write(f"**Close ({last_wk}):** Rs {brief['close']} | **Confirmed:** {brief['is_confirmed']}")
        st.write(f"**Obstacle Above:** {brief['obstacle_above']}")
        st.write(f"**Floor Below #1:** {brief['floor_below_1']}")
        st.write(f"**Floor Below #2:** {brief['floor_below_2']}")
        st.success(f"**Bull Trigger:** {brief['bullish_scenario']}")
        st.error(f"**Bear Invalidation:** {brief['bearish_scenario']}")
        if st.button(f"View {symbol} Fundamental Scorecard", use_container_width=True):
            show_fundamental_modal(symbol)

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
                name=symbol,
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

        fig.update_layout(height=height, xaxis_rangeslider_visible=False, title=f"{symbol} — Weekly Structure & Zones")
        st.plotly_chart(fig, use_container_width=True)


def _attach_fundamentals(df: pd.DataFrame, fund_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if fund_df.empty:
        out["fund_rating"] = "—"
        return out
    rating_map = fund_df.set_index("symbol")["fund_rating"].to_dict()
    out["fund_rating"] = out["symbol"].map(rating_map).fillna("—")
    return out


def _score_color(score: float) -> str:
    if score >= 80.0:
        return "#5E9E84"  # Muted Sage Green
    if score >= 65.0:
        return "#C29B52"  # Muted Warm Ochre
    return "#B56565"      # Muted Dusty Terracotta


def _fund_badge_html(rating: str) -> str:
    cls_map = {
        "Excellent": "fund-exc",
        "Good": "fund-good",
        "Fair": "fund-fair",
        "Weak": "fund-weak",
    }
    cls = cls_map.get(rating)
    if not cls:
        return '<span class="fund-na">—</span>'
    return f'<span class="fund-badge {cls}">{html.escape(rating)}</span>'


def _render_wrapped_table(df: pd.DataFrame) -> None:
    rows_html: list[str] = []
    for _, r in df.iterrows():
        sym = html.escape(str(r["symbol"]))
        tier = html.escape(str(r.get("liquidity_tier", "")).replace("_", " "))
        setup = html.escape(str(r.get("setup_label", "")).replace("_", " "))
        sc = float(r.get("priority_score", 0.0))
        bar_col = _score_color(sc)
        fund_html = _fund_badge_html(str(r.get("fund_rating", "—")))
        close_px = f"₹{float(r['close']):,.2f}" if pd.notna(r.get("close")) else "—"
        obs = html.escape(str(r.get("obstacle_above", "—")))
        flr = html.escape(str(r.get("floor_below", "—")))
        rr = f"{float(r['indicative_rr']):.1f}x" if pd.notna(r.get("indicative_rr")) else "—"
        tov = f"{float(r['median_turnover_cr']):.1f}" if pd.notna(r.get("median_turnover_cr")) else "—"
        dlv = f"{float(r['median_delivery_pct']):.0f}%" if pd.notna(r.get("median_delivery_pct")) else "—"
        rsi = f"{float(r['rsi_14']):.1f}" if pd.notna(r.get("rsi_14")) else "—"
        conf = "✓" if bool(r.get("is_confirmed")) else "…"

        rows_html.append(
            f"<tr>"
            f"<td><span class='sym-cell'>{sym}</span><span class='tier-sub'>{tier}</span></td>"
            f"<td><span class='setup-pill'>{setup}</span></td>"
            f"<td><div class='score-wrap'><div class='score-track'><div class='score-fill' style='width:{min(100, sc):.0f}%;background:{bar_col};'></div></div><span class='score-num' style='color:{bar_col};'>{sc:.0f}</span></div></td>"
            f"<td>{fund_html}</td>"
            f"<td class='num-cell'>{close_px}</td>"
            f"<td class='lvl-cell'>{obs}</td>"
            f"<td class='lvl-cell'>{flr}</td>"
            f"<td class='num-cell'>{rr}</td>"
            f"<td class='num-cell'>{tov}</td>"
            f"<td class='num-cell'>{dlv}</td>"
            f"<td class='num-cell'>{rsi}</td>"
            f"<td style='text-align:center;'>{conf}</td>"
            f"</tr>"
        )

    table_html = f"""
    <table class="nse-grid">
      <colgroup>
        <col style="width:11%;"><col style="width:14%;"><col style="width:10%;"><col style="width:9%;">
        <col style="width:8%;"><col style="width:14%;"><col style="width:14%;"><col style="width:5%;">
        <col style="width:6%;"><col style="width:5%;"><col style="width:4%;"><col style="width:3%;">
      </colgroup>
      <thead>
        <tr>
          <th>Symbol &amp;<br>Tier</th>
          <th>Pattern<br>Setup</th>
          <th>Pattern<br>Score</th>
          <th>Screener<br>Rating</th>
          <th style="text-align:right;">Close<br>(₹)</th>
          <th>Obstacle<br>Above</th>
          <th>Floor<br>Below</th>
          <th style="text-align:right;">Head/<br>Floor</th>
          <th style="text-align:right;">T/O<br>(Cr)</th>
          <th style="text-align:right;">Deliv<br>%</th>
          <th style="text-align:right;">RSI<br>(14)</th>
          <th style="text-align:center;">Cnf</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def main() -> None:
    st.title("NSE Weekly Structure, Zone-Event & Position Engine")
    pages = [
        "1. Daily Command Center",
        "2. Stock Deep-Dive & Scenario Brief",
        "3. Watchlist & Position Manager",
        "4. Empirical Research Lab",
        "5. Historical Signals Log",
    ]
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = pages[0]

    page = st.sidebar.radio("Navigation", pages, key="nav_page")

    if not DB_FILE.exists():
        st.warning("Run `python -m src.scanner.daily_scan` first to populate scanner_state.duckdb.")
        return

    scan_df, briefs_df, hist_df = load_scan_tables()
    fund_df = load_fundamentals_df()

    if page == "1. Daily Command Center":
        only_tradable = st.sidebar.checkbox("Operationally Tradable Only (EQ, >= Rs 1 Cr)", value=True)

        latest_wk = str(scan_df["week_start"].iloc[0]) if not scan_df.empty else ""
        hist_weeks = sorted(hist_df["week_start"].astype(str).unique().tolist()) if not hist_df.empty else []
        all_weeks = sorted(set(hist_weeks + ([latest_wk] if latest_wk else [])))

        if "selected_week" not in st.session_state or st.session_state["selected_week"] not in all_weeks:
            st.session_state["selected_week"] = all_weeks[-1] if all_weeks else latest_wk

        cur_wk = st.session_state["selected_week"]
        wk_idx = all_weeks.index(cur_wk) if cur_wk in all_weeks else len(all_weeks) - 1

        nav1, nav2, nav3, nav4 = st.columns([1.1, 2.2, 1.1, 1.1])
        with nav1:
            if st.button("◀ Prev Week", disabled=(wk_idx <= 0), use_container_width=True):
                st.session_state["selected_week"] = all_weeks[wk_idx - 1]
                st.rerun()
        with nav2:
            picked_date = st.date_input(
                "Jump to Week (Calendar)",
                value=dt.date.fromisoformat(cur_wk),
                min_value=dt.date.fromisoformat(all_weeks[0]) if all_weeks else dt.date(2025, 1, 1),
                max_value=dt.date.fromisoformat(all_weeks[-1]) + dt.timedelta(days=6) if all_weeks else dt.date.today(),
                label_visibility="collapsed",
            )
            snapped_monday = (picked_date - dt.timedelta(days=picked_date.weekday())).isoformat()
            if snapped_monday != cur_wk and all_weeks:
                target_wk = snapped_monday if snapped_monday in all_weeks else min(
                    all_weeks, key=lambda w: abs((dt.date.fromisoformat(w) - dt.date.fromisoformat(snapped_monday)).days)
                )
                if target_wk != cur_wk:
                    st.session_state["selected_week"] = target_wk
                    st.rerun()
        with nav3:
            if st.button("Next Week ▶", disabled=(wk_idx >= len(all_weeks) - 1), use_container_width=True):
                st.session_state["selected_week"] = all_weeks[wk_idx + 1]
                st.rerun()
        with nav4:
            if st.button("Latest Week", disabled=(wk_idx == len(all_weeks) - 1), use_container_width=True):
                st.session_state["selected_week"] = all_weeks[-1]
                st.rerun()

        is_latest = (cur_wk == latest_wk)
        if is_latest:
            active_df = scan_df.copy()
        else:
            active_df = hist_df[hist_df["week_start"].astype(str) == cur_wk].copy()
            if "st_regime" not in active_df.columns:
                active_df["st_regime"] = "Buy/Buy"

        df = active_df[active_df["is_tradable"]].copy() if only_tradable else active_df.copy()
        df = _attach_fundamentals(df, fund_df)

        wk_end = str(df["week_end"].iloc[0]) if not df.empty else cur_wk
        wk_conf = bool(df["is_confirmed"].iloc[0]) if not df.empty else True
        mode_tag = "LIVE SCAN" if is_latest else "HISTORICAL ARCHIVE"
        st.caption(
            f"**{mode_tag}**  |  **Week:** {cur_wk} to {wk_end}  |  "
            f"**Candle Status:** {'Confirmed Close' if wk_conf else 'Developing Mid-Week'}"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Universe Scanned" if is_latest else "Logged Setups", f"{len(df):,}")
        c2.metric("Confirmed Priority (>=75)", int((df["bucket"] == "CONFIRMED_PRIORITY").sum()))
        c3.metric("Developing Priority (Mid-Week)", int((df["bucket"] == "DEVELOPING_PRIORITY").sum()))
        c4.metric("Watch Candidates (55-74)", int((df["bucket"] == "WATCH_CANDIDATE").sum()))

        st.divider()

        f1, f2, f3, f4 = st.columns([1.8, 1.4, 1.3, 1.3])
        active_setups = sorted([s for s in df[df["priority_score"] >= 55.0]["setup_label"].unique() if s != "NONE"])
        sel_setups = f1.multiselect("Filter by Setup Type", active_setups, default=[])
        sel_funds = f2.multiselect("Filter by Fundamentals", ["Excellent", "Good", "Fair", "Weak", "—"], default=[])
        tiers = sorted(df["liquidity_tier"].dropna().unique().tolist())
        sel_tiers = f3.multiselect("Filter by Liquidity Tier", tiers, default=[])
        sym_search = f4.text_input("Quick Symbol Search").strip().upper()

        if sel_setups:
            df = df[df["setup_label"].isin(sel_setups)]
        if sel_funds:
            df = df[df["fund_rating"].isin(sel_funds)]
        if sel_tiers:
            df = df[df["liquidity_tier"].isin(sel_tiers)]
        if sym_search:
            df = df[df["symbol"].str.upper().str.contains(sym_search)]

        prio = df[df["priority_score"] >= 75.0].sort_values(["priority_score", "median_turnover_cr"], ascending=[False, False])
        watch = df[(df["priority_score"] >= 55.0) & (df["priority_score"] < 75.0)].sort_values(
            ["priority_score", "median_turnover_cr"], ascending=[False, False]
        )
        cached_syms = set(fund_df["symbol"].astype(str)) if not fund_df.empty else set()

        # Priority Section Header + Dedicated Priority Controls
        p_hdr, p_pick, p_chart, p_modal, p_sync = st.columns([2.3, 1.5, 0.9, 1.0, 1.1])
        p_hdr.subheader(f"Priority Setups ({len(prio)})")
        if not prio.empty:
            prio_syms = prio["symbol"].tolist()
            p_sel = p_pick.selectbox("Priority Stock", prio_syms, label_visibility="collapsed", key=f"p_pick_{cur_wk}")
            if p_chart.button("Chart", use_container_width=True, key=f"p_chart_{cur_wk}"):
                _jump_to_stock(p_sel)
            if p_modal.button("Scorecard", use_container_width=True, key=f"p_modal_{cur_wk}"):
                show_fundamental_modal(p_sel)
            missing_prio = [s for s in prio_syms if s not in cached_syms]
            p_sync_lbl = f"Sync Priority ({len(missing_prio)})" if missing_prio else "Re-Sync Priority"
            if p_sync.button(p_sync_lbl, use_container_width=True, key=f"p_sync_{cur_wk}"):
                batch = missing_prio[:40] if missing_prio else prio_syms[:40]
                with st.spinner(f"Fetching Screener.in ratings for {len(batch)} Priority stocks..."):
                    refresh_fundamentals_cache(batch, ttl_days=7, max_new_fetches=40, pause_sec=0.8)
                st.cache_data.clear()
                st.rerun()

        if prio.empty:
            st.info("No stocks match the current filter in the Priority tier for this week.")
        else:
            _render_wrapped_table(prio)

        # Secondary Watch Section Header + Dedicated On-Demand Secondary Controls
        w_hdr, w_pick, w_chart, w_modal, w_sync = st.columns([2.3, 1.5, 0.9, 1.0, 1.1])
        w_hdr.subheader(f"Secondary Watch ({len(watch)})")
        if not watch.empty:
            watch_top = watch.head(100)
            watch_syms = watch_top["symbol"].tolist()
            w_sel = w_pick.selectbox("Secondary Stock", watch_syms, label_visibility="collapsed", key=f"w_pick_{cur_wk}")
            if w_chart.button("Chart", use_container_width=True, key=f"w_chart_{cur_wk}"):
                _jump_to_stock(w_sel)
            if w_modal.button("Scorecard", use_container_width=True, key=f"w_modal_{cur_wk}"):
                show_fundamental_modal(w_sel)
            missing_watch = [s for s in watch_syms if s not in cached_syms]
            w_sync_lbl = f"Sync Secondary ({len(missing_watch)})" if missing_watch else "Re-Sync Secondary"
            if w_sync.button(w_sync_lbl, use_container_width=True, key=f"w_sync_{cur_wk}"):
                batch = missing_watch[:50] if missing_watch else watch_syms[:50]
                with st.spinner(f"Fetching Screener.in ratings for {len(batch)} Secondary stocks..."):
                    refresh_fundamentals_cache(batch, ttl_days=7, max_new_fetches=50, pause_sec=0.8)
                st.cache_data.clear()
                st.rerun()

        if watch.empty:
            st.info("No stocks match the current filter in the Watch tier for this week.")
        else:
            _render_wrapped_table(watch.head(100))

    elif page == "2. Stock Deep-Dive & Scenario Brief":
        symbols = sorted(scan_df["symbol"].unique().tolist())
        saved_sym = st.session_state.get("selected_symbol", "")
        if saved_sym in symbols:
            default_idx = symbols.index(saved_sym)
        elif "DATAPATTNS" in symbols:
            default_idx = symbols.index("DATAPATTNS")
        else:
            default_idx = 0

        sel_sym = st.selectbox("Select NSE Stock (type to search)", symbols, index=default_idx)
        st.session_state["selected_symbol"] = sel_sym
        row_meta = scan_df[scan_df["symbol"] == sel_sym].iloc[0]
        isin = row_meta["isin"]

        render_weekly_chart(isin, sel_sym, height=580)

        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        daily = pd.read_parquet(DAILY_DIR / f"{isin}.parquet")
        struct = build_market_structure(daily, price_mode="split_only")
        _, snaps = build_zone_history(struct)
        events = detect_events(struct, snaps, params)

        st.subheader("Recent Detected Events")
        if events:
            st.dataframe(pd.DataFrame([vars(e) for e in events[-15:]]), use_container_width=True, hide_index=True)

    elif page == "3. Watchlist & Position Manager":
        st.subheader("Tracked Holdings & Watchlist Scenario Briefs")
        if not briefs_df.empty:
            st.dataframe(briefs_df, use_container_width=True, hide_index=True)

        st.markdown("#### Add / Update Watchlist Symbol")
        with st.form("add_watch"):
            symbols = sorted(scan_df["symbol"].unique().tolist())
            sym_in = st.selectbox("Select NSE Symbol", [""] + symbols)
            mode_in = st.selectbox("Policy Mode", ["TACTICAL", "LONG_TERM"])
            in_pos = st.checkbox("Currently Holding Position", value=False)
            entry_px = st.number_input("Entry Price (optional)", min_value=0.0, value=0.0)
            notes_in = st.text_input("Notes")
            if st.form_submit_button("Save to Watchlist") and sym_in:
                match = scan_df[scan_df["symbol"] == sym_in]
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

    elif page == "5. Historical Signals Log":
        st.subheader("Historical Priority Alerts & Bullish Zone-Event Archive")
        latest_px = scan_df.set_index("isin")["close"].to_dict()

        if not hist_df.empty:
            st.markdown("#### Weekly Scan Archive (`scan_history`, Score >= 55)")
            h_view = hist_df.copy()
            h_view["current_close"] = h_view["isin"].map(latest_px)
            h_view["return_since_pct"] = ((h_view["current_close"] - h_view["close"]) / h_view["close"] * 100.0).round(2)
            st.dataframe(h_view.head(500), use_container_width=True, hide_index=True)

        ev_df = load_phase_c_history()
        if not ev_df.empty:
            st.markdown("#### Full Historical Bullish Events (`phase_c_events.parquet`)")
            all_syms = sorted(ev_df["symbol"].dropna().unique().tolist())

            f1, f2, f3, f4 = st.columns([2, 1.5, 1.2, 1.2])
            sel_syms = f1.multiselect("Pick NSE Symbols (type to autocomplete)", all_syms, default=[])
            fuzzy_q = f2.text_input("Or Fuzzy Search (e.g., datapattern)").strip().upper()
            wk_from = f3.text_input("Week Start From", value="2026-01-01").strip()
            only_t1 = f4.checkbox("Tier-1 Buy/Buy Only", value=True)

            sub = ev_df[ev_df["is_tradable"]]
            if sel_syms:
                sub = sub[sub["symbol"].isin(sel_syms)]
            elif fuzzy_q:
                matched_syms = {
                    s for s in all_syms
                    if fuzzy_q in s or difflib.SequenceMatcher(None, fuzzy_q, s).ratio() >= 0.65
                }
                if matched_syms:
                    st.caption(f"Matched symbols: {', '.join(sorted(matched_syms)[:10])}")
                sub = sub[sub["symbol"].isin(matched_syms)]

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

from __future__ import annotations

import datetime as dt
import difflib
import html
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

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
from src.data.screener_fundamentals import refresh_fundamentals_cache, score_screener_metrics
from src.portfolio import (
    DEFAULT_BROKERS,
    PORTFOLIO_COLUMNS,
    PORTFOLIO_FILE,
    apply_portfolio_import,
    download_portfolio_from_release,
    evaluate_portfolio_holdings,
    load_portfolio,
    normalize_nse_symbol,
    parse_broker_csv,
    save_portfolio,
    upload_portfolio_to_release,
)
from src.scanner.daily_scan import init_duckdb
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
        .sym-link, .sym-link:visited {
            color: #EEF2F6;
            text-decoration: none;
            font-weight: 700;
        }
        .sym-link:hover {
            color: #FFFFFF;
            text-decoration: underline;
        }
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
        .score-num { font-weight: 600; font-size: 12px; min-width: 22px; text-align: right; }
        .fund-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 11px;
            font-weight: 600;
        }
        .fund-exc { background: rgba(94, 158, 132, 0.16); color: #7EC4A6; border: 1px solid rgba(126, 196, 166, 0.28); }
        .fund-good { background: rgba(96, 150, 186, 0.16); color: #82B8D9; border: 1px solid rgba(130, 184, 217, 0.28); }
        .fund-fair { background: rgba(194, 155, 82, 0.16); color: #D4B270; border: 1px solid rgba(212, 178, 112, 0.28); }
        .fund-weak { background: rgba(158, 123, 123, 0.18); color: #B89494; border: 1px solid rgba(184, 148, 148, 0.28); }
        .fund-na { color: #64748B; font-size: 11.5px; }
        .num-cell { text-align: right; font-variant-numeric: tabular-nums; }
        .lvl-cell { font-size: 11.5px; color: #C4D0DF; }
        .dd-kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            margin: 0.5rem 0 0.85rem 0;
        }
        @media (max-width: 980px) {
            .dd-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .dd-card {
            background: #1B2230;
            border: 1px solid #2A3447;
            border-radius: 8px;
            padding: 10px 12px;
        }
        .dd-card-label {
            font-size: 11px;
            color: #9FB0C7;
            font-weight: 600;
            margin-bottom: 4px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .dd-card-val {
            font-size: 16px;
            font-weight: 700;
            color: #EEF2F6;
            line-height: 1.25;
            word-break: break-word;
        }
        .dd-card-sub {
            font-size: 11.5px;
            color: #9FB0C7;
            margin-top: 3px;
            line-height: 1.3;
            word-break: break-word;
        }
        .dd-plan-box {
            background: #181F2C;
            border: 1px solid #2A3447;
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 0.85rem;
            font-size: 13px;
            line-height: 1.45;
            color: #DCE4EE;
        }
        .dd-pill-wrap { display: flex; flex-wrap: wrap; gap: 7px; margin: 0.3rem 0 0.9rem 0; }
        .dd-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: #20293A;
            color: #DCE4EE;
            border: 1px solid #2E3A50;
        }
        .dd-pill-bull { background: rgba(94, 158, 132, 0.16); color: #8DD1B4; border-color: rgba(126, 196, 166, 0.32); }
        .dd-pill-bear { background: rgba(181, 101, 101, 0.18); color: #E09B9B; border-color: rgba(201, 130, 130, 0.32); }
        .dd-pill-warn { background: rgba(194, 155, 82, 0.16); color: #DFBE7E; border-color: rgba(212, 178, 112, 0.32); }
        .fh-panel {
            background: #181F2C;
            border: 1px solid #2A3447;
            border-radius: 10px;
            padding: 12px 14px;
            margin: 0.35rem 0 0.95rem 0;
        }
        .fh-metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 10px;
        }
        @media (max-width: 980px) {
            .fh-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .fh-mcard {
            background: #1E2738;
            border: 1px solid #2C384E;
            border-radius: 8px;
            padding: 9px 11px;
        }
        .fh-growth-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px 12px;
            padding: 10px 12px;
            background: #141A25;
            border: 1px solid #253044;
            border-radius: 8px;
            margin-bottom: 10px;
        }
        @media (max-width: 980px) {
            .fh-growth-grid { grid-template-columns: repeat(1, minmax(0, 1fr)); }
        }
        .fh-g-title {
            font-size: 11px;
            color: #9FB0C7;
            font-weight: 600;
            margin-bottom: 2px;
        }
        .fh-g-val {
            font-size: 12.5px;
            color: #DCE4EE;
            line-height: 1.35;
        }
        .fh-why-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 7px;
            font-size: 12px;
            color: #9FB0C7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, ""))
    except Exception:
        return ""


def _require_admin_auth(context_label: str = "this section") -> bool:
    expected_pw = _get_secret("DASHBOARD_PASSWORD")
    if not expected_pw or st.session_state.get("authenticated"):
        return True
    st.info(f"Public dashboard mode is read-only. Enter the dashboard password to access {context_label}.")
    pw = st.text_input("Enter Dashboard Password", type="password", key=f"admin_pw_{context_label}")
    if pw == expected_pw:
        st.session_state["authenticated"] = True
        st.rerun()
    elif pw:
        st.error("Incorrect password.")
    return False


def init_cloud_dashboard() -> None:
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
        download_portfolio_from_release(gh_token, PORTFOLIO_FILE)

    if not DB_FILE.exists():
        with st.spinner("Syncing latest NSE EOD state from GitHub Release..."):
            fetch_release_state()
    elif not PORTFOLIO_FILE.exists():
        download_portfolio_from_release(gh_token, PORTFOLIO_FILE)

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


@st.cache_data(ttl=300)
def load_portfolio_alerts_df() -> pd.DataFrame:
    if not DB_FILE.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(DB_FILE), read_only=True)
    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    df = con.execute("SELECT * FROM portfolio_alerts").fetchdf() if "portfolio_alerts" in tables else pd.DataFrame()
    con.close()
    return df


_QUICK_LOOKUP_PLACEHOLDER = "— Select any NSE stock —"


def _apply_stock_navigation(symbol: str) -> None:
    st.session_state["selected_symbol"] = symbol
    st.session_state["deep_dive_week"] = ""
    st.session_state["_pending_nav_page"] = "2. Stock Deep-Dive & Scenario Brief"


def _jump_to_stock(symbol: str) -> None:
    _apply_stock_navigation(symbol)
    st.rerun()


def _on_quick_lookup_change() -> None:
    sym = str(st.session_state.get("quick_lookup_symbol") or "").strip()
    if sym and sym != _QUICK_LOOKUP_PLACEHOLDER:
        _apply_stock_navigation(sym)
        st.session_state["quick_lookup_symbol"] = _QUICK_LOOKUP_PLACEHOLDER


def _fmt_cr(val: object) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"₹{float(val):,.1f} Cr"


def _sync_single_symbol_fundamentals(symbol: str) -> None:
    """Fetch & cache Screener.in fundamentals for a single symbol and rerun cleanly."""
    try:
        with st.spinner(f"Syncing {symbol} from Screener.in..."):
            updated = refresh_fundamentals_cache([symbol], ttl_days=0, max_new_fetches=1, pause_sec=0.0)
        if updated is not None and not updated.empty and symbol in set(updated["symbol"].astype(str)):
            st.cache_data.clear()
            st.rerun()
        else:
            st.warning(
                f"Could not sync Screener.in fundamentals for {symbol}. "
                "Screener.in may be rate-limiting or missing data for this ticker."
            )
    except Exception as exc:
        st.warning(f"Failed to sync {symbol} from Screener.in: {exc}")


def _score_fund_row(r: pd.Series) -> dict[str, Any]:
    """Compute balanced 10-point scorecard metrics for a cached fundamentals row."""
    return score_screener_metrics(
        roce_pct=r.get("roce_pct"),
        debt_to_equity=r.get("debt_to_equity"),
        profit_cagr_3y=r.get("profit_cagr_3y") if "profit_cagr_3y" in r.index else None,
        profit_cagr_5y=r.get("profit_cagr_5y") if "profit_cagr_5y" in r.index else None,
        fy_higher=bool(r.get("fy_higher")),
        yoy_q_higher=bool(r.get("yoy_q_higher")),
        qoq_q_higher=bool(r.get("qoq_q_higher")),
        stock_pe=r.get("stock_pe"),
        cur_price=r.get("cur_price"),
        intrinsic_value=r.get("intrinsic_value"),
    )


def _render_fundamental_scorecard_body(symbol: str) -> None:
    fund_df = load_fundamentals_df()
    match = fund_df[fund_df["symbol"] == symbol] if not fund_df.empty else pd.DataFrame()

    if match.empty:
        try:
            with st.spinner(f"Syncing {symbol} from Screener.in..."):
                updated = refresh_fundamentals_cache([symbol], ttl_days=0, max_new_fetches=1, pause_sec=0.0)
                st.cache_data.clear()
                match = updated[updated["symbol"] == symbol] if not updated.empty else pd.DataFrame()
        except Exception as exc:
            st.warning(f"Could not retrieve Screener.in fundamentals for **{symbol}**: {exc}")
            return

    if match.empty:
        st.warning(f"Could not retrieve Screener.in fundamentals for **{symbol}**.")
        return

    r = match.iloc[0]
    scope = str(r.get("scope", "consolidated")).title()
    roce_val = r.get("roce_pct")
    de_val = r.get("debt_to_equity")
    cagr_3y = r.get("profit_cagr_3y") if "profit_cagr_3y" in r.index else None
    cagr_5y = r.get("profit_cagr_5y") if "profit_cagr_5y" in r.index else None
    fy_ok = bool(r.get("fy_higher"))
    yoy_ok = bool(r.get("yoy_q_higher"))
    qoq_ok = bool(r.get("qoq_q_higher"))
    pe_val = r.get("stock_pe")
    cur_px = r.get("cur_price")
    iv_val = r.get("intrinsic_value")

    scored = _score_fund_row(r)
    rating = scored["fund_rating"]
    score = scored["fund_score"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Rating", rating)
    c2.metric("Fundamental Score", f"{score:.1f} / 10")
    c3.metric("ROCE %", f"{float(roce_val):.1f}%" if pd.notna(roce_val) else "N/A")
    c4.metric("Stock P/E", f"{float(pe_val):.1f}" if pd.notna(pe_val) else "N/A")

    st.divider()

    roce_pts = scored["pts_roce"]
    de_pts = scored["pts_de"]
    growth_pts = scored["pts_growth"]
    mom_pts = scored["pts_momentum"]
    val_pts = scored["pts_valuation"]
    best_cagr = scored["best_profit_cagr"]

    roce_status = (
        f"✅ Strong ({float(roce_val):.1f}%)" if pd.notna(roce_val) and float(roce_val) >= 20.0
        else (f"✅ Good ({float(roce_val):.1f}%)" if pd.notna(roce_val) and float(roce_val) >= 15.0
        else (f"⚠️ Moderate ({float(roce_val):.1f}%)" if pd.notna(roce_val) and float(roce_val) >= 10.0
        else (f"❌ Low ({float(roce_val):.1f}%)" if pd.notna(roce_val) else "N/A")))
    )

    de_status = (
        f"✅ Very Low ({float(de_val):.2f})" if pd.notna(de_val) and float(de_val) <= 0.3
        else (f"✅ Low ({float(de_val):.2f})" if pd.notna(de_val) and float(de_val) <= 0.7
        else (f"⚠️ Moderate ({float(de_val):.2f})" if pd.notna(de_val) and float(de_val) <= 1.0
        else (f"⚠️ Elevated ({float(de_val):.2f})" if pd.notna(de_val) and float(de_val) <= 1.5
        else (f"❌ High ({float(de_val):.2f})" if pd.notna(de_val) else "N/A"))))
    )

    cagr_3_txt = f"{float(cagr_3y):.0f}%" if pd.notna(cagr_3y) else "N/A"
    cagr_5_txt = f"{float(cagr_5y):.0f}%" if pd.notna(cagr_5y) else "N/A"
    growth_status = (
        f"✅ Strong ({best_cagr:.0f}%)" if best_cagr is not None and best_cagr >= 15.0
        else (f"✅ Healthy ({best_cagr:.0f}%)" if best_cagr is not None and best_cagr >= 10.0
        else (f"⚠️ Modest ({best_cagr:.0f}%)" if best_cagr is not None and best_cagr >= 5.0
        else (f"❌ Weak ({best_cagr:.0f}%)" if best_cagr is not None else "Not synced (click Re-sync)")))
    )

    mom_parts = [
        f"FY/TTM {'✓' if fy_ok else '✗'}",
        f"YoY Q {'✓' if yoy_ok else '✗'}",
        f"QoQ Q {'✓' if qoq_ok else '✗'}",
    ]
    mom_status = "✅ All Passing" if mom_pts == 2.5 else ("⚠️ Partial" if mom_pts > 0 else "❌ Weak")

    pe_txt = f"P/E {float(pe_val):.1f}" if pd.notna(pe_val) and float(pe_val) > 0 else "P/E N/A"
    iv_txt = (
        f"Px ₹{float(cur_px):,.1f} vs Screener IV ₹{float(iv_val):,.1f}"
        if pd.notna(cur_px) and pd.notna(iv_val) and float(iv_val) > 0
        else "Screener IV N/A"
    )
    val_status = (
        "✅ Attractive" if val_pts == 1.5
        else ("✅ Reasonable" if val_pts == 1.0 else ("⚠️ Stretched" if val_pts == 0.5 else "❌ Expensive / N/A"))
    )

    rows = [
        {
            "Criterion": "1. Return on Capital (ROCE)",
            "Points": f"{roce_pts:.1f} / 2.0",
            "Status": roce_status,
            "Current": f"ROCE = {float(roce_val):.1f}%" if pd.notna(roce_val) else "N/A",
            "Benchmark": ">= 20% (2.0) | >= 15% (1.5) | >= 10% (1.0)",
        },
        {
            "Criterion": "2. Debt-to-Equity Ratio",
            "Points": f"{de_pts:.1f} / 2.0",
            "Status": de_status,
            "Current": f"D/E = {float(de_val):.2f}" if pd.notna(de_val) else "N/A",
            "Benchmark": "<= 0.3 (2.0) | <= 0.7 (1.5) | <= 1.0 (1.0) | <= 1.5 (0.5)",
        },
        {
            "Criterion": "3. Long-Term Profit Growth (Best 3Y/5Y CAGR)",
            "Points": f"{growth_pts:.1f} / 2.0",
            "Status": growth_status,
            "Current": f"3Y: {cagr_3_txt} | 5Y: {cagr_5_txt}",
            "Benchmark": ">= 15% (2.0) | >= 10% (1.5) | >= 5% (1.0)",
        },
        {
            "Criterion": "4. Recent Earnings Momentum",
            "Points": f"{mom_pts:.1f} / 2.5",
            "Status": mom_status,
            "Current": " | ".join(mom_parts),
            "Benchmark": "FY/TTM (+1.0) + YoY Q (+1.0) + QoQ Q (+0.5)",
        },
        {
            "Criterion": "5. Valuation (P/E or Price vs. IV)",
            "Points": f"{val_pts:.1f} / 1.5",
            "Status": val_status,
            "Current": f"{pe_txt} | {iv_txt}",
            "Benchmark": "PE<=20 or Px<=IV (1.5) | PE<=30 or <=1.15*IV (1.0) | PE<=45 (0.5)",
        },
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        f"Rating Thresholds: >=8.0 Excellent · >=6.0 Good · >=4.5 Fair · <4.5 Weak  |  "
        f"Source: Screener.in ({scope})  |  [Open on Screener.in](https://www.screener.in/company/{symbol}/)"
    )


@st.dialog("Screener.in Fundamental Scorecard", width="large")
def show_fundamental_modal(symbol: str) -> None:
    _render_fundamental_scorecard_body(symbol)


_EVENT_LABELS = {
    "STRICT_ENGULF": "Strict Bullish Engulfing",
    "PARTIAL_ENGULF": "Partial Bullish Engulfing",
    "NEAR_ENGULF": "Near Bullish Engulfing",
    "MORNING_STAR": "Morning Star",
    "NEAR_MORNING_STAR": "Near Morning Star",
    "SHAKEOUT_RECLAIM": "Failed Breakdown Reclaim",
    "SHAKEOUT_REENTRY": "Shakeout Re-entry",
    "SUPPLY_BREAKOUT": "Supply Zone Breakout",
    "BREAKOUT_RETEST": "Breakout Retest",
    "HAMMER_REJECT": "Hammer Rejection",
    "BEARISH_ENGULF": "Bearish Engulfing",
    "SHOOTING_STAR": "Shooting Star",
    "ST_BOUNCE": "SuperTrend Bounce",
    "HM_BEAR_CAUTION": "Momentum Caution (HM)",
    "HM_BEAR_EXIT": "Momentum Bear Cross (HM)",
    "SUPPORT_RETEST + CANDLE": "Support Retest + Reversal",
    "BREAKOUT + BULL_CANDLE": "Supply Breakout + Bullish Candle",
    "SUPPLY_REJECTION": "Supply Zone Rejection",
    "SUPPLY_APPROACH": "Supply Zone Test",
    "FAILED_BREAKOUT": "Failed Breakout",
    "DEMAND_RETEST": "Demand Zone Retest",
    "DEMAND_RECOVERY": "Demand Zone Recovery",
    "SUPPORT_BREAKDOWN": "Support Breakdown",
    "SUPPORT_RECLAIM": "Support Reclaim",
    "OPEN_BELOW_FLOOR": "Open Below Support Floor",
    "CONFLUENCE_BASE": "Confluence Base Breakout",
    "GOLDEN_CROSS_TRIGGER": "EMA Golden Cross Trigger",
    "EMA_GOLDEN_CROSS": "EMA Golden Cross",
    "EMA_50_100_BULL": "50/100-Week EMA Golden Cross",
    "EMA_50_200_BULL": "50/200-Week EMA Golden Cross",
    "EMA_100_200_BULL": "100/200-Week EMA Golden Cross",
    "EMA_50_100_BEAR": "50/100-Week EMA Death Cross",
    "EMA_50_200_BEAR": "50/200-Week EMA Death Cross",
    "EMA_100_200_BEAR": "100/200-Week EMA Death Cross",
}

_ACTION_LABELS = {
    "HOLD": "Hold / Structure Intact",
    "MONITOR": "Monitor",
    "WAIT_FOR_SETUP": "Wait for Setup",
    "EARLY_HM_RADAR": "Early Momentum Watch",
    "REENTRY_RADAR": "Re-Entry Radar",
    "REENTRY_TRIGGERED": "Buy / Re-Entry Triggered",
    "REENTRY_SHAKEOUT": "Shakeout Re-Entry",
    "CAUTION_WATCH": "Caution / Overhead Watch",
    "FOCUS_EXIT_WATCH": "Tighten Stop / Watch",
    "EXIT_OR_PARTIAL_BOOK": "Exit / Book Partial",
    "EXIT_REVIEW": "Review Exit",
    "PARTIAL_TRIM_REVIEW": "Review Partial Trim",
    "SL_BREACHED_EXIT": "Exit (Stop Breached)",
    "TARGET_1_HIT": "Target 1 Hit",
    "TARGET_2_HIT": "Target 2 Hit",
    "TARGET_3_HIT": "Target 3 Hit",
}

_REGIME_LABELS = {
    "Buy/Buy": "Bullish Trend (Buy/Buy)",
    "Buy/Sell": "Early Uptrend (Buy/Sell)",
    "Sell/Buy": "Pullback / Mixed (Sell/Buy)",
    "Sell/Sell": "Downtrend (Sell/Sell)",
}

_DIRECTION_LABELS = {
    "BULLISH": "Bullish",
    "BEARISH": "Bearish",
    "NEUTRAL_WARNING": "Caution",
}

_FREQ_LABELS = {
    "Y": "Yearly",
    "HY": "Half-Yearly",
    "Q": "Quarterly",
    "M": "Monthly",
}


def _format_event_name(raw: object) -> str:
    code = str(raw or "").strip()
    if not code or code == "NONE":
        return "No Primary Pattern"
    if code in _EVENT_LABELS:
        return _EVENT_LABELS[code]
    if code.startswith("REVERSAL_"):
        inner = code[len("REVERSAL_") :]
        return f"Reversal: {_format_event_name(inner)}"
    return code.replace("_", " ").title()


def _format_level_name(raw: object, for_table: bool = False) -> str:
    lvl = str(raw or "").strip()
    if not lvl:
        return "—" if for_table else ""
    if lvl == "CANDLE":
        return "Candlestick" if for_table else ""
    if lvl == "HM_W":
        return "Weekly Momentum (HM)"
    if lvl in {"W_EMA_200_DZ_BASE", "W_EMA_20_DZ_BASE"}:
        return "200-Week EMA + Demand Zone"

    if m := re.fullmatch(r"W_EMA_(\d+)", lvl):
        return f"{m.group(1)}-Week EMA"
    if m := re.fullmatch(r"EMA_(\d+)_(\d+)", lvl):
        return f"{m.group(1)}/{m.group(2)}-Week EMA"
    if lvl in {"ST_7_3", "st_7_line"}:
        return "SuperTrend (7,3)"
    if lvl in {"ST_10_3", "st_10_line"}:
        return "SuperTrend (10,3)"
    if m := re.fullmatch(r"(Y|HY|Q|M)_(.+)", lvl):
        freq_lbl = _FREQ_LABELS[m.group(1)]
        sfx = m.group(2)
        if sfx == "P":
            return f"{freq_lbl} Pivot"
        if sfx.startswith("Fib_"):
            return f"{freq_lbl} Fib {sfx[4:]}"
        if sfx == "CPR_TC":
            return f"{freq_lbl} CPR Top"
        if sfx == "CPR_BC":
            return f"{freq_lbl} CPR Bottom"
        if re.fullmatch(r"S\d+", sfx):
            return f"{freq_lbl} Support {sfx}"
        if re.fullmatch(r"R\d+", sfx):
            return f"{freq_lbl} Resistance {sfx}"
        return f"{freq_lbl} {sfx.replace('_', ' ')}"
    if lvl.startswith("SZ_R"):
        return "Supply Zone (RSI)"
    if lvl.startswith("DZ_R"):
        return "Demand Zone (RSI)"
    return lvl.replace("_", " ")


def _format_level_at_price(text: object) -> str:
    s = str(text or "").strip()
    if not s or s.lower() in {"none", "nan"}:
        return "None"
    if s.lower() == "blue sky":
        return "Blue Sky (No Overhead Barrier)"
    if "@" in s:
        left, right = s.split("@", 1)
        px = right.strip()
        px_fmt = f"₹{px}" if not px.startswith("₹") else px
        return f"{_format_level_name(left.strip())} @ {px_fmt}"
    return _format_level_name(s)


def _format_scenario_text(text: object) -> str:
    s = str(text or "")
    s = re.sub(
        r"\b(?:W_EMA_\d+|ST_(?:7|10)_3|st_(?:7|10)_line|(?:Y|HY|Q|M)_(?:Fib_[SR]\d+|CPR_[TB]C|[PSR]\d+)|(?:SZ|DZ)_R\d+_[0-9-]+)\b",
        lambda m: _format_level_name(m.group(0)),
        s,
    )
    return s


def _format_event_pill_label(ev_type: str, target_id: str) -> str:
    ev_lbl = _format_event_name(ev_type)
    if ev_type.startswith("EMA_") or target_id in {"", "CANDLE", "HM_W", "W_EMA_200_DZ_BASE"}:
        return ev_lbl
    lvl_lbl = _format_level_name(target_id)
    return f"{ev_lbl} ({lvl_lbl})" if lvl_lbl else ev_lbl


def _parse_events_str_pills(events_str: str) -> list[tuple[str, str]]:
    """Parse fallback events_str into [(label, direction)] tuples."""
    if not events_str:
        return []
    pills: list[tuple[str, str]] = []
    for part in events_str.split(","):
        item = part.strip()
        if not item:
            continue
        if "[" in item and item.endswith("]"):
            ev_t, tgt = item[:-1].split("[", 1)
        else:
            ev_t, tgt = item, ""
        ev_t = ev_t.strip()
        if ev_t in {"BEARISH_ENGULF", "SHOOTING_STAR", "FAILED_BREAKOUT", "SUPPLY_REJECTION", "SUPPORT_BREAKDOWN", "OPEN_BELOW_FLOOR", "HM_BEAR_EXIT"} or ev_t.endswith("_BEAR"):
            direction = "BEARISH"
        elif ev_t in {"SUPPLY_APPROACH", "HM_BEAR_CAUTION"}:
            direction = "NEUTRAL_WARNING"
        else:
            direction = "BULLISH"
        pills.append((_format_event_pill_label(ev_t, tgt.strip()), direction))
    return pills


def _fmt_lvl_pct(val: object, close_px: float) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    v = float(val)
    pct = ((v - close_px) / close_px * 100.0) if close_px > 0 else 0.0
    return f"₹{v:,.2f} ({pct:+.1f}%)"


def _build_plain_events_df(events_list: list[Any]) -> pd.DataFrame:
    rows = [
        {
            "Week": str(e.week_start),
            "Signal": _format_event_name(e.event_type),
            "Trigger Level": _format_level_name(e.target_id, for_table=True),
            "Direction": _DIRECTION_LABELS.get(str(e.direction), str(e.direction).title()),
            "Status": "Confirmed" if bool(e.is_confirmed) else "Developing",
        }
        for e in events_list
    ]
    return pd.DataFrame(rows)


def _render_deep_dive_events_section(
    wk_evs: list[Any],
    recent_evs: list[Any],
    meta_events_str: str,
    live_events_str: str,
    recent_limit: int = 15,
) -> None:
    if wk_evs:
        st.subheader(f"Selected Week Signals ({wk_evs[0].week_start})")
        st.dataframe(_build_plain_events_df(wk_evs), use_container_width=True, hide_index=True)

    st.subheader("Recent Signals History")
    if recent_evs:
        st.dataframe(
            _build_plain_events_df(list(reversed(recent_evs[-recent_limit:]))),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No recent signal events detected.")

    with st.expander("Technical / Raw Event Details", expanded=False):
        st.caption(f"**Raw `events_str`:** `{meta_events_str or live_events_str or 'None'}`")
        if meta_events_str and live_events_str and meta_events_str != live_events_str:
            st.caption(f"**Live Bar Events:** `{live_events_str}`")
        if wk_evs:
            st.markdown("##### Selected Week Raw Records")
            st.dataframe(pd.DataFrame([vars(e) for e in wk_evs]), use_container_width=True, hide_index=True)
        if recent_evs:
            st.markdown("##### Recent Raw Records")
            st.dataframe(pd.DataFrame([vars(e) for e in recent_evs[-recent_limit:]]), use_container_width=True, hide_index=True)


def _fmt_cr_compact(val: object) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    v = float(val)
    return f"₹{v:,.1f} Cr" if abs(v) < 100 else f"₹{v:,.0f} Cr"


def _fmt_transition_cell(
    title: str,
    old_label: object,
    old_val: object,
    new_label: object,
    new_val: object,
) -> str:
    if old_val is None or new_val is None or pd.isna(old_val) or pd.isna(new_val):
        return (
            f"<div><div class='fh-g-title'>{html.escape(title)}</div>"
            f"<div class='fh-g-val' style='color:#64748B;'>Not yet synced (click Re-sync)</div></div>"
        )
    o_v = float(old_val)
    n_v = float(new_val)
    o_lbl = str(old_label or "").strip()
    n_lbl = str(new_label or "").strip()
    if o_v != 0:
        pct = (n_v - o_v) / abs(o_v) * 100.0
        pct_txt = f"({pct:+.1f}%)"
    else:
        pct_txt = "(N/A)"
    col = "#7EC4A6" if n_v > o_v else ("#E09B9B" if n_v < o_v else "#9FB0C7")
    o_str = f"{o_lbl} {_fmt_cr_compact(o_v)}".strip()
    n_str = f"{n_lbl} {_fmt_cr_compact(n_v)}".strip()
    return (
        f"<div><div class='fh-g-title'>{html.escape(title)}</div>"
        f"<div class='fh-g-val'>{html.escape(o_str)} → {html.escape(n_str)} "
        f"<span style='color:{col};font-weight:700;'>{html.escape(pct_txt)}</span></div></div>"
    )


def _render_fundamental_health_panel(
    symbol: str,
    close_px: float,
    fund_row: pd.Series | None,
    fund_rating: str,
    last_wk: str,
    in_dialog: bool,
) -> None:
    scope_key = "modal" if in_dialog else "page"
    is_uncached = (fund_row is None) or (fund_rating == "Unrated")

    if is_uncached:
        hdr_col, btn_col = st.columns([3.8, 1.7], vertical_alignment="center")
        hdr_col.markdown("#### Fundamental Health — Unrated")
        if btn_col.button(
            f"Sync Fundamentals ({symbol})",
            type="primary",
            use_container_width=True,
            key=f"sync_fund_{scope_key}_{symbol}_{last_wk}",
        ):
            _sync_single_symbol_fundamentals(symbol)
        st.markdown(
            "<div class='fh-panel' style='color:#9FB0C7;font-size:13px;'>"
            "Not yet cached from Screener.in. Click <strong>Sync Fundamentals</strong> above to load "
            "Intrinsic Value, Capital Returns, Sales &amp; Profit Growth, and the 10-point score."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    scored = _score_fund_row(fund_row)
    score = scored["fund_score"]
    rating = scored["fund_rating"]

    if not in_dialog:
        hdr_col, resync_col, sc_col = st.columns([3.5, 0.85, 1.25], vertical_alignment="center")
        hdr_col.markdown(f"#### Fundamental Health — {rating} ({score:.1f} / 10)")
        if resync_col.button("Re-sync", use_container_width=True, key=f"resync_fund_{scope_key}_{symbol}_{last_wk}"):
            _sync_single_symbol_fundamentals(symbol)
        if sc_col.button("View Full Scorecard", use_container_width=True, key=f"sc_btn_{symbol}_{last_wk}"):
            show_fundamental_modal(symbol)
    else:
        hdr_col, resync_col, sc_col = st.columns([3.6, 0.85, 1.15], vertical_alignment="center")
        hdr_col.markdown(f"#### Fundamental Health — {rating} ({score:.1f} / 10)")
        if resync_col.button("Re-sync", use_container_width=True, key=f"resync_fund_{scope_key}_{symbol}_{last_wk}"):
            _sync_single_symbol_fundamentals(symbol)
        sc_col.caption("Full scorecard below ↓")

    # Card 1: Intrinsic Value
    iv_raw = fund_row.get("intrinsic_value")
    if pd.notna(iv_raw) and float(iv_raw) > 0:
        iv_v = float(iv_raw)
        iv_val_str = f"₹{iv_v:,.0f}"
        if close_px > 0:
            up_pct = (iv_v - close_px) / close_px * 100.0
            if close_px <= iv_v:
                iv_sub = f"+{up_pct:.1f}% upside vs ₹{close_px:,.2f}"
                iv_col = "#7EC4A6"
            elif close_px <= iv_v * 1.15:
                iv_sub = f"{up_pct:.1f}% vs ₹{close_px:,.2f} (near IV)"
                iv_col = "#D4B270"
            else:
                iv_sub = f"{up_pct:.1f}% downside vs ₹{close_px:,.2f}"
                iv_col = "#E09B9B"
        else:
            iv_sub, iv_col = "Screener Graham IV", "#9FB0C7"
    else:
        iv_val_str, iv_sub, iv_col = "N/A", "Insufficient EPS/Book data", "#9FB0C7"

    # Card 2: Valuation
    pe_raw = fund_row.get("stock_pe")
    mcap_raw = fund_row.get("mcap_cr")
    pe_str = f"P/E {float(pe_raw):.1f}" if pd.notna(pe_raw) and float(pe_raw) > 0 else "P/E N/A"
    mcap_str = f"MCap ₹{float(mcap_raw):,.0f} Cr" if pd.notna(mcap_raw) else "MCap N/A"

    # Card 3: Capital Returns
    roce_raw = fund_row.get("roce_pct")
    roe_raw = fund_row.get("roe_pct")
    roce_str = f"ROCE {float(roce_raw):.1f}%" if pd.notna(roce_raw) else "ROCE N/A"
    roe_str = f"ROE {float(roe_raw):.1f}%" if pd.notna(roe_raw) else "ROE N/A"

    # Card 4: Balance Sheet
    de_raw = fund_row.get("debt_to_equity")
    if pd.notna(de_raw):
        de_v = float(de_raw)
        de_str = f"D/E {de_v:.2f}"
        if de_v <= 0.7:
            de_sub, de_col = "Low Debt", "#7EC4A6"
        elif de_v <= 1.5:
            de_sub, de_col = "Moderate", "#D4B270"
        else:
            de_sub, de_col = "High Leverage", "#E09B9B"
    else:
        de_str, de_sub, de_col = "D/E N/A", "Unavailable", "#9FB0C7"

    # Row 2: Growth & Momentum cells
    lq_lbl = fund_row.get("latest_q_label", "")
    pq_lbl = fund_row.get("prev_q_label", "")
    yq_lbl = fund_row.get("yoy_q_label", "")
    cfy_lbl = fund_row.get("curr_fy_label", "")
    pfy_lbl = fund_row.get("prev_fy_label", "")

    c_qoq_sales = _fmt_transition_cell(
        "Quarterly Sales (QoQ)", pq_lbl, fund_row.get("prev_q_sales"), lq_lbl, fund_row.get("latest_q_sales")
    )
    c_yoy_sales = _fmt_transition_cell(
        "Quarterly Sales (YoY)", yq_lbl, fund_row.get("yoy_q_sales"), lq_lbl, fund_row.get("latest_q_sales")
    )
    c_qoq_np = _fmt_transition_cell(
        "Quarterly Profit (QoQ)", pq_lbl, fund_row.get("prev_q_np"), lq_lbl, fund_row.get("latest_q_np")
    )
    c_yoy_np = _fmt_transition_cell(
        "Quarterly Profit (YoY)", yq_lbl, fund_row.get("yoy_q_np"), lq_lbl, fund_row.get("latest_q_np")
    )
    c_fy_np = _fmt_transition_cell(
        "Annual / TTM Profit", pfy_lbl, fund_row.get("prev_fy_np"), cfy_lbl, fund_row.get("curr_fy_np")
    )

    cagr3 = fund_row.get("profit_cagr_3y")
    cagr5 = fund_row.get("profit_cagr_5y")
    best_cagr = scored["best_profit_cagr"]
    c3_txt = f"{float(cagr3):.0f}%" if pd.notna(cagr3) else "N/A"
    c5_txt = f"{float(cagr5):.0f}%" if pd.notna(cagr5) else "N/A"
    cagr_col = (
        "#7EC4A6"
        if (best_cagr is not None and best_cagr >= 15.0)
        else ("#D4B270" if (best_cagr is not None and best_cagr >= 5.0) else ("#E09B9B" if best_cagr is not None else "#9FB0C7"))
    )
    c_cagr = (
        f"<div><div class='fh-g-title'>Long-Term Profit CAGR</div>"
        f"<div class='fh-g-val' style='color:{cagr_col};font-weight:600;'>"
        f"3Y: {html.escape(c3_txt)} &nbsp;·&nbsp; 5Y: {html.escape(c5_txt)}</div></div>"
    )

    # Row 3: Why score/10 pills
    pill_specs = [
        ("ROCE", scored["pts_roce"], 2.0),
        ("D/E", scored["pts_de"], 2.0),
        ("Profit CAGR", scored["pts_growth"], 2.0),
        ("Momentum", scored["pts_momentum"], 2.5),
        ("Valuation", scored["pts_valuation"], 1.5),
    ]
    why_pills = []
    for name, earned, max_pts in pill_specs:
        ratio = earned / max_pts if max_pts > 0 else 0.0
        cls = "dd-pill-bull" if ratio >= 0.75 else ("dd-pill-warn" if earned > 0 else "dd-pill-bear")
        why_pills.append(f"<span class='dd-pill {cls}'>{html.escape(name)} {earned:.1f}/{max_pts:.1f}</span>")

    panel_html = f"""
    <div class="fh-panel">
      <div class="fh-metrics-grid">
        <div class="fh-mcard">
          <div class="dd-card-label">Intrinsic Value</div>
          <div class="dd-card-val">{html.escape(iv_val_str)}</div>
          <div class="dd-card-sub" style="color:{iv_col};">{html.escape(iv_sub)}</div>
        </div>
        <div class="fh-mcard">
          <div class="dd-card-label">Valuation</div>
          <div class="dd-card-val">{html.escape(pe_str)}</div>
          <div class="dd-card-sub">{html.escape(mcap_str)}</div>
        </div>
        <div class="fh-mcard">
          <div class="dd-card-label">Capital Returns</div>
          <div class="dd-card-val">{html.escape(roce_str)}</div>
          <div class="dd-card-sub">{html.escape(roe_str)}</div>
        </div>
        <div class="fh-mcard">
          <div class="dd-card-label">Balance Sheet</div>
          <div class="dd-card-val">{html.escape(de_str)}</div>
          <div class="dd-card-sub" style="color:{de_col};">{html.escape(de_sub)}</div>
        </div>
      </div>
      <div class="fh-growth-grid">
        {c_qoq_sales}
        {c_yoy_sales}
        {c_qoq_np}
        {c_yoy_np}
        {c_fy_np}
        {c_cagr}
      </div>
      <div class="fh-why-row">
        <strong>Why {score:.1f} / 10:</strong>
        {''.join(why_pills)}
      </div>
    </div>
    """
    st.markdown(panel_html, unsafe_allow_html=True)


def render_weekly_chart(
    isin: str,
    symbol: str,
    height: int = 540,
    target_week: str | None = None,
    in_dialog: bool = False,
    row_meta: pd.Series | None = None,
) -> tuple[list[Any], list[Any], str, str]:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    daily = pd.read_parquet(DAILY_DIR / f"{isin}.parquet")
    struct = build_market_structure(daily, price_mode="split_only")
    _, snaps = build_zone_history(struct)
    events = detect_events(struct, snaps, params)

    wk_strs = pd.to_datetime(struct["week_start"]).dt.date.astype(str).tolist()
    if target_week and target_week in wk_strs:
        bar_idx = wk_strs.index(target_week)
    else:
        bar_idx = len(struct) - 1

    struct_view = struct.iloc[: bar_idx + 1]
    last = struct_view.iloc[-1]
    snaps_bar = snaps[bar_idx]
    last_wk = str(pd.Timestamp(last["week_start"]).date())
    wk_evs = [e for e in events if e.week_start == last_wk]
    brief = evaluate_position_and_brief(HoldingProfile(isin, symbol, "TACTICAL", True), last, snaps_bar, wk_evs)

    live_events_str = ", ".join(f"{e.event_type}[{e.target_id}]" for e in wk_evs)
    meta_events_str = str(row_meta.get("events_str") or "") if row_meta is not None else ""

    close_px = float(brief["close"])
    setup_raw = str(row_meta.get("setup_label") or "NONE") if row_meta is not None else "NONE"
    setup_plain = _format_event_name(setup_raw)
    score_val = (
        float(row_meta["priority_score"])
        if (row_meta is not None and pd.notna(row_meta.get("priority_score")))
        else None
    )
    rr_num = (
        float(row_meta["indicative_rr"])
        if (row_meta is not None and pd.notna(row_meta.get("indicative_rr")))
        else (float(brief["indicative_rr"]) if pd.notna(brief.get("indicative_rr")) else None)
    )
    rr_display = f"{rr_num:.1f}x" if rr_num is not None else "N/A"
    rr_color = (
        "#7EC4A6"
        if (rr_num is not None and rr_num >= 1.5)
        else ("#D4B270" if (rr_num is not None and rr_num >= 0.8) else ("#E09B9B" if rr_num is not None else "#9FB0C7"))
    )

    fund_df = load_fundamentals_df()
    fund_match = fund_df[fund_df["symbol"] == symbol] if not fund_df.empty else pd.DataFrame()
    fund_row = fund_match.iloc[0] if not fund_match.empty else None
    if fund_row is not None:
        fund_scored = _score_fund_row(fund_row)
        fund_rating = fund_scored["fund_rating"]
        fund_score_txt = f"{fund_scored['fund_score']:.1f} / 10"
    else:
        fund_rating = "Unrated"
        fund_score_txt = "Not yet synced"
    fund_color_map = {
        "Excellent": "#7EC4A6",
        "Good": "#82B8D9",
        "Fair": "#D4B270",
        "Weak": "#E09B9B",
    }
    fund_color = fund_color_map.get(fund_rating, "#9FB0C7")

    raw_action = str(brief.get("action") or "MONITOR")
    verdict_txt = _ACTION_LABELS.get(raw_action, raw_action.replace("_", " ").title())
    if score_val is not None and score_val >= 73.0 and raw_action in {"HOLD", "MONITOR", "WAIT_FOR_SETUP"}:
        verdict_txt = "Primary Setup"
    trend_txt = _REGIME_LABELS.get(str(brief["st_regime"]), str(brief["st_regime"]))
    score_display = f"{score_val:.1f} / 100" if score_val is not None else "N/A"
    status_txt = f"{'Confirmed Close' if brief['is_confirmed'] else 'Developing Mid-Week'} · {last_wk}"

    # Row 1: Top 5 KPI cards
    st.markdown(
        f"""
        <div class="dd-kpi-grid">
          <div class="dd-card">
            <div class="dd-card-label">Verdict &amp; Trend</div>
            <div class="dd-card-val">{html.escape(verdict_txt)}</div>
            <div class="dd-card-sub">{html.escape(trend_txt)}</div>
          </div>
          <div class="dd-card">
            <div class="dd-card-label">Setup Score</div>
            <div class="dd-card-val">{html.escape(score_display)}</div>
            <div class="dd-card-sub">{html.escape(setup_plain)}</div>
          </div>
          <div class="dd-card">
            <div class="dd-card-label">Fundamental Rating</div>
            <div class="dd-card-val" style="color:{fund_color};">{html.escape(fund_rating)}</div>
            <div class="dd-card-sub">{html.escape(fund_score_txt)}</div>
          </div>
          <div class="dd-card">
            <div class="dd-card-label">Head / Floor R:R</div>
            <div class="dd-card-val" style="color:{rr_color};">{html.escape(rr_display)}</div>
            <div class="dd-card-sub">Reward vs. Support Risk</div>
          </div>
          <div class="dd-card">
            <div class="dd-card-label">Close Price</div>
            <div class="dd-card-val">₹{close_px:,.2f}</div>
            <div class="dd-card-sub">{html.escape(status_txt)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 2: Action Plan & Levels Summary Strip
    obs_raw = row_meta.get("obstacle_above") if (row_meta is not None and pd.notna(row_meta.get("obstacle_above"))) else brief["obstacle_above"]
    flr_raw = row_meta.get("floor_below") if (row_meta is not None and pd.notna(row_meta.get("floor_below"))) else brief["floor_below_1"]
    obs_plain = _format_level_at_price(obs_raw)
    flr_plain = _format_level_at_price(flr_raw)
    bull_plain = _format_scenario_text(brief["bullish_scenario"])
    bear_plain = _format_scenario_text(brief["bearish_scenario"])

    sl_str = _fmt_lvl_pct(brief.get("stop_loss"), close_px)
    t1_str = _fmt_lvl_pct(brief.get("target_1"), close_px)
    t2_str = _fmt_lvl_pct(brief.get("target_2"), close_px)
    t3_str = _fmt_lvl_pct(brief.get("target_3"), close_px)

    st.markdown(
        f"""
        <div class="dd-plan-box">
          <div style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 18px;">
            <div><strong>Entry / Bull Trigger:</strong> {html.escape(bull_plain)}</div>
            <div><strong>Bear Invalidation:</strong> {html.escape(bear_plain)}</div>
            <div><strong>Stop Loss:</strong> {html.escape(sl_str)}</div>
            <div><strong>Targets:</strong> T1 {html.escape(t1_str)} &nbsp;·&nbsp; T2 {html.escape(t2_str)} &nbsp;·&nbsp; T3 {html.escape(t3_str)}</div>
            <div><strong>Nearest Resistance:</strong> {html.escape(obs_plain)}</div>
            <div><strong>Nearest Support:</strong> {html.escape(flr_plain)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 3: Why It Qualified (plain-English pills)
    st.markdown("**Why It Qualified**")
    if wk_evs:
        seen_pills: dict[str, str] = {}
        for e in wk_evs:
            lbl = _format_event_pill_label(e.event_type, e.target_id)
            if lbl not in seen_pills:
                seen_pills[lbl] = str(e.direction)
        pill_items = list(seen_pills.items())
    else:
        pill_items = _parse_events_str_pills(meta_events_str)

    if pill_items:
        pills_html = []
        for lbl, direction in pill_items:
            cls = (
                "dd-pill-bull"
                if direction == "BULLISH"
                else ("dd-pill-bear" if direction == "BEARISH" else "dd-pill-warn")
            )
            pills_html.append(f"<span class='dd-pill {cls}'>{html.escape(lbl)}</span>")
        st.markdown(f"<div class='dd-pill-wrap'>{''.join(pills_html)}</div>", unsafe_allow_html=True)
    else:
        st.caption("No active trigger signals detected on this weekly bar.")

    # Row 4: Full-Width Fundamental Health Panel
    _render_fundamental_health_panel(
        symbol=symbol,
        close_px=close_px,
        fund_row=fund_row,
        fund_rating=fund_rating,
        last_wk=last_wk,
        in_dialog=in_dialog,
    )

    # Row 5: Weekly Structure Chart
    plot_df = struct_view.tail(120).copy()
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
    fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["st_7_line"], name="SuperTrend (7,3)", line=dict(color="green", width=1.5)))
    fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["st_10_line"], name="SuperTrend (10,3)", line=dict(color="darkgreen", width=1.5, dash="dot")))
    if "W_EMA_200" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df["week_start"], y=plot_df["W_EMA_200"], name="200-Week EMA", line=dict(color="blue", width=1.5)))

    for z in snaps_bar:
        if z.state in ("ACTIVE", "BROKEN_CANDIDATE_FLIP", "CONFIRMED_FLIPPED"):
            fill_col = "rgba(0, 180, 120, 0.15)" if "DEMAND" in z.current_role else "rgba(30, 120, 240, 0.15)"
            fig.add_hrect(y0=z.zone_low, y1=z.zone_high, fillcolor=fill_col, line_width=0)

    fig.update_layout(height=height, xaxis_rangeslider_visible=False, title=f"{symbol} — Weekly Structure & Zones ({last_wk})")
    st.plotly_chart(fig, use_container_width=True)

    if in_dialog:
        with st.expander(f"Full Screener.in Scorecard — {symbol}", expanded=False):
            _render_fundamental_scorecard_body(symbol)

    filtered_evs = [e for e in events if e.week_start <= last_wk]
    return wk_evs, filtered_evs, meta_events_str, live_events_str


@st.dialog("Stock Deep-Dive & Scenario Brief", width="large")
def show_deep_dive_modal(
    isin: str,
    symbol: str,
    row_meta: pd.Series | None = None,
    target_week: str | None = None,
) -> None:
    wk_param = f"&week={quote(target_week)}" if target_week else ""
    st.caption(f"[Open {symbol} Full Deep-Dive in New Tab ↗](?view=deep_dive&symbol={quote(symbol)}{wk_param})")
    wk_evs, all_evs, meta_str, live_str = render_weekly_chart(
        isin,
        symbol,
        height=440,
        target_week=target_week,
        in_dialog=True,
        row_meta=row_meta,
    )
    _render_deep_dive_events_section(wk_evs, all_evs, meta_str, live_str, recent_limit=10)


def _attach_fundamentals(df: pd.DataFrame, fund_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if fund_df.empty:
        out["fund_rating"] = "—"
        return out
    rating_map = fund_df.set_index("symbol")["fund_rating"].to_dict()
    out["fund_rating"] = out["symbol"].map(rating_map).fillna("—")
    return out


def _build_combined_csv_df(prio: pd.DataFrame, watch: pd.DataFrame) -> pd.DataFrame:
    """Combine Primary and Secondary setup tables with a leading List_Type column."""
    prio_df = prio.copy()
    prio_df.insert(0, "List_Type", "Primary")
    watch_df = watch.copy()
    watch_df.insert(0, "List_Type", "Secondary")
    parts = [part for part in (prio_df, watch_df) if not part.empty]
    return pd.concat(parts, ignore_index=True) if parts else prio_df.iloc[0:0]


def _score_color(score: float) -> str:
    if score >= 80.0:
        return "#5E9E84"  # Muted Sage Green
    if score >= 70.0:
        return "#C29B52"  # Muted Warm Ochre
    return "#9E7B7B"      # Soft Muted Dusty Rose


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


_SORT_OPTIONS = [
    "Pattern Score",
    "Symbol (Alphabetical)",
    "Pattern Setup",
    "Screener Rating",
    "Close (₹)",
    "Head/Floor",
    "T/O (Cr)",
    "Deliv %",
    "RSI (14)",
]
_TEXT_SORT_OPTIONS = {"Symbol (Alphabetical)", "Pattern Setup"}
_FUND_RANK = {"Excellent": 4.0, "Good": 3.0, "Fair": 2.0, "Weak": 1.0}


def _render_sort_controls(prefix: str, sort_col: Any, dir_col: Any) -> tuple[str, bool]:
    """Render Sort by and Order controls and return (sort_by, ascending)."""
    by_key = f"{prefix}_sort_by"
    dir_key = f"{prefix}_sort_dir"

    sort_by = sort_col.selectbox("Sort by", _SORT_OPTIONS, key=by_key)
    if sort_by in _TEXT_SORT_OPTIONS:
        dir_opts = ["A → Z (Asc)", "Z → A (Desc)"]
        default_dir = "A → Z (Asc)"
    else:
        dir_opts = ["High → Low (Desc)", "Low → High (Asc)"]
        default_dir = "High → Low (Desc)"

    if st.session_state.get(dir_key) not in dir_opts:
        st.session_state[dir_key] = default_dir

    sort_dir = dir_col.selectbox("Order", dir_opts, key=dir_key)
    ascending = sort_dir in {"A → Z (Asc)", "Low → High (Asc)"}
    return sort_by, ascending


def _sort_setup_df(df: pd.DataFrame, sort_by: str, ascending: bool) -> pd.DataFrame:
    """Sort setup DataFrame on raw numeric/rank/text columns with missing values last."""
    if df.empty:
        return df

    work = df.copy()
    if sort_by == "Symbol (Alphabetical)":
        work["_sort_key"] = work["symbol"].astype(str).str.strip().str.upper().replace({"": None, "NAN": None})
    elif sort_by == "Pattern Setup":
        work["_sort_key"] = (
            work["setup_label"].astype(str).str.strip().str.upper().replace({"": None, "NAN": None, "NONE": None})
        )
    elif sort_by == "Screener Rating":
        work["_sort_key"] = work["fund_rating"].map(_FUND_RANK)
    else:
        col_map = {
            "Pattern Score": "priority_score",
            "Close (₹)": "close",
            "Head/Floor": "indicative_rr",
            "T/O (Cr)": "median_turnover_cr",
            "Deliv %": "median_delivery_pct",
            "RSI (14)": "rsi_14",
        }
        target_col = col_map.get(sort_by, "priority_score")
        work["_sort_key"] = pd.to_numeric(work[target_col], errors="coerce") if target_col in work.columns else float("nan")

    work = work.sort_values(
        by=["_sort_key", "priority_score", "median_turnover_cr"],
        ascending=[ascending, False, False],
        na_position="last",
        kind="mergesort",
    )
    return work.drop(columns=["_sort_key"])


def _render_setup_section(
    title: str,
    df: pd.DataFrame,
    sort_prefix: str,
    widget_prefix: str,
    cur_wk: str,
    cached_syms: set[str],
    sync_label_name: str,
    sync_batch_limit: int,
    empty_message: str,
    display_limit: int | None = None,
) -> None:
    st.subheader(f"{title} ({len(df)})")
    if df.empty:
        st.info(empty_message)
        return

    s_col, d_col, pick_col, chart_col, modal_col, sync_col = st.columns(
        [1.45, 1.35, 1.35, 0.75, 0.9, 1.1],
        vertical_alignment="bottom",
    )
    sort_by, ascending = _render_sort_controls(sort_prefix, s_col, d_col)
    sorted_df = _sort_setup_df(df, sort_by, ascending)
    view_df = sorted_df.head(display_limit) if display_limit is not None else sorted_df

    syms = view_df["symbol"].tolist()
    picked_sym = pick_col.selectbox(
        "Stock",
        syms,
        key=f"{widget_prefix}_pick_{cur_wk}",
    )
    if chart_col.button("Chart", use_container_width=True, key=f"{widget_prefix}_chart_{cur_wk}"):
        picked_row = view_df[view_df["symbol"] == picked_sym].iloc[0]
        show_deep_dive_modal(
            str(picked_row["isin"]),
            picked_sym,
            row_meta=picked_row,
            target_week=cur_wk,
        )
    if modal_col.button("Scorecard", use_container_width=True, key=f"{widget_prefix}_modal_{cur_wk}"):
        show_fundamental_modal(picked_sym)
    missing = [s for s in syms if s not in cached_syms]
    sync_lbl = f"Sync {sync_label_name} ({len(missing)})" if missing else f"Re-Sync {sync_label_name}"
    if sync_col.button(sync_lbl, use_container_width=True, key=f"{widget_prefix}_sync_{cur_wk}"):
        batch = missing[:sync_batch_limit] if missing else syms[:sync_batch_limit]
        with st.spinner(f"Fetching Screener.in ratings for {len(batch)} {sync_label_name} stocks..."):
            refresh_fundamentals_cache(batch, ttl_days=7, max_new_fetches=sync_batch_limit, pause_sec=0.8)
        st.cache_data.clear()
        st.rerun()

    _render_wrapped_table(view_df, cur_wk=cur_wk)


def _render_wrapped_table(df: pd.DataFrame, cur_wk: str = "") -> None:
    rows_html: list[str] = []
    for _, r in df.iterrows():
        raw_sym = str(r["symbol"])
        sym = html.escape(raw_sym)
        row_wk = str(r.get("week_start") or cur_wk or "").strip()
        href = f"?view=deep_dive&symbol={quote(raw_sym)}" + (f"&week={quote(row_wk)}" if row_wk else "")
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
            f"<td><span class='sym-cell'><a class='sym-link' href='{html.escape(href)}' target='_blank' rel='noopener noreferrer'>{sym}</a></span><span class='tier-sub'>{tier}</span></td>"
            f"<td><span class='setup-pill'>{setup}</span></td>"
            f"<td><div class='score-wrap'><div class='score-track'><div class='score-fill' style='width:{min(100, sc):.0f}%;background:{bar_col};'></div></div><span class='score-num' style='color:{bar_col};'>{sc:.1f}</span></div></td>"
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


def _evaluate_holdings_live(holdings_df: pd.DataFrame) -> pd.DataFrame:
    if holdings_df.empty:
        return pd.DataFrame()
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    tol = params["tolerances_atr_multiples"]

    rows = []
    for _, hrow in holdings_df.iterrows():
        isin = str(hrow["isin"])
        sym = str(hrow["symbol"])
        fp = DAILY_DIR / f"{isin}.parquet"
        if not fp.exists():
            continue
        daily = pd.read_parquet(fp)
        struct = build_market_structure(
            daily,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        if struct.empty:
            continue
        rz_cfg = params["indicators"]["rsi_zones"]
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
        last = struct.iloc[-1]
        last_wk = str(pd.Timestamp(last["week_start"]).date())
        wk_evs = [e for e in events if e.week_start == last_wk]

        hp = HoldingProfile(
            isin=isin,
            symbol=sym,
            mode=str(hrow.get("mode") or "TACTICAL"),
            in_position=bool(hrow.get("in_position", False)),
            entry_price=hrow.get("entry_price") if pd.notna(hrow.get("entry_price")) else None,
            stop_loss=hrow.get("stop_loss") if pd.notna(hrow.get("stop_loss")) else None,
            target_1=hrow.get("target_1") if pd.notna(hrow.get("target_1")) else None,
            target_2=hrow.get("target_2") if pd.notna(hrow.get("target_2")) else None,
            target_3=hrow.get("target_3") if pd.notna(hrow.get("target_3")) else None,
            status=str(hrow.get("status") or ("ACTIVE" if hrow.get("in_position") else "EXITED_WATCH")),
            exit_date=str(hrow.get("exit_date")) if pd.notna(hrow.get("exit_date")) else None,
            exit_price=float(hrow.get("exit_price")) if pd.notna(hrow.get("exit_price")) else None,
        )
        br = evaluate_position_and_brief(hp, last, snaps[-1], wk_evs, merge_band_atr=tol["sr_cluster_merge_band"])
        br["notes"] = str(hrow.get("notes") or "")
        br["exit_date"] = hp.exit_date or ""
        br["exit_price"] = hp.exit_price
        rows.append(br)
    return pd.DataFrame(rows)


def _render_portfolio_critical_updates(alerts_df: pd.DataFrame) -> None:
    if not st.session_state.get("authenticated"):
        return
    has_crit = not alerts_df.empty and "is_critical" in alerts_df.columns
    crit = alerts_df[alerts_df["is_critical"].fillna(False).astype(bool)].copy() if has_crit else pd.DataFrame()

    if not crit.empty:
        with st.expander(f"Portfolio Critical Updates ({len(crit)} actionable)", expanded=True):
            disp_cols = [
                c
                for c in [
                    "symbol",
                    "severity",
                    "alert_type",
                    "close",
                    "weekly_regime",
                    "suggested_sl",
                    "target_1",
                    "corporate_actions",
                    "summary",
                ]
                if c in crit.columns
            ]
            st.dataframe(crit[disp_cols], use_container_width=True, hide_index=True)
    elif not alerts_df.empty:
        st.success(
            f"Portfolio Critical Updates: All {len(alerts_df)} held symbols are structurally intact (0 critical alerts)."
        )


def _save_and_sync_portfolio(df: pd.DataFrame, gh_token: str, prefix: str) -> None:
    save_portfolio(df)
    ok, sync_msg = upload_portfolio_to_release(gh_token, PORTFOLIO_FILE)
    st.session_state["portfolio_flash"] = (
        "success" if ok else "error",
        f"{prefix} {sync_msg}" if ok else f"{prefix} Local copy saved, but Release sync failed: {sync_msg}",
    )


def _render_my_portfolio_page(scan_df: pd.DataFrame, alerts_df: pd.DataFrame) -> None:
    if not _require_admin_auth("My Portfolio"):
        return

    st.subheader("My Portfolio — Multi-Broker Holdings & Release Sync")
    if flash := st.session_state.pop("portfolio_flash", None):
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "error":
            st.error(msg)
        else:
            st.warning(msg)

    portfolio_df = load_portfolio()
    gh_token = _get_secret("GITHUB_TOKEN").strip()
    if not gh_token:
        st.error(
            "GITHUB_TOKEN is missing from Streamlit secrets. Saving changes will only persist locally in this session and will NOT sync to GitHub Release state-v1."
        )

    latest_px = (
        scan_df.drop_duplicates(subset=["symbol"]).set_index("symbol")["close"].to_dict()
        if not scan_df.empty
        else {}
    )

    if not portfolio_df.empty:
        view_df = portfolio_df.copy()
        view_df["ltp"] = view_df["symbol"].map(latest_px)
        invested = float((view_df["qty"] * view_df["avg_price"]).sum())
        priced = view_df[view_df["ltp"].notna()]
        cur_val = float((priced["qty"] * priced["ltp"]).sum())
        cost_priced = float((priced["qty"] * priced["avg_price"]).sum())
        pnl = cur_val - cost_priced
        pnl_pct = (pnl / cost_priced * 100.0) if cost_priced > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Brokers / Portfolios", int(view_df["broker"].nunique()))
        m2.metric("Unique Symbols", int(view_df["symbol"].nunique()))
        m3.metric("Total Invested", f"₹{invested:,.0f}")
        m4.metric("Unrealized P&L (Priced)", f"₹{pnl:,.0f}", f"{pnl_pct:+.1f}%")

    with st.expander("Import Holdings from Broker CSV (Zerodha Kite / Console / Shoonya)", expanded=portfolio_df.empty):
        existing_brokers = sorted(portfolio_df["broker"].dropna().unique().tolist()) if not portfolio_df.empty else []
        broker_choices = list(dict.fromkeys(DEFAULT_BROKERS + existing_brokers)) + ["Custom..."]
        b_col1, b_col2 = st.columns([1.4, 2.0])
        picked_broker = b_col1.selectbox("Portfolio / Broker", broker_choices, key="port_broker_pick")
        if picked_broker == "Custom...":
            target_broker = b_col1.text_input("Custom Broker / Portfolio Name", value="MyBroker", key="port_broker_custom").strip() or "Custom"
        else:
            target_broker = picked_broker

        import_mode_lbl = b_col2.radio(
            "Import Mode",
            [
                "Replace snapshot for selected broker only",
                "Merge / Append",
            ],
            horizontal=True,
            key="port_import_mode",
        )
        import_mode = "replace_broker" if import_mode_lbl.startswith("Replace") else "merge_append"

        uploaded = st.file_uploader("Upload Holdings CSV", type=["csv"], key="port_csv_uploader")
        if uploaded is not None:
            try:
                parsed_df, col_map = parse_broker_csv(uploaded.getvalue(), broker=target_broker)
                st.caption(
                    f"Mapped columns — Symbol: `{col_map['symbol']}`, Qty: `{col_map['qty']}`, "
                    f"Avg Price: `{col_map['avg_price']}`, Notes: `{col_map['notes']}`"
                )
                st.dataframe(parsed_df[["broker", "symbol", "qty", "avg_price", "notes"]], use_container_width=True, hide_index=True)
                if st.button("Import & Save to Release", type="primary", key="port_import_commit"):
                    updated = apply_portfolio_import(portfolio_df, parsed_df, broker=target_broker, mode=import_mode)
                    _save_and_sync_portfolio(
                        updated,
                        gh_token,
                        f"Imported {len(parsed_df)} holdings into '{target_broker}'.",
                    )
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.markdown("#### Holdings Editor (Add / Edit / Delete)")
    editor_base = portfolio_df if not portfolio_df.empty else pd.DataFrame(columns=PORTFOLIO_COLUMNS)
    edited_df = st.data_editor(
        editor_base,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "broker": st.column_config.TextColumn("Broker / Portfolio", default="Zerodha"),
            "symbol": st.column_config.TextColumn("NSE Symbol"),
            "qty": st.column_config.NumberColumn("Qty", min_value=0.0, step=1.0, format="%.2f"),
            "avg_price": st.column_config.NumberColumn("Avg Price (₹)", min_value=0.0, step=0.5, format="₹%.2f"),
            "notes": st.column_config.TextColumn("Notes"),
            "updated_at": st.column_config.TextColumn("Updated At", disabled=True),
        },
        key="my_portfolio_editor",
    )

    s1, s2, _ = st.columns([1.6, 1.4, 2.0])
    if s1.button("Save Holdings & Sync to Release", type="primary", use_container_width=True, key="port_save_btn"):
        if "symbol" in edited_df.columns:
            edited_df = edited_df.copy()
            edited_df["symbol"] = edited_df["symbol"].map(normalize_nse_symbol)
        _save_and_sync_portfolio(edited_df, gh_token, "Saved portfolio holdings.")
        st.rerun()

    if s2.button("Reload from Release", use_container_width=True, key="port_reload_btn"):
        if not gh_token:
            st.session_state["portfolio_flash"] = (
                "error",
                "GITHUB_TOKEN is missing; cannot reload portfolio_holdings.json from GitHub Release state-v1.",
            )
        else:
            pulled = download_portfolio_from_release(gh_token, PORTFOLIO_FILE)
            st.session_state["portfolio_flash"] = (
                "success" if pulled else "warning",
                "Reloaded portfolio_holdings.json from Release." if pulled else "No remote portfolio_holdings.json found on Release.",
            )
        st.rerun()

    st.divider()
    st.markdown("#### Structure & Corporate Action Monitor")
    c_chk, c_btn = st.columns([2.2, 1.4])
    inc_daily = c_chk.checkbox("Include Daily Chart Structure in Live Check", value=False, key="port_live_daily")
    if c_btn.button("Run Live Portfolio Health Check", use_container_width=True, key="port_live_eval_btn"):
        if portfolio_df.empty:
            st.info("Add holdings above before running a health check.")
        else:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                params = yaml.safe_load(f)
            with st.spinner("Evaluating weekly structure and yfinance corporate actions..."):
                live_alerts = evaluate_portfolio_holdings(
                    portfolio_df,
                    params,
                    scan_df=scan_df,
                    include_daily=inc_daily,
                    include_corp_actions=True,
                )
            st.session_state["live_portfolio_alerts"] = live_alerts

    display_alerts = st.session_state.get("live_portfolio_alerts", alerts_df)
    if display_alerts is not None and not display_alerts.empty:
        st.dataframe(display_alerts, use_container_width=True, hide_index=True)
    else:
        st.caption("No evaluated portfolio alerts stored yet. Run a live check above or wait for the next daily EOD scan.")


def main() -> None:
    st.title("NSE Weekly Structure, Zone-Event & Position Engine")
    pages = [
        "1. Daily Command Center",
        "2. Stock Deep-Dive & Scenario Brief",
        "3. Watchlist & Position Manager",
        "4. Empirical Research Lab",
        "5. Historical Signals Log",
        "6. My Portfolio",
    ]
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = pages[0]

    if pending_page := st.session_state.pop("_pending_nav_page", None):
        if pending_page in pages:
            st.session_state["nav_page"] = pending_page

    qp_view = str(st.query_params.get("view", "")).strip()
    qp_sym = str(st.query_params.get("symbol", "")).strip().upper()
    qp_week = str(st.query_params.get("week", "")).strip()
    qp_sig = (qp_view, qp_sym, qp_week)
    if qp_view == "deep_dive" and qp_sym and st.session_state.get("_applied_qp") != qp_sig:
        st.session_state["_applied_qp"] = qp_sig
        st.session_state["nav_page"] = "2. Stock Deep-Dive & Scenario Brief"
        st.session_state["selected_symbol"] = qp_sym
        st.session_state["deep_dive_week"] = qp_week

    page = st.sidebar.radio("Navigation", pages, key="nav_page")

    if not DB_FILE.exists():
        st.warning("Run `python -m src.scanner.daily_scan` first to populate scanner_state.duckdb.")
        return

    scan_df, briefs_df, hist_df = load_scan_tables()
    fund_df = load_fundamentals_df()
    portfolio_alerts_df = load_portfolio_alerts_df()

    all_scanned_syms = sorted(scan_df["symbol"].dropna().unique().tolist()) if not scan_df.empty else []
    if all_scanned_syms:
        ql_options = [_QUICK_LOOKUP_PLACEHOLDER] + all_scanned_syms
        st.sidebar.selectbox(
            "Quick Lookup (Any Scanned Stock)",
            ql_options,
            key="quick_lookup_symbol",
            on_change=_on_quick_lookup_change,
        )

    if page == "1. Daily Command Center":
        _render_portfolio_critical_updates(portfolio_alerts_df)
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
        c2.metric("Confirmed Primary (>=73)", int((df["bucket"] == "CONFIRMED_PRIORITY").sum()))
        c3.metric("Developing Primary (Mid-Week)", int((df["bucket"] == "DEVELOPING_PRIORITY").sum()))
        c4.metric("Secondary Watch (68.5-72.9)", int(((df["priority_score"] >= 68.5) & (df["priority_score"] < 73.0) & (df["median_turnover_cr"] >= 3.0)).sum()))

        st.divider()

        f1, f2, f3, f4 = st.columns([1.8, 1.4, 1.3, 1.3])
        active_setups = sorted([s for s in df[df["priority_score"] >= 68.5]["setup_label"].unique() if s != "NONE"])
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

        prio = df[df["priority_score"] >= 73.0].sort_values(["priority_score", "median_turnover_cr"], ascending=[False, False])
        watch = df[(df["priority_score"] >= 68.5) & (df["priority_score"] < 73.0) & (df["median_turnover_cr"] >= 3.0)].sort_values(
            ["priority_score", "median_turnover_cr"], ascending=[False, False]
        )
        cached_syms = set(fund_df["symbol"].astype(str)) if not fund_df.empty else set()

        combined_dl = _build_combined_csv_df(prio, watch)
        dl_info, dl_btn = st.columns([4.0, 1.5])
        dl_info.caption(
            f"Export combined setups: **{len(prio)}** Primary + **{len(watch)}** Secondary "
            f"(**{len(combined_dl)}** total rows)"
        )
        dl_btn.download_button(
            "Download Combined CSV",
            data=combined_dl.to_csv(index=False).encode("utf-8"),
            file_name="nse_scanner_combined.csv",
            mime="text/csv",
            on_click="ignore",
            disabled=combined_dl.empty,
            use_container_width=True,
            key=f"dl_combined_{cur_wk}",
        )

        _render_setup_section(
            title="Primary Setups",
            df=prio,
            sort_prefix="primary",
            widget_prefix="p",
            cur_wk=cur_wk,
            cached_syms=cached_syms,
            sync_label_name="Priority",
            sync_batch_limit=40,
            empty_message="No stocks match the current filter in the Primary tier for this week.",
        )

        _render_setup_section(
            title="Secondary Watch",
            df=watch,
            sort_prefix="secondary",
            widget_prefix="w",
            cur_wk=cur_wk,
            cached_syms=cached_syms,
            sync_label_name="Secondary",
            sync_batch_limit=50,
            empty_message="No stocks match the current filter in the Watch tier for this week.",
            display_limit=100,
        )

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
        if sel_sym != saved_sym:
            st.session_state["deep_dive_week"] = ""
        st.session_state["selected_symbol"] = sel_sym

        latest_row = scan_df[scan_df["symbol"] == sel_sym].iloc[0]
        latest_sym_wk = str(latest_row.get("week_start") or "")
        target_wk = str(st.session_state.get("deep_dive_week") or "").strip()

        row_meta = latest_row
        if target_wk and target_wk != latest_sym_wk and not hist_df.empty:
            hist_match = hist_df[(hist_df["symbol"] == sel_sym) & (hist_df["week_start"].astype(str) == target_wk)]
            if not hist_match.empty:
                row_meta = hist_match.iloc[0]

        isin = str(row_meta["isin"])
        wk_evs, events, meta_str, live_str = render_weekly_chart(
            isin,
            sel_sym,
            height=540,
            target_week=target_wk or None,
            row_meta=row_meta,
        )
        _render_deep_dive_events_section(wk_evs, events, meta_str, live_str, recent_limit=15)

    elif page == "3. Watchlist & Position Manager":
        if not _require_admin_auth("Watchlist & Position Manager"):
            return
        con = duckdb.connect(str(DB_FILE))
        init_duckdb(con)
        raw_hold = con.execute("SELECT * FROM watchlist_holdings ORDER BY symbol").fetchdf()
        con.close()

        eval_df = _evaluate_holdings_live(raw_hold) if not raw_hold.empty else pd.DataFrame()
        active_eval = eval_df[eval_df["status"] == "ACTIVE"].copy() if not eval_df.empty else pd.DataFrame()
        exited_eval = eval_df[eval_df["status"] == "EXITED_WATCH"].copy() if not eval_df.empty else pd.DataFrame()

        st.subheader(f"Active Holdings — Daily EOD Exit & Target Monitor ({len(active_eval)})")
        if active_eval.empty:
            st.info("No active holdings yet. Add a stock you hold below—its SL and Confluence T1/T2/T3 will auto-populate.")
        else:
            edit_cols = ["symbol", "policy_mode", "action", "urgency", "close", "entry_price", "pnl_pct", "stop_loss", "target_1", "target_2", "target_3", "rationale", "notes"]
            edited_active = st.data_editor(
                active_eval[edit_cols],
                use_container_width=True,
                hide_index=True,
                disabled=["symbol", "action", "urgency", "close", "pnl_pct", "rationale"],
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol"),
                    "policy_mode": st.column_config.SelectboxColumn("Mode", options=["TACTICAL", "LONG_TERM"]),
                    "action": st.column_config.TextColumn("Signal Status"),
                    "urgency": st.column_config.TextColumn("Urgency"),
                    "close": st.column_config.NumberColumn("Last Close", format="₹%.2f"),
                    "entry_price": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
                    "pnl_pct": st.column_config.NumberColumn("P&L %", format="%.1f%%"),
                    "stop_loss": st.column_config.NumberColumn("Stop Loss (Editable)", format="₹%.2f"),
                    "target_1": st.column_config.NumberColumn("Target 1 (Editable)", format="₹%.2f"),
                    "target_2": st.column_config.NumberColumn("Target 2 (Editable)", format="₹%.2f"),
                    "target_3": st.column_config.NumberColumn("Target 3 (Editable)", format="₹%.2f"),
                    "rationale": st.column_config.TextColumn("Daily/Weekly Diagnostic", width="large"),
                    "notes": st.column_config.TextColumn("Notes"),
                },
                key="active_holdings_editor",
            )

            b1, b2, b3, b4 = st.columns([1.3, 1.5, 1.3, 1.0])
            if b1.button("Save Edited SL & Targets", use_container_width=True):
                con = duckdb.connect(str(DB_FILE))
                for _, er in edited_active.iterrows():
                    con.execute(
                        """
                        UPDATE watchlist_holdings
                        SET mode = ?, entry_price = ?, stop_loss = ?, target_1 = ?, target_2 = ?, target_3 = ?, notes = ?
                        WHERE symbol = ?
                        """,
                        [
                            str(er["policy_mode"]),
                            float(er["entry_price"]) if pd.notna(er["entry_price"]) else None,
                            float(er["stop_loss"]) if pd.notna(er["stop_loss"]) else None,
                            float(er["target_1"]) if pd.notna(er["target_1"]) else None,
                            float(er["target_2"]) if pd.notna(er["target_2"]) else None,
                            float(er["target_3"]) if pd.notna(er["target_3"]) else None,
                            str(er["notes"] or ""),
                            str(er["symbol"]),
                        ],
                    )
                con.close()
                st.success("Saved manual SL and Target levels.")
                st.rerun()

            exit_sym = b2.selectbox("Select Holding to Exit", active_eval["symbol"].tolist(), label_visibility="collapsed", key="exit_sym_pick")
            if b3.button("Mark Exited → Re-Entry Watch", use_container_width=True):
                ex_row = active_eval[active_eval["symbol"] == exit_sym].iloc[0]
                con = duckdb.connect(str(DB_FILE))
                con.execute(
                    """
                    UPDATE watchlist_holdings
                    SET in_position = FALSE, status = 'EXITED_WATCH', exit_date = ?, exit_price = ?
                    WHERE symbol = ?
                    """,
                    [str(dt.date.today()), float(ex_row["close"]), exit_sym],
                )
                con.close()
                st.success(f"Moved {exit_sym} to Exited Re-Entry Watchlist at ₹{ex_row['close']:.2f}.")
                st.rerun()

            if b4.button("Open Chart", use_container_width=True, key="hold_chart_btn"):
                _jump_to_stock(exit_sym)

        st.divider()

        st.subheader(f"Exited Stocks — Shakeout & Re-Entry Watchlist ({len(exited_eval)})")
        if exited_eval.empty:
            st.caption("Stocks you exit from Active Holdings move here automatically so EOD scans watch for re-entry triggers.")
        else:
            ex_cols = ["symbol", "action", "urgency", "close", "exit_price", "exit_date", "stop_loss", "target_1", "rationale", "notes"]
            st.dataframe(exited_eval[ex_cols], use_container_width=True, hide_index=True)

            r1, r2, r3, r4 = st.columns([1.6, 1.1, 1.3, 1.0])
            re_sym = r1.selectbox("Select Exited Stock", exited_eval["symbol"].tolist(), label_visibility="collapsed", key="re_sym_pick")
            re_px = r2.number_input("Re-Entry Price", min_value=0.0, value=float(exited_eval[exited_eval["symbol"] == re_sym].iloc[0]["close"]), label_visibility="collapsed")
            if r3.button("Re-Enter → Active Holdings", use_container_width=True):
                con = duckdb.connect(str(DB_FILE))
                con.execute(
                    """
                    UPDATE watchlist_holdings
                    SET in_position = TRUE, status = 'ACTIVE', entry_price = ?, stop_loss = NULL, target_1 = NULL, target_2 = NULL, target_3 = NULL
                    WHERE symbol = ?
                    """,
                    [float(re_px), re_sym],
                )
                con.close()
                st.success(f"Re-entered {re_sym} at ₹{re_px:.2f} with fresh auto SL & Confluence Targets.")
                st.rerun()
            if r4.button("Remove", use_container_width=True):
                con = duckdb.connect(str(DB_FILE))
                con.execute("DELETE FROM watchlist_holdings WHERE symbol = ?", [re_sym])
                con.close()
                st.rerun()

        st.divider()

        st.markdown("#### Add Stock to Active Holdings or Re-Entry Watchlist")
        symbols = sorted(scan_df["symbol"].unique().tolist())
        sym_in = st.selectbox("Select NSE Symbol", symbols, key="add_hold_sym")
        meta_row = scan_df[scan_df["symbol"] == sym_in].iloc[0]

        def_close = float(meta_row["close"])
        def_sl = float(meta_row["suggested_sl"]) if ("suggested_sl" in meta_row.index and pd.notna(meta_row["suggested_sl"])) else round(def_close * 0.94, 2)
        def_t1 = float(meta_row["suggested_t1"]) if ("suggested_t1" in meta_row.index and pd.notna(meta_row["suggested_t1"])) else round(def_close * 1.08, 2)
        def_t2 = float(meta_row["suggested_t2"]) if ("suggested_t2" in meta_row.index and pd.notna(meta_row["suggested_t2"])) else round(def_close * 1.16, 2)
        def_t3 = float(meta_row["suggested_t3"]) if ("suggested_t3" in meta_row.index and pd.notna(meta_row["suggested_t3"])) else round(def_close * 1.25, 2)

        with st.form("add_watch_form"):
            c_a, c_b, c_c = st.columns(3)
            list_choice = c_a.selectbox("List", ["ACTIVE (Holding)", "EXITED_WATCH (Re-Entry Radar)"])
            mode_in = c_b.selectbox("Policy Mode", ["TACTICAL", "LONG_TERM"])
            entry_px = c_c.number_input("Entry / Reference Price (₹)", min_value=0.0, value=def_close)

            c_s, c_t1, c_t2, c_t3 = st.columns(4)
            sl_in = c_s.number_input("Stop Loss (Auto/Manual ₹)", min_value=0.0, value=def_sl)
            t1_in = c_t1.number_input("Target 1 — Confluence (₹)", min_value=0.0, value=def_t1)
            t2_in = c_t2.number_input("Target 2 (₹)", min_value=0.0, value=def_t2)
            t3_in = c_t3.number_input("Target 3 (₹)", min_value=0.0, value=def_t3)
            notes_in = st.text_input("Setup / Exit Notes")

            if st.form_submit_button("Save Stock & Levels"):
                is_act = list_choice.startswith("ACTIVE")
                con = duckdb.connect(str(DB_FILE))
                con.execute(
                    """
                    INSERT OR REPLACE INTO watchlist_holdings (
                        isin, symbol, mode, in_position, entry_price,
                        stop_loss, target_1, target_2, target_3, status, notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        str(meta_row["isin"]),
                        sym_in,
                        mode_in,
                        is_act,
                        float(entry_px) if entry_px > 0 else None,
                        float(sl_in) if sl_in > 0 else None,
                        float(t1_in) if t1_in > 0 else None,
                        float(t2_in) if t2_in > 0 else None,
                        float(t3_in) if t3_in > 0 else None,
                        "ACTIVE" if is_act else "EXITED_WATCH",
                        notes_in,
                    ],
                )
                con.close()
                st.success(f"Saved {sym_in} with SL ₹{sl_in:.2f} and Targets ₹{t1_in:.2f} / ₹{t2_in:.2f} / ₹{t3_in:.2f}.")
                st.rerun()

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
            st.markdown("#### Weekly Scan Archive (`scan_history`, Score >= 68.5)")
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

    elif page == "6. My Portfolio":
        _render_my_portfolio_page(scan_df, portfolio_alerts_df)


if __name__ == "__main__":
    main()

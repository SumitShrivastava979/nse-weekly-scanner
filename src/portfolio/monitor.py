from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.indicators import (
    compute_custom_supertrend,
    compute_hilega_milega,
    compute_rsi_sd_zones,
    pine_ema,
)
from src.core.structure_engine import (
    LevelCluster,
    StructuralLevel,
    build_market_structure,
    extract_bar_levels,
)
from src.core.weekly_candles import _resolve_ohlc_columns
from src.core.zone_registry import build_zone_history
from src.scanner.event_engine import detect_events

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_DIR = PARQUET_DIR / "daily_by_isin"

_ZONE_INTERACTION_EVENTS = {
    "SUPPLY_APPROACH",
    "SUPPLY_REJECTION",
    "FAILED_BREAKOUT",
    "SUPPLY_BREAKOUT",
    "DEMAND_RETEST",
    "DEMAND_RECOVERY",
    "BREAKOUT_RETEST",
    "CANDIDATE_FLIP_RETEST",
    "CONFLUENCE_BASE",
    "SUPPORT_RECLAIM",
    "SHAKEOUT_REENTRY",
}

_SEVERITY_RANK = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "INFO": 0}


def is_daily_portfolio_scan_enabled(params: dict[str, Any] | None = None) -> bool:
    """Return True only when ENABLE_DAILY_PORTFOLIO_SCAN env var or config flag is enabled."""
    env_val = os.getenv("ENABLE_DAILY_PORTFOLIO_SCAN", "").strip().lower()
    if env_val:
        return env_val in {"1", "true", "yes", "on"}
    if params and isinstance(params, dict):
        cfg = params.get("portfolio_monitoring", {})
        if isinstance(cfg, dict):
            return bool(cfg.get("enable_daily_portfolio_scan", False))
    return False


def _upgrade_severity(current: str, candidate: str) -> str:
    return candidate if _SEVERITY_RANK.get(candidate, 0) > _SEVERITY_RANK.get(current, 0) else current


def resolve_symbol_to_isin(
    symbols: list[str],
    universe_file: Path = UNIVERSE_FILE,
    scan_df: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Map normalized NSE symbols to ISINs using universe_master and optional scan_df fallback."""
    wanted = {s.strip().upper() for s in symbols if s and str(s).strip()}
    if not wanted:
        return {}

    sym_map: dict[str, str] = {}
    if universe_file.exists():
        u_df = pd.read_parquet(universe_file)
        sym_col = "SYMBOL" if "SYMBOL" in u_df.columns else ("symbol" if "symbol" in u_df.columns else None)
        isin_col = "ISIN" if "ISIN" in u_df.columns else ("isin" if "isin" in u_df.columns else None)
        if sym_col and isin_col:
            sub = u_df[u_df[sym_col].astype(str).str.upper().isin(wanted)].copy()
            if "is_tradable_universe" in sub.columns:
                sub = sub.sort_values("is_tradable_universe", ascending=False)
            for _, r in sub.iterrows():
                sym = str(r[sym_col]).strip().upper()
                if sym not in sym_map:
                    sym_map[sym] = str(r[isin_col]).strip()

    if scan_df is not None and not scan_df.empty and {"symbol", "isin"}.issubset(scan_df.columns):
        for _, r in scan_df.iterrows():
            sym = str(r["symbol"]).strip().upper()
            if sym in wanted and sym not in sym_map:
                sym_map[sym] = str(r["isin"]).strip()

    return sym_map


def _to_naive_date(val: Any) -> dt.date | None:
    try:
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts.date()
    except Exception:
        return None


def fetch_corporate_actions_yf(symbol: str, ref_date: dt.date | None = None) -> dict[str, Any]:
    """Fetch recent/upcoming splits, dividends, and earnings dates from yfinance safely."""
    today = ref_date or dt.date.today()
    items: list[str] = []
    has_urgent = False

    try:
        import yfinance as yf  # noqa: PLC0415
    except ImportError:
        return {"items": [], "text": "", "has_action": False, "has_urgent": False}

    try:
        ticker = yf.Ticker(f"{symbol}.NS")

        # 1. Splits (recent 14d or upcoming 30d)
        try:
            splits = ticker.splits
            if splits is not None and not splits.empty:
                for idx, ratio in splits.tail(5).items():
                    s_dt = _to_naive_date(idx)
                    if s_dt and -14 <= (s_dt - today).days <= 30 and float(ratio) != 0.0:
                        items.append(f"Split {ratio:g}x ({s_dt.isoformat()})")
                        if -3 <= (s_dt - today).days <= 14:
                            has_urgent = True
        except Exception:
            pass

        # 2. Dividends (recent 14d or upcoming 30d)
        try:
            divs = ticker.dividends
            if divs is not None and not divs.empty:
                for idx, amt in divs.tail(5).items():
                    d_dt = _to_naive_date(idx)
                    if d_dt and -14 <= (d_dt - today).days <= 30 and float(amt) > 0.0:
                        items.append(f"Dividend ₹{float(amt):.2f} ({d_dt.isoformat()})")
        except Exception:
            pass

        # 3. Calendar / Upcoming Earnings & Ex-Dividend Date
        try:
            cal = ticker.calendar
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                cal = cal.to_dict(orient="list")
            if isinstance(cal, dict):
                ed_raw = cal.get("Earnings Date")
                ed_list = ed_raw if isinstance(ed_raw, (list, tuple)) else ([ed_raw] if ed_raw is not None else [])
                for raw_d in ed_list:
                    e_dt = _to_naive_date(raw_d)
                    if e_dt and -2 <= (e_dt - today).days <= 30:
                        items.append(f"Results/Earnings ({e_dt.isoformat()})")
                        if 0 <= (e_dt - today).days <= 7:
                            has_urgent = True
                        break

                ex_div = _to_naive_date(cal.get("Ex-Dividend Date"))
                if ex_div and 0 <= (ex_div - today).days <= 14:
                    tag = f"Ex-Dividend ({ex_div.isoformat()})"
                    if not any(ex_div.isoformat() in it for it in items):
                        items.append(tag)
        except Exception:
            pass

        # Fallback earnings dates lookup if calendar had none
        if not any("Results/Earnings" in it for it in items):
            try:
                ed_df = ticker.get_earnings_dates(limit=4)
                if ed_df is not None and not ed_df.empty:
                    for idx in ed_df.index:
                        e_dt = _to_naive_date(idx)
                        if e_dt and -2 <= (e_dt - today).days <= 30:
                            items.append(f"Results/Earnings ({e_dt.isoformat()})")
                            if 0 <= (e_dt - today).days <= 7:
                                has_urgent = True
                            break
            except Exception:
                pass
    except Exception:
        return {"items": [], "text": "", "has_action": False, "has_urgent": False}

    deduped = list(dict.fromkeys(items))
    return {
        "items": deduped,
        "text": "; ".join(deduped),
        "has_action": bool(deduped),
        "has_urgent": has_urgent,
    }


def _evaluate_daily_structure(daily_df: pd.DataFrame, price_mode: str = "split_only") -> tuple[list[str], list[str], str]:
    """Evaluate daily SuperTrend, HM, EMA 50/200, and RSI S/D zone events on recent daily bars."""
    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if df["trade_date"].dt.tz is not None:
        df["trade_date"] = df["trade_date"].dt.tz_localize(None)
    df = df.sort_values("trade_date").tail(280).reset_index(drop=True)
    if len(df) < 30:
        return [], [], "INFO"

    _, h_col, l_col, c_col = _resolve_ohlc_columns(df, price_mode)
    h = df[h_col].to_numpy(dtype=np.float64)
    l = df[l_col].to_numpy(dtype=np.float64)
    c = df[c_col].to_numpy(dtype=np.float64)

    st7 = compute_custom_supertrend(h, l, c, length=7, factor=3.0)
    st10 = compute_custom_supertrend(h, l, c, length=10, factor=3.0)
    d_hm = compute_hilega_milega(c)
    d_sd = compute_rsi_sd_zones(h, l, c, rsi_length=14, ob=70.0, os_level=30.0, confirm_bars=3)
    ema50 = pine_ema(c, 50)
    ema200 = pine_ema(c, 200)

    def _reg(idx: int) -> str:
        t7 = int(st7["st_7_trend"].iloc[idx])
        t10 = int(st10["st_10_trend"].iloc[idx])
        if t7 == 1 and t10 == 1:
            return "Buy/Buy"
        if t7 == -1 and t10 == -1:
            return "Sell/Sell"
        return "Buy/Sell" if t7 == 1 else "Sell/Buy"

    cur_reg = _reg(-1)
    prev_reg = _reg(-2)
    cur_c = float(c[-1])
    prev_c = float(c[-2])

    tags: list[str] = []
    notes: list[str] = []
    sev = "INFO"

    if cur_reg != prev_reg:
        tags.append("DAILY_TREND_FLIP")
        notes.append(f"Daily ST flipped {prev_reg} -> {cur_reg}")
        sev = _upgrade_severity(sev, "HIGH" if "Sell" in cur_reg else "MEDIUM")

    if bool(d_hm["hm_bear_confirm"].iloc[-1]):
        tags.append("DAILY_HM_BEAR")
        notes.append("Daily HM bearish cross")
        sev = _upgrade_severity(sev, "MEDIUM")
    elif bool(d_hm["hm_bull_cross"].iloc[-1]):
        tags.append("DAILY_HM_BULL")
        notes.append("Daily HM bullish cross")
        sev = _upgrade_severity(sev, "MEDIUM")

    if np.isfinite(ema50[-1]) and np.isfinite(ema50[-2]) and prev_c >= ema50[-2] and cur_c < ema50[-1]:
        tags.append("DAILY_EMA50_BREAK")
        notes.append(f"Daily close broke below EMA50 ({ema50[-1]:.2f})")
        sev = _upgrade_severity(sev, "MEDIUM")
    if np.isfinite(ema200[-1]) and np.isfinite(ema200[-2]) and prev_c >= ema200[-2] and cur_c < ema200[-1]:
        tags.append("DAILY_EMA200_BREAK")
        notes.append(f"Daily close broke below EMA200 ({ema200[-1]:.2f})")
        sev = _upgrade_severity(sev, "HIGH")

    dz_low = d_sd["demand_zone_low"].iloc[-1]
    sz_high = d_sd["supply_zone_high"].iloc[-1]
    if pd.notna(dz_low) and prev_c >= float(dz_low) and cur_c < float(dz_low):
        tags.append("DAILY_DEMAND_BREAK")
        notes.append(f"Daily close broke daily demand floor ({float(dz_low):.2f})")
        sev = _upgrade_severity(sev, "HIGH")
    elif pd.notna(sz_high) and prev_c <= float(sz_high) and cur_c > float(sz_high):
        tags.append("DAILY_SUPPLY_BREAKOUT")
        notes.append(f"Daily close broke above daily supply ({float(sz_high):.2f})")
        sev = _upgrade_severity(sev, "MEDIUM")

    return tags, notes, sev


def _cluster_side_levels(
    items: list[StructuralLevel],
    close: float,
    atr: float,
    band: float,
    side: str,
) -> list[LevelCluster]:
    clusters: list[LevelCluster] = []
    for lv in items:
        if not clusters or abs(lv.price - clusters[-1].cluster_mid) > band:
            idx = len(clusters) + 1
            clusters.append(
                LevelCluster(
                    cluster_id=f"{side}_{idx}",
                    side=side,
                    cluster_low=lv.price,
                    cluster_high=lv.price,
                    cluster_mid=lv.price,
                    family_count=1,
                    families=[lv.family],
                    level_ids=[lv.level_id],
                    dist_atr=abs(close - lv.price) / atr,
                )
            )
            continue

        cur = clusters[-1]
        cur.cluster_low = min(cur.cluster_low, lv.price)
        cur.cluster_high = max(cur.cluster_high, lv.price)
        cur.cluster_mid = (cur.cluster_low + cur.cluster_high) / 2.0
        if lv.family not in cur.families:
            cur.families.append(lv.family)
        cur.family_count = len(cur.families)
        cur.level_ids.append(lv.level_id)
        cur.dist_atr = abs(close - cur.cluster_mid) / atr
    return clusters


def _compute_portfolio_levels(
    row: pd.Series,
    active_zones: list[Any],
    merge_band_atr: float = 0.35,
) -> dict[str, float]:
    """Compute portfolio weekly SL and overhead targets with minimum ATR/% headroom."""
    close = float(row["close"])
    bar_low = float(row["low"])
    atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) and row["atr_14"] > 0 else max(close * 0.03, 1e-6)
    band = merge_band_atr * atr

    all_levels = extract_bar_levels(row, active_zones)
    supports = sorted([lv for lv in all_levels if lv.price <= close], key=lambda x: x.price, reverse=True)
    resistances = sorted([lv for lv in all_levels if lv.price > close], key=lambda x: x.price)

    sup_clusters = _cluster_side_levels(supports, close, atr, band, "SUPPORT")
    res_clusters = _cluster_side_levels(resistances, close, atr, band, "RESISTANCE")

    min_sup_gap = max(0.35 * atr, 0.01 * close)
    s_sl = next((c for c in sup_clusters if c.cluster_low <= close - min_sup_gap), None)
    if s_sl is None and sup_clusters:
        s_sl = sup_clusters[0]
    raw_sl = (min(bar_low, s_sl.cluster_low) - 0.25 * atr) if s_sl else (bar_low - 0.25 * atr)
    min_stop_floor = close - max(0.75 * atr, 0.025 * close)
    suggested_sl = round(min(raw_sl, min_stop_floor), 2)

    min_t1_px = close + max(1.0 * atr, 0.03 * close)
    valid_res = [r for r in res_clusters if r.cluster_low >= min_t1_px]
    fallback_step = max(1.5 * atr, 0.05 * close)
    t1 = round(valid_res[0].cluster_low, 2) if valid_res else round(close + fallback_step, 2)

    r2 = next((r for r in valid_res if r.cluster_low >= t1 + 0.5 * atr), None)
    t2 = round(r2.cluster_low, 2) if r2 else round(t1 + fallback_step, 2)

    r3 = next((r for r in valid_res if r.cluster_low >= t2 + 0.5 * atr), None)
    t3 = round(r3.cluster_low, 2) if r3 else round(t2 + fallback_step, 2)

    return {
        "suggested_sl": suggested_sl,
        "target_1": t1,
        "target_2": t2,
        "target_3": t3,
    }


def evaluate_symbol_portfolio_health(
    symbol: str,
    isin: str | None,
    params: dict[str, Any],
    daily_dir: Path = DAILY_DIR,
    include_daily: bool | None = None,
    include_corp_actions: bool = True,
) -> dict[str, Any]:
    """Evaluate weekly structure, optional daily structure, and corporate actions for one symbol."""
    run_daily = is_daily_portfolio_scan_enabled(params) if include_daily is None else include_daily
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    tags: list[str] = []
    reasons: list[str] = []
    severity = "INFO"

    as_of_date = dt.date.today().isoformat()
    close_px = np.nan
    weekly_regime = "UNKNOWN"
    sug_sl = np.nan
    sug_t1 = np.nan

    fp = (daily_dir / f"{isin}.parquet") if isin else None
    if fp is not None and fp.exists():
        daily = pd.read_parquet(fp)
        struct = build_market_structure(
            daily,
            price_mode=params["indicators"]["price_mode_default"],
            hy_convention=params["indicators"]["half_yearly_convention"],
            ema_lengths=params["indicators"]["ema_lengths"],
        )
        if not struct.empty:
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
            last = struct.iloc[-1]
            prev = struct.iloc[-2] if len(struct) >= 2 else None
            last_wk = str(pd.Timestamp(last["week_start"]).date())
            as_of_date = str(pd.Timestamp(last["week_end"]).date())
            wk_events = [e for e in events if e.week_start == last_wk]
            ev_types = {e.event_type for e in wk_events}

            levels = _compute_portfolio_levels(last, snaps[-1], merge_band_atr=tol["sr_cluster_merge_band"])
            prev_levels = (
                _compute_portfolio_levels(prev, snaps[-2], merge_band_atr=tol["sr_cluster_merge_band"])
                if prev is not None and len(snaps) >= 2
                else None
            )
            close_px = round(float(last["close"]), 2)
            weekly_regime = str(last["st_regime"])
            sug_sl = levels["suggested_sl"]
            sug_t1 = levels["target_1"]

            # 1. Support / SL breakdown (SL_BREAKDOWN only on SL breach; upper-floor breaks -> FLOOR_BREAK)
            sl_ref = prev_levels["suggested_sl"] if prev_levels is not None else sug_sl
            sl_breach = pd.notna(sl_ref) and close_px <= sl_ref
            floor_break = "OPEN_BELOW_FLOOR" in ev_types or "SUPPORT_BREAKDOWN" in ev_types
            if sl_breach:
                tags.append("SL_BREAKDOWN")
                reasons.append(f"Weekly close ₹{close_px:.2f} breached SL ₹{sl_ref:.2f}")
                severity = _upgrade_severity(severity, "CRITICAL")
            elif floor_break:
                tags.append("FLOOR_BREAK")
                reasons.append(f"Weekly support floor breakdown above SL (₹{sug_sl:.2f})")
                severity = _upgrade_severity(severity, "HIGH")

            # 2. Weekly trend flip
            prev_reg = str(prev["st_regime"]) if prev is not None else weekly_regime
            hm_bear = bool(last.get("hm_bear_confirm", False)) or ("HM_BEAR_EXIT" in ev_types)
            hm_bull = bool(last.get("hm_bull_cross", False))
            ema_bear = sorted(ev_types & {"EMA_50_100_BEAR", "EMA_50_200_BEAR", "EMA_100_200_BEAR"})
            ema_bull = sorted(ev_types & {"EMA_50_100_BULL", "EMA_50_200_BULL", "EMA_100_200_BULL"})

            if prev_reg != weekly_regime:
                tags.append("TREND_FLIP")
                reasons.append(f"Weekly ST flipped {prev_reg} -> {weekly_regime}")
                if weekly_regime == "Sell/Sell":
                    severity = _upgrade_severity(severity, "CRITICAL")
                elif "Sell" in weekly_regime:
                    severity = _upgrade_severity(severity, "HIGH")
                else:
                    severity = _upgrade_severity(severity, "MEDIUM")
            if hm_bear or ema_bear:
                tags.append("TREND_FLIP")
                if hm_bear:
                    reasons.append("Weekly HM bearish cross")
                if ema_bear:
                    reasons.append(f"Bearish EMA cross ({', '.join(ema_bear)})")
                severity = _upgrade_severity(severity, "HIGH")
            elif hm_bull or ema_bull:
                tags.append("TREND_FLIP")
                if hm_bull:
                    reasons.append("Weekly HM bullish cross")
                if ema_bull:
                    reasons.append(f"Bullish EMA cross ({', '.join(ema_bull)})")
                severity = _upgrade_severity(severity, "MEDIUM")

            # 3. Target hit (prior-week crossing: prev_close < prev_t <= close)
            if prev is not None and prev_levels is not None:
                prev_close = float(prev["close"])
                prev_t1 = prev_levels["target_1"]
                prev_t2 = prev_levels["target_2"]
                prev_t3 = prev_levels["target_3"]
                if prev_close < prev_t3 <= close_px:
                    tags.append("TARGET_HIT")
                    reasons.append(f"Target T3 hit (₹{prev_t3:.2f})")
                    severity = _upgrade_severity(severity, "HIGH")
                elif prev_close < prev_t2 <= close_px:
                    tags.append("TARGET_HIT")
                    reasons.append(f"Target T2 hit (₹{prev_t2:.2f})")
                    severity = _upgrade_severity(severity, "MEDIUM")
                elif prev_close < prev_t1 <= close_px:
                    tags.append("TARGET_HIT")
                    reasons.append(f"Target T1 hit (₹{prev_t1:.2f})")
                    severity = _upgrade_severity(severity, "MEDIUM")

            # 4. Fresh supply/demand zone interaction
            zone_hits = sorted(ev_types & _ZONE_INTERACTION_EVENTS)
            atr = float(last["atr_14"]) if pd.notna(last.get("atr_14")) and last["atr_14"] > 0 else max(close_px * 0.03, 1.0)
            fresh_zones = [
                z
                for z in snaps[-1]
                if z.first_knowable_date == last_wk and z.zone_low - atr <= close_px <= z.zone_high + atr
            ]
            if zone_hits:
                tags.append("ZONE_INTERACTION")
                reasons.append(f"Zone events: {', '.join(zone_hits)}")
                if any(t in zone_hits for t in ("FAILED_BREAKOUT", "SUPPLY_REJECTION")):
                    severity = _upgrade_severity(severity, "HIGH")
                else:
                    severity = _upgrade_severity(severity, "MEDIUM")
            elif fresh_zones:
                tags.append("ZONE_INTERACTION")
                roles = ", ".join(dict.fromkeys(z.current_role for z in fresh_zones))
                reasons.append(f"Near fresh {roles} zone")
                severity = _upgrade_severity(severity, "MEDIUM")

            # 5. Optional Daily chart structure
            if run_daily:
                d_tags, d_notes, d_sev = _evaluate_daily_structure(
                    daily, price_mode=params["indicators"]["price_mode_default"]
                )
                tags.extend(d_tags)
                reasons.extend(d_notes)
                severity = _upgrade_severity(severity, d_sev)
    else:
        reasons.append("No local EOD parquet found for symbol")

    # 6. Corporate actions via yfinance
    corp_text = ""
    if include_corp_actions:
        corp = fetch_corporate_actions_yf(symbol)
        if corp["has_action"]:
            corp_text = corp["text"]
            tags.append("CORPORATE_ACTION")
            reasons.append(f"Corp Action: {corp_text}")
            severity = _upgrade_severity(severity, "HIGH" if corp["has_urgent"] else "MEDIUM")

    dedup_tags = list(dict.fromkeys(tags))
    alert_type = ", ".join(dedup_tags) if dedup_tags else "HOLD"
    summary = " | ".join(dict.fromkeys(reasons)) if reasons else f"Intact weekly structure ({weekly_regime})"
    is_critical = severity in {"CRITICAL", "HIGH"}

    return {
        "symbol": symbol,
        "isin": isin or "",
        "as_of_date": as_of_date,
        "close": None if pd.isna(close_px) else round(float(close_px), 2),
        "weekly_regime": weekly_regime,
        "suggested_sl": None if pd.isna(sug_sl) else round(float(sug_sl), 2),
        "target_1": None if pd.isna(sug_t1) else round(float(sug_t1), 2),
        "severity": severity,
        "alert_type": alert_type,
        "summary": summary,
        "corporate_actions": corp_text,
        "is_critical": bool(is_critical),
        "daily_scan_enabled": bool(run_daily),
        "updated_at": now_iso,
    }


def evaluate_portfolio_holdings(
    holdings_df: pd.DataFrame,
    params: dict[str, Any],
    scan_df: pd.DataFrame | None = None,
    universe_file: Path = UNIVERSE_FILE,
    daily_dir: Path = DAILY_DIR,
    include_daily: bool | None = None,
    include_corp_actions: bool = True,
) -> pd.DataFrame:
    """Evaluate all unique symbols in portfolio_holdings without exposing qty/avg_price in alerts."""
    cols = [
        "symbol",
        "isin",
        "as_of_date",
        "close",
        "weekly_regime",
        "suggested_sl",
        "target_1",
        "severity",
        "alert_type",
        "summary",
        "corporate_actions",
        "is_critical",
        "daily_scan_enabled",
        "updated_at",
    ]
    if holdings_df is None or holdings_df.empty or "symbol" not in holdings_df.columns:
        return pd.DataFrame(columns=cols)

    symbols = sorted({str(s).strip().upper() for s in holdings_df["symbol"].dropna() if str(s).strip()})
    if not symbols:
        return pd.DataFrame(columns=cols)

    sym_to_isin = resolve_symbol_to_isin(symbols, universe_file=universe_file, scan_df=scan_df)
    rows = [
        evaluate_symbol_portfolio_health(
            symbol=sym,
            isin=sym_to_isin.get(sym),
            params=params,
            daily_dir=daily_dir,
            include_daily=include_daily,
            include_corp_actions=include_corp_actions,
        )
        for sym in symbols
    ]
    out = pd.DataFrame(rows, columns=cols)
    out["_rank"] = out["severity"].map(_SEVERITY_RANK).fillna(0)
    out = out.sort_values(["_rank", "symbol"], ascending=[False, True]).drop(columns=["_rank"]).reset_index(drop=True)
    return out

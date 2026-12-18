from __future__ import annotations

import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
CACHE_FILE = ROOT / "data" / "parquet" / "fundamentals_cache.parquet"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _to_float(txt: str | None) -> float | None:
    if not txt:
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", txt.replace(",", ""))
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_table_row(soup: BeautifulSoup, section_id: str, row_prefix: str) -> tuple[list[str], list[float | None]]:
    sec = soup.find("section", id=section_id)
    if not sec:
        return [], []
    tbl = sec.find("table")
    if not tbl:
        return [], []

    headers = [th.get_text(strip=True) for th in tbl.select("thead th")][1:]
    for tr in tbl.select("tbody tr"):
        cells = tr.find_all("td")
        if not cells:
            continue
        label = cells[0].get_text(strip=True).rstrip("+").strip()
        if label.lower().startswith(row_prefix.lower()):
            vals = [_to_float(td.get_text(strip=True)) for td in cells[1:]]
            return headers[: len(vals)], vals
    return headers, []


def _parse_ranges_table(soup: BeautifulSoup, heading_prefix: str) -> dict[str, float | None]:
    """Parse Screener.in ranges-table blocks such as Compounded Profit Growth."""
    sections = []
    pl_sec = soup.find("section", id="profit-loss")
    if pl_sec is not None:
        sections.extend(pl_sec.select("table.ranges-table"))
    sections.extend(soup.select("table.ranges-table"))

    seen_ids: set[int] = set()
    for tbl in sections:
        if id(tbl) in seen_ids:
            continue
        seen_ids.add(id(tbl))
        th = tbl.select_one("th")
        if not th or not th.get_text(strip=True).lower().startswith(heading_prefix.lower()):
            continue
        parsed: dict[str, float | None] = {}
        for tr in tbl.select("tbody tr, tr"):
            tds = tr.find_all("td")
            if len(tds) >= 2:
                key = tds[0].get_text(strip=True).rstrip(":").strip().lower()
                parsed[key] = _to_float(tds[1].get_text(strip=True))
        return parsed
    return {}


def _is_valid_num(val: object) -> bool:
    if val is None:
        return False
    try:
        return not pd.isna(val)
    except Exception:
        return True


def score_screener_metrics(
    roce_pct: float | None = None,
    debt_to_equity: float | None = None,
    profit_cagr_3y: float | None = None,
    profit_cagr_5y: float | None = None,
    fy_higher: bool = False,
    yoy_q_higher: bool = False,
    qoq_q_higher: bool = False,
    stock_pe: float | None = None,
    cur_price: float | None = None,
    intrinsic_value: float | None = None,
) -> dict[str, Any]:
    """Compute balanced 10-point fundamental rubric and individual pillar breakdown."""
    # 1. Return on Capital / ROCE (max 2.0)
    roce_pts = 0.0
    if _is_valid_num(roce_pct):
        roce_val = float(roce_pct)
        if roce_val >= 20.0:
            roce_pts = 2.0
        elif roce_val >= 15.0:
            roce_pts = 1.5
        elif roce_val >= 10.0:
            roce_pts = 1.0

    # 2. Debt-to-Equity (max 2.0)
    de_pts = 0.0
    if _is_valid_num(debt_to_equity):
        de_val = float(debt_to_equity)
        if de_val <= 0.3:
            de_pts = 2.0
        elif de_val <= 0.7:
            de_pts = 1.5
        elif de_val <= 1.0:
            de_pts = 1.0
        elif de_val <= 1.5:
            de_pts = 0.5

    # 3. Long-Term Profit Growth — best of 3Y / 5Y CAGR (max 2.0)
    cagr_candidates = [float(v) for v in (profit_cagr_3y, profit_cagr_5y) if _is_valid_num(v)]
    best_cagr = max(cagr_candidates) if cagr_candidates else None
    growth_pts = 0.0
    if best_cagr is not None:
        if best_cagr >= 15.0:
            growth_pts = 2.0
        elif best_cagr >= 10.0:
            growth_pts = 1.5
        elif best_cagr >= 5.0:
            growth_pts = 1.0

    # 4. Recent Earnings Momentum (max 2.5)
    momentum_pts = (
        (1.0 if bool(fy_higher) else 0.0)
        + (1.0 if bool(yoy_q_higher) else 0.0)
        + (0.5 if bool(qoq_q_higher) else 0.0)
    )

    # 5. Valuation — P/E or Price vs. IV (max 1.5)
    pe_ok = _is_valid_num(stock_pe) and float(stock_pe) > 0.0
    pe_val = float(stock_pe) if pe_ok else None
    iv_ok = _is_valid_num(intrinsic_value) and float(intrinsic_value) > 0.0 and _is_valid_num(cur_price)
    px_val = float(cur_price) if iv_ok else None
    iv_val = float(intrinsic_value) if iv_ok else None

    val_pts = 0.0
    price_below_iv = bool(iv_ok and px_val <= iv_val)
    if (pe_val is not None and pe_val <= 20.0) or (iv_ok and px_val <= iv_val):
        val_pts = 1.5
    elif (pe_val is not None and pe_val <= 30.0) or (iv_ok and px_val <= iv_val * 1.15):
        val_pts = 1.0
    elif pe_val is not None and pe_val <= 45.0:
        val_pts = 0.5

    total = round(roce_pts + de_pts + growth_pts + momentum_pts + val_pts, 1)
    if total >= 8.0:
        rating = "Excellent"
    elif total >= 6.0:
        rating = "Good"
    elif total >= 4.5:
        rating = "Fair"
    else:
        rating = "Weak"

    return {
        "fund_rating": rating,
        "fund_score": total,
        "best_profit_cagr": best_cagr,
        "price_below_iv": price_below_iv,
        "pts_roce": roce_pts,
        "pts_de": de_pts,
        "pts_growth": growth_pts,
        "pts_momentum": momentum_pts,
        "pts_valuation": val_pts,
    }


def fetch_screener_symbol(symbol: str, session: requests.Session | None = None) -> dict[str, Any] | None:
    sess = session or requests.Session()
    soup = None
    used_scope = "consolidated"

    for scope in ("consolidated", "standalone"):
        url = (
            f"https://www.screener.in/company/{symbol}/consolidated/"
            if scope == "consolidated"
            else f"https://www.screener.in/company/{symbol}/"
        )
        try:
            resp = sess.get(url, headers=HEADERS, timeout=15)
            if resp.status_code == 429:
                time.sleep(5.0)
                resp = sess.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue
            cand = BeautifulSoup(resp.text, "html.parser")
            _, q_test = _parse_table_row(cand, "quarters", "Net Profit")
            has_ratios = any(
                li.select_one(".number") and _to_float(li.select_one(".number").get_text(strip=True)) is not None
                for li in cand.select("#top-ratios li")
            )
            if len([v for v in q_test if v is not None]) >= 2 and has_ratios:
                soup = cand
                used_scope = scope
                break
            if soup is None:
                soup = cand
                used_scope = scope
        except Exception:
            continue

    if soup is None:
        return None

    ratios: dict[str, float | None] = {}
    for li in soup.select("#top-ratios li"):
        name_el = li.select_one(".name")
        val_el = li.select_one(".number")
        if name_el and val_el:
            ratios[name_el.get_text(strip=True)] = _to_float(val_el.get_text(strip=True))

    cur_price = ratios.get("Current Price")
    stock_pe = ratios.get("Stock P/E")
    book_val = ratios.get("Book Value")
    roce = ratios.get("ROCE")
    if roce is None:
        roce = ratios.get("ROCE %")
    roce_headers, roce_vals = _parse_table_row(soup, "ratios", "ROCE")
    roce_annual = (
        [v for h, v in zip(roce_headers, roce_vals) if v is not None and h.upper() != "TTM"]
        if roce_headers
        else [v for v in roce_vals if v is not None]
    )
    if not roce_annual:
        roce_annual = [v for v in roce_vals if v is not None]
    if roce is None and roce_annual:
        roce = roce_annual[-1]
    roce_5y_avg = (
        round(sum(roce_annual[-5:]) / len(roce_annual[-5:]), 2)
        if roce_annual
        else roce
    )
    roe = ratios.get("ROE")
    if roe is None:
        roe = ratios.get("ROE %")
    if roe is None:
        _, roe_vals = _parse_table_row(soup, "ratios", "ROE")
        roe = next((v for v in reversed(roe_vals) if v is not None), None)
    mcap_cr = ratios.get("Market Cap")

    cagr_map = _parse_ranges_table(soup, "Compounded Profit Growth")
    profit_cagr_3y = next((cagr_map[k] for k in ("3 years", "3 yrs", "3y") if k in cagr_map), None)
    profit_cagr_5y = next((cagr_map[k] for k in ("5 years", "5 yrs", "5y") if k in cagr_map), None)

    sales_cagr_map = _parse_ranges_table(soup, "Compounded Sales Growth")
    sales_cagr_3y = next((sales_cagr_map[k] for k in ("3 years", "3 yrs", "3y") if k in sales_cagr_map), None)
    sales_cagr_5y = next((sales_cagr_map[k] for k in ("5 years", "5 yrs", "5y") if k in sales_cagr_map), None)

    scraped_iv = ratios.get("Intrinsic Value")
    intrinsic_val = scraped_iv if (scraped_iv is not None and scraped_iv > 0) else None
    ttm_eps = (
        (cur_price / stock_pe)
        if (cur_price is not None and stock_pe is not None and stock_pe > 0)
        else None
    )
    classic_graham_iv: float | None = None
    if ttm_eps is not None and ttm_eps > 0 and book_val is not None and book_val > 0:
        classic_graham_iv = round(math.sqrt(22.5 * ttm_eps * book_val), 2)
        if intrinsic_val is None:
            growth = sales_cagr_5y if sales_cagr_5y is not None else (sales_cagr_3y if sales_cagr_3y is not None else 10.0)
            roce_eff = roce_5y_avg if roce_5y_avg is not None else (roce if roce is not None else 12.0)
            max_pe = min(max(growth * 1.5, 8.0), 100.0)
            max_pbv = min(max(roce_eff / 8.0, 1.0), 10.0)
            intrinsic_val = round(math.sqrt(ttm_eps * max_pe * book_val * max_pbv), 2)

    # 1. Annual Net Profit & Sales (FY vs Prev FY)
    pl_headers, pl_vals = _parse_table_row(soup, "profit-loss", "Net Profit")
    ann_pairs = [(h, v) for h, v in zip(pl_headers, pl_vals) if v is not None and h.upper() != "TTM"]
    ttm_pair = [(h, v) for h, v in zip(pl_headers, pl_vals) if v is not None and h.upper() == "TTM"]

    curr_fy_label, curr_fy_np = ("", None)
    prev_fy_label, prev_fy_np = ("", None)
    if ttm_pair and ann_pairs and abs(ttm_pair[-1][1] - ann_pairs[-1][1]) > 0.01:
        curr_fy_label, curr_fy_np = ttm_pair[-1]
        prev_fy_label, prev_fy_np = ann_pairs[-1]
    elif len(ann_pairs) >= 2:
        curr_fy_label, curr_fy_np = ann_pairs[-1]
        prev_fy_label, prev_fy_np = ann_pairs[-2]

    pls_headers, pls_vals = _parse_table_row(soup, "profit-loss", "Sales")
    if not any(v is not None for v in pls_vals):
        pls_headers, pls_vals = _parse_table_row(soup, "profit-loss", "Revenue")
    pls_map = {h: v for h, v in zip(pls_headers, pls_vals) if v is not None}
    curr_fy_sales = pls_map.get(curr_fy_label) if curr_fy_label else None
    prev_fy_sales = pls_map.get(prev_fy_label) if prev_fy_label else None
    if curr_fy_sales is None and prev_fy_sales is None:
        ann_s = [(h, v) for h, v in zip(pls_headers, pls_vals) if v is not None and h.upper() != "TTM"]
        ttm_s = [(h, v) for h, v in zip(pls_headers, pls_vals) if v is not None and h.upper() == "TTM"]
        if ttm_s and ann_s:
            curr_fy_sales, prev_fy_sales = ttm_s[-1][1], ann_s[-1][1]
        elif len(ann_s) >= 2:
            curr_fy_sales, prev_fy_sales = ann_s[-1][1], ann_s[-2][1]

    # 2 & 3. Quarterly Net Profit & Sales (YoY same quarter + QoQ previous quarter)
    q_headers, q_vals = _parse_table_row(soup, "quarters", "Net Profit")
    q_pairs = [(h, v) for h, v in zip(q_headers, q_vals) if v is not None and h.upper() != "TTM"]

    latest_q_label, latest_q_np = q_pairs[-1] if len(q_pairs) >= 1 else ("", None)
    prev_q_label, prev_q_np = q_pairs[-2] if len(q_pairs) >= 2 else ("", None)
    yoy_q_label, yoy_q_np = q_pairs[-5] if len(q_pairs) >= 5 else ("", None)

    qs_headers, qs_vals = _parse_table_row(soup, "quarters", "Sales")
    if not any(v is not None for v in qs_vals):
        qs_headers, qs_vals = _parse_table_row(soup, "quarters", "Revenue")
    qs_pairs = [(h, v) for h, v in zip(qs_headers, qs_vals) if v is not None and h.upper() != "TTM"]
    qs_map = {h: v for h, v in qs_pairs}
    latest_q_sales = qs_map.get(latest_q_label) if latest_q_label else (qs_pairs[-1][1] if len(qs_pairs) >= 1 else None)
    prev_q_sales = qs_map.get(prev_q_label) if prev_q_label else (qs_pairs[-2][1] if len(qs_pairs) >= 2 else None)
    yoy_q_sales = qs_map.get(yoy_q_label) if yoy_q_label else (qs_pairs[-5][1] if len(qs_pairs) >= 5 else None)

    # 4. Debt-to-Equity from Balance Sheet
    _, eq_vals = _parse_table_row(soup, "balance-sheet", "Equity Capital")
    _, res_vals = _parse_table_row(soup, "balance-sheet", "Reserves")
    _, bor_vals = _parse_table_row(soup, "balance-sheet", "Borrowings")

    eq_latest = next((v for v in reversed(eq_vals) if v is not None), None)
    res_latest = next((v for v in reversed(res_vals) if v is not None), None)
    bor_latest = next((v for v in reversed(bor_vals) if v is not None), None)

    debt_to_equity: float | None = None
    if bor_latest is not None and eq_latest is not None and res_latest is not None:
        net_worth = eq_latest + res_latest
        debt_to_equity = round(bor_latest / net_worth, 2) if net_worth > 0 else 99.0

    # Score on balanced 10-point rubric
    fy_higher = (curr_fy_np is not None and prev_fy_np is not None and curr_fy_np > prev_fy_np)
    yoy_q_higher = (latest_q_np is not None and yoy_q_np is not None and latest_q_np > yoy_q_np)
    qoq_q_higher = (latest_q_np is not None and prev_q_np is not None and latest_q_np > prev_q_np)

    scored = score_screener_metrics(
        roce_pct=roce,
        debt_to_equity=debt_to_equity,
        profit_cagr_3y=profit_cagr_3y,
        profit_cagr_5y=profit_cagr_5y,
        fy_higher=fy_higher,
        yoy_q_higher=yoy_q_higher,
        qoq_q_higher=qoq_q_higher,
        stock_pe=stock_pe,
        cur_price=cur_price,
        intrinsic_value=intrinsic_val,
    )

    return {
        "symbol": symbol,
        "scope": used_scope,
        "fund_rating": scored["fund_rating"],
        "fund_score": scored["fund_score"],
        "fy_higher": fy_higher,
        "curr_fy_label": curr_fy_label,
        "curr_fy_np": curr_fy_np,
        "prev_fy_label": prev_fy_label,
        "prev_fy_np": prev_fy_np,
        "curr_fy_sales": curr_fy_sales,
        "prev_fy_sales": prev_fy_sales,
        "yoy_q_higher": yoy_q_higher,
        "latest_q_label": latest_q_label,
        "latest_q_np": latest_q_np,
        "yoy_q_label": yoy_q_label,
        "yoy_q_np": yoy_q_np,
        "qoq_q_higher": qoq_q_higher,
        "prev_q_label": prev_q_label,
        "prev_q_np": prev_q_np,
        "latest_q_sales": latest_q_sales,
        "prev_q_sales": prev_q_sales,
        "yoy_q_sales": yoy_q_sales,
        "debt_to_equity": debt_to_equity,
        "cur_price": cur_price,
        "intrinsic_value": intrinsic_val,
        "classic_graham_iv": classic_graham_iv,
        "price_below_iv": scored["price_below_iv"],
        "stock_pe": stock_pe,
        "book_value": book_val,
        "roce_pct": roce,
        "roce_5y_avg": roce_5y_avg,
        "roe_pct": roe,
        "mcap_cr": mcap_cr,
        "sales_cagr_3y": sales_cagr_3y,
        "sales_cagr_5y": sales_cagr_5y,
        "profit_cagr_3y": profit_cagr_3y,
        "profit_cagr_5y": profit_cagr_5y,
        "best_profit_cagr": scored["best_profit_cagr"],
        "pts_roce": scored["pts_roce"],
        "pts_de": scored["pts_de"],
        "pts_growth": scored["pts_growth"],
        "pts_momentum": scored["pts_momentum"],
        "pts_valuation": scored["pts_valuation"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def refresh_fundamentals_cache(symbols: list[str], ttl_days: int = 7, max_new_fetches: int = 60, pause_sec: float = 1.1) -> pd.DataFrame:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        cache_df = pd.read_parquet(CACHE_FILE)
    else:
        cache_df = pd.DataFrame(columns=["symbol", "updated_at"])

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=ttl_days)

    fresh_syms: set[str] = set()
    if ttl_days > 0 and not cache_df.empty and "updated_at" in cache_df.columns:
        ts = pd.to_datetime(cache_df["updated_at"], errors="coerce", utc=True)
        fresh_syms = set(cache_df.loc[ts >= cutoff, "symbol"].astype(str))

    to_fetch = [s for s in dict.fromkeys(symbols) if s and s not in fresh_syms][:max_new_fetches]
    if to_fetch:
        sess = requests.Session()
        new_rows: list[dict[str, Any]] = []
        for idx, sym in enumerate(to_fetch):
            rec = fetch_screener_symbol(sym, session=sess)
            if rec:
                new_rows.append(rec)
            if idx < len(to_fetch) - 1:
                time.sleep(pause_sec)

        if new_rows:
            new_df = pd.DataFrame(new_rows)
            if not cache_df.empty:
                cache_df = cache_df[~cache_df["symbol"].isin(new_df["symbol"])]
                cache_df = pd.concat([cache_df, new_df], ignore_index=True)
            else:
                cache_df = new_df
            cache_df.to_parquet(CACHE_FILE, index=False)

    return cache_df


if __name__ == "__main__":
    test_syms = ["DATAPATTNS", "GHCLTEXTIL", "APOLLOHOSP"]
    df = refresh_fundamentals_cache(test_syms, ttl_days=0, max_new_fetches=3, pause_sec=1.0)
    cols = ["symbol", "fund_rating", "fund_score", "fy_higher", "yoy_q_higher", "qoq_q_higher", "debt_to_equity", "cur_price", "intrinsic_value", "roce_pct"]
    print(df[df["symbol"].isin(test_syms)][cols].to_string(index=False))

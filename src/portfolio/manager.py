from __future__ import annotations

import datetime as dt
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PORTFOLIO_FILE = ROOT / "data" / "portfolio_holdings.json"
GITHUB_REPO = "SumitShrivastava979/nse-weekly-scanner"
RELEASE_TAG = "state-v1"

PORTFOLIO_COLUMNS = ["broker", "symbol", "qty", "avg_price", "notes", "updated_at"]
DEFAULT_BROKERS = ["Zerodha", "Shoonya", "Groww", "Upstox", "Angel One"]

_EXCHANGE_SUFFIX_RE = re.compile(r"\.(NS|BO)$", re.IGNORECASE)
_SERIES_SUFFIX_RE = re.compile(r"-(EQ|BE|BL|BZ|SM|ST|GS)$", re.IGNORECASE)

_SYMBOL_ALIASES = {
    "instrument",
    "symbol",
    "tradingsymbol",
    "trading symbol",
    "scrip",
    "stock",
    "stock name",
    "ticker",
    "nse symbol",
    "security",
}
_QTY_ALIASES = {
    "qty",
    "qty.",
    "quantity",
    "quantity available",
    "net qty",
    "total qty",
    "sellable qty",
    "free qty",
    "holdings qty",
    "available qty",
}
_AVG_PRICE_ALIASES = {
    "avg. cost",
    "avg cost",
    "average price",
    "avg price",
    "avg_price",
    "buy avg",
    "buy average",
    "cost price",
}
_NOTES_ALIASES = {"notes", "note", "remarks", "comment"}


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def normalize_nse_symbol(raw: object) -> str:
    """Normalize NSE ticker by removing exchange (.NS/.BO) and series (-EQ) suffixes."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    sym = str(raw).strip().upper()
    if not sym or sym in {"NAN", "NONE", "NULL", "TOTAL", "SUMMARY"}:
        return ""
    sym = _EXCHANGE_SUFFIX_RE.sub("", sym)
    sym = _SERIES_SUFFIX_RE.sub("", sym)
    return sym.strip()


def _clean_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _normalize_df(df: pd.DataFrame, default_broker: str = "Zerodha") -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    out = df.copy()
    if "broker" not in out.columns and "portfolio_name" in out.columns:
        out["broker"] = out["portfolio_name"]
    if "broker" not in out.columns:
        out["broker"] = default_broker

    for col in PORTFOLIO_COLUMNS:
        if col not in out.columns:
            out[col] = "" if col in {"broker", "symbol", "notes", "updated_at"} else 0.0

    out["broker"] = out["broker"].fillna("").astype(str).str.strip()
    out.loc[out["broker"] == "", "broker"] = default_broker
    out["symbol"] = out["symbol"].map(normalize_nse_symbol)
    out = out[out["symbol"] != ""].copy()
    if out.empty:
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)

    out["qty"] = _clean_numeric(out["qty"]).fillna(0.0).clip(lower=0.0)
    out["avg_price"] = _clean_numeric(out["avg_price"]).fillna(0.0).clip(lower=0.0).round(2)
    out["notes"] = out["notes"].fillna("").astype(str).str.strip()
    now_ts = _now_iso()
    out["updated_at"] = out["updated_at"].fillna("").astype(str).str.strip()
    out.loc[out["updated_at"].isin({"", "nan", "None"}), "updated_at"] = now_ts

    out = (
        out[PORTFOLIO_COLUMNS]
        .drop_duplicates(subset=["broker", "symbol"], keep="last")
        .sort_values(["broker", "symbol"])
        .reset_index(drop=True)
    )
    return out


def load_portfolio(path: Path = PORTFOLIO_FILE) -> pd.DataFrame:
    """Load saved portfolio holdings from JSON."""
    if not path.exists():
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not raw:
            return pd.DataFrame(columns=PORTFOLIO_COLUMNS)
        return _normalize_df(pd.DataFrame(raw))
    except Exception:
        return pd.DataFrame(columns=PORTFOLIO_COLUMNS)


def save_portfolio(df: pd.DataFrame, path: Path = PORTFOLIO_FILE, stamp_updated: bool = True) -> pd.DataFrame:
    """Normalize and persist portfolio holdings to JSON."""
    norm = _normalize_df(df)
    if stamp_updated and not norm.empty:
        norm["updated_at"] = _now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    records = norm.to_dict(orient="records")
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return norm


def _canonical_header(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def _find_column(columns: list[str], aliases: set[str]) -> str | None:
    canon_map = {_canonical_header(c): c for c in columns}
    for alias in aliases:
        if alias in canon_map:
            return canon_map[alias]
    # Secondary match stripping dots/underscores
    stripped_aliases = {re.sub(r"[._]", "", a).strip() for a in aliases}
    for c in columns:
        key = re.sub(r"[._]", "", _canonical_header(c)).strip()
        if key in stripped_aliases:
            return c
    return None


def parse_broker_csv(raw_bytes: bytes, broker: str = "Zerodha") -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse Zerodha Console/Kite or generic broker holdings CSV with header auto-mapping."""
    raw_df = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded CSV is empty or unreadable.")

    cols = [str(c) for c in raw_df.columns]
    sym_col = _find_column(cols, _SYMBOL_ALIASES)
    qty_col = _find_column(cols, _QTY_ALIASES)
    avg_col = _find_column(cols, _AVG_PRICE_ALIASES)
    notes_col = _find_column(cols, _NOTES_ALIASES)

    missing = [
        lbl
        for lbl, col in [("Symbol/Instrument", sym_col), ("Quantity", qty_col), ("Avg Price", avg_col)]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"Could not map required column(s): {', '.join(missing)}. Detected headers: {cols}"
        )

    clean_broker = str(broker).strip() or "Zerodha"
    work = pd.DataFrame(
        {
            "broker": clean_broker,
            "symbol": raw_df[sym_col].map(normalize_nse_symbol),
            "qty": _clean_numeric(raw_df[qty_col]),
            "avg_price": _clean_numeric(raw_df[avg_col]),
            "notes": raw_df[notes_col].fillna("").astype(str).str.strip() if notes_col else "",
        }
    )
    work = work[(work["symbol"] != "") & (work["qty"].notna()) & (work["qty"] > 0)].copy()
    if work.empty:
        raise ValueError("No valid holdings with positive quantity were found in the CSV.")

    work["avg_price"] = work["avg_price"].fillna(0.0).clip(lower=0.0)
    work["_cost"] = work["qty"] * work["avg_price"]

    agg = (
        work.groupby(["broker", "symbol"], as_index=False, sort=True)
        .agg(
            qty=("qty", "sum"),
            _cost=("_cost", "sum"),
            notes=("notes", lambda s: "; ".join(dict.fromkeys(v for v in s if v))),
        )
    )
    agg["avg_price"] = (agg["_cost"] / agg["qty"]).round(2)
    agg["updated_at"] = _now_iso()
    agg = agg.drop(columns=["_cost"])

    mapping = {
        "symbol": sym_col,
        "qty": qty_col,
        "avg_price": avg_col,
        "notes": notes_col or "—",
    }
    return _normalize_df(agg, default_broker=clean_broker), mapping


def apply_portfolio_import(
    existing_df: pd.DataFrame,
    imported_df: pd.DataFrame,
    broker: str,
    mode: str,
) -> pd.DataFrame:
    """Apply 'replace_broker' or 'merge_append' import mode against existing holdings."""
    clean_broker = str(broker).strip() or "Zerodha"
    cur = _normalize_df(existing_df, default_broker=clean_broker)
    imp = _normalize_df(imported_df, default_broker=clean_broker)
    if imp.empty:
        return cur

    imp["broker"] = clean_broker
    imp["updated_at"] = _now_iso()

    if mode == "replace_broker":
        kept = cur[cur["broker"] != clean_broker].copy()
        combined = pd.concat([kept, imp], ignore_index=True)
        return _normalize_df(combined, default_broker=clean_broker)

    # Merge / Append: update matching (broker, symbol) rows and append new ones
    merged_map: dict[tuple[str, str], dict[str, object]] = {
        (str(r["broker"]), str(r["symbol"])): dict(r) for _, r in cur.iterrows()
    }
    for _, r in imp.iterrows():
        key = (str(r["broker"]), str(r["symbol"]))
        existing_row = merged_map.get(key)
        note_val = str(r["notes"]).strip() or (str(existing_row["notes"]).strip() if existing_row else "")
        merged_map[key] = {
            "broker": key[0],
            "symbol": key[1],
            "qty": float(r["qty"]),
            "avg_price": float(r["avg_price"]),
            "notes": note_val,
            "updated_at": str(r["updated_at"]),
        }
    return _normalize_df(pd.DataFrame(list(merged_map.values())), default_broker=clean_broker)


def _gh_request(url: str, gh_token: str, method: str = "GET", data: bytes | None = None, content_type: str | None = None) -> tuple[int, bytes]:
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "nse-scanner-dashboard",
    }
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read()


def download_portfolio_from_release(gh_token: str, dest: Path = PORTFOLIO_FILE) -> bool:
    """Download portfolio_holdings.json directly from GitHub Release state-v1 if present."""
    if not gh_token:
        return False
    try:
        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{RELEASE_TAG}"
        _, raw = _gh_request(api_url, gh_token)
        release = json.loads(raw.decode("utf-8"))
        asset = next((a for a in release.get("assets", []) if a.get("name") == dest.name), None)
        if asset is None:
            return False

        dl_req = urllib.request.Request(
            asset["url"],
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/octet-stream",
                "User-Agent": "nse-scanner-dashboard",
            },
        )
        with urllib.request.urlopen(dl_req, timeout=30) as resp:
            payload = resp.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return True
    except Exception:
        return False


def upload_portfolio_to_release(gh_token: str, src: Path = PORTFOLIO_FILE) -> tuple[bool, str]:
    """Upload portfolio_holdings.json to GitHub Release state-v1 (replacing prior asset)."""
    token = str(gh_token or "").strip()
    if not token:
        return (
            False,
            f"GITHUB_TOKEN is missing; cannot sync {src.name} to GitHub Release ({RELEASE_TAG}). "
            "Add a GITHUB_TOKEN with Contents read/write permission to Streamlit secrets.",
        )
    if not src.exists():
        return False, "Portfolio file does not exist to upload."

    try:
        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{RELEASE_TAG}"
        _, raw = _gh_request(api_url, token)
        release = json.loads(raw.decode("utf-8"))
        release_id = release["id"]

        for asset in release.get("assets", []):
            if asset.get("name") == src.name:
                del_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/assets/{asset['id']}"
                _gh_request(del_url, token, method="DELETE")

        upload_url = (
            f"https://uploads.github.com/repos/{GITHUB_REPO}/releases/{release_id}/assets"
            f"?name={src.name}"
        )
        _gh_request(
            upload_url,
            token,
            method="POST",
            data=src.read_bytes(),
            content_type="application/json",
        )
        return True, f"Synced {src.name} to GitHub Release ({RELEASE_TAG})."
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        if exc.code in (401, 403):
            return (
                False,
                f"GITHUB_TOKEN is invalid or lacks release-write permission for {GITHUB_REPO} "
                f"(HTTP {exc.code}): {body[:180]}",
            )
        return False, f"GitHub Release upload failed (HTTP {exc.code}): {body[:180]}"
    except Exception as exc:
        return False, f"GitHub Release upload failed: {exc}"

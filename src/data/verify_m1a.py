from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import yfinance as yf
import yaml

from src.data.nse_session import NSEClient

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "strategy_params.yaml"
PARQUET_DIR = ROOT / "data" / "parquet"
PARQUET_DIR.mkdir(parents=True, exist_ok=True)


def load_symbols() -> list[str]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["universe"]["reference_symbols"]


def fetch_yahoo_history(symbol: str, start: str = "2016-01-01") -> pd.DataFrame:
    ticker = yf.Ticker(f"{symbol}.NS")
    hist = ticker.history(start=start, auto_adjust=False, actions=True)
    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    hist["trade_date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None).dt.date
    hist["symbol"] = symbol
    rename_map = {
        "Open": "open_unadj",
        "High": "high_unadj",
        "Low": "low_unadj",
        "Close": "close_unadj",
        "Adj Close": "close_adj",
        "Volume": "volume",
        "Dividends": "yf_dividend",
        "Stock Splits": "yf_split",
    }
    hist = hist.rename(columns=rename_map)

    hist["adj_factor"] = hist["close_adj"] / hist["close_unadj"]
    for col in ["open", "high", "low", "close"]:
        hist[f"{col}_adj"] = hist[f"{col}_unadj"] * hist["adj_factor"]

    cols = [
        "symbol", "trade_date",
        "open_unadj", "high_unadj", "low_unadj", "close_unadj",
        "open_adj", "high_adj", "low_adj", "close_adj",
        "adj_factor", "volume", "yf_dividend", "yf_split",
    ]
    return hist[cols].sort_values("trade_date").reset_index(drop=True)


def audit_ohlcv(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0, "status": "EMPTY"}
    dup_dates = int(df["trade_date"].duplicated().sum())
    bad_ohlc = int(
        (
            (df["low_adj"] > df["open_adj"])
            | (df["low_adj"] > df["close_adj"])
            | (df["high_adj"] < df["open_adj"])
            | (df["high_adj"] < df["close_adj"])
        ).sum()
    )
    zero_vol = int((df["volume"] <= 0).sum())
    splits_detected = df[df["yf_split"] != 0][["trade_date", "yf_split"]].to_dict("records")
    return {
        "rows": len(df),
        "first_date": str(df["trade_date"].min()),
        "last_date": str(df["trade_date"].max()),
        "approx_weeks": round(len(df) / 5.0, 1),
        "duplicate_dates": dup_dates,
        "bad_ohlc_bars": bad_ohlc,
        "zero_volume_bars": zero_vol,
        "splits_in_feed": splits_detected,
    }


def run_milestone_1a() -> None:
    symbols = load_symbols()
    nse = NSEClient()

    print("=== 1. NSE OFFICIAL EOD BHAVCOPY & MTO DELIVERY CHECK ===")
    latest_dt, bhav, mto = nse.get_latest_available_bhavcopy()
    if bhav is None:
        print("ERROR: Could not fetch recent NSE Bhavcopy.")
        return

    print(f"Latest NSE Bhavcopy Date: {latest_dt} | Total CM Rows: {len(bhav)}")
    sub_bhav = bhav[bhav["TckrSymb"].isin(symbols)].copy()
    if mto is not None and not mto.empty:
        sub_bhav = sub_bhav.merge(
            mto, left_on=["TckrSymb", "SctySrs"], right_on=["symbol", "series"], how="left"
        )

    display_cols = [
        c for c in ["ISIN", "TckrSymb", "SctySrs", "OpnPric", "HghPric", "LwPric", "ClsPric", "TtlTradgVol", "delivery_pct"]
        if c in sub_bhav.columns
    ]
    print(sub_bhav[display_cols].to_string(index=False))

    print("\n=== 2. HISTORICAL DEPTH, QUALITY & CORPORATE ACTION AUDIT ===")
    all_frames = []
    for sym in symbols:
        df = fetch_yahoo_history(sym)
        audit = audit_ohlcv(df)
        ca = nse.fetch_corporate_actions(sym, date(2016, 1, 1), date.today())
        nse_splits_bonuses = []
        if not ca.empty and "subject" in ca.columns:
            mask = ca["subject"].str.contains("Split|Bonus|Face Value", case=False, na=False)
            nse_splits_bonuses = ca.loc[mask, ["exDate", "subject"]].to_dict("records")

        print(f"\nSymbol: {sym}")
        print(f"  History Audit : {audit}")
        print(f"  NSE Split/Bonus Actions: {nse_splits_bonuses}")

        if not df.empty:
            isin_match = sub_bhav.loc[sub_bhav["TckrSymb"] == sym, "ISIN"]
            df["isin"] = isin_match.iloc[0] if not isin_match.empty else "UNKNOWN"
            all_frames.append(df)

    if not all_frames:
        print("No historical frames collected.")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    out_file = PARQUET_DIR / "reference_daily_ohlcv.parquet"
    combined.to_parquet(out_file, index=False)

    con = duckdb.connect(str(ROOT / "data" / "scanner.duckdb"))
    con.execute(f"CREATE OR REPLACE VIEW daily_ohlcv AS SELECT * FROM read_parquet('{out_file.as_posix()}');")
    summary = con.execute(
        "SELECT symbol, isin, COUNT(*) AS bars, MIN(trade_date) AS start_dt, MAX(trade_date) AS end_dt FROM daily_ohlcv GROUP BY symbol, isin ORDER BY symbol"
    ).df()
    print("\n=== 3. DUCKDB + PARQUET STORAGE VERIFICATION ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_milestone_1a()

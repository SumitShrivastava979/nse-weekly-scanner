from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"


def fetch_symbol_daily(
    yf_ticker: str, symbol: str, isin: str, start: str = "2016-01-01"
) -> pd.DataFrame:
    hist = yf.Ticker(yf_ticker).history(start=start, auto_adjust=False, actions=True)
    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    dt = pd.to_datetime(hist["Date"])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    hist["trade_date"] = dt.dt.date
    hist["symbol"] = symbol
    hist["isin"] = isin

    # Note: In yfinance auto_adjust=False, Open/High/Low/Close are split-adjusted (dividend-unadjusted),
    # matching TradingView's default NSE adjustment setting. Adj Close adds dividend adjustment.
    hist = hist.rename(
        columns={
            "Open": "open_unadj",
            "High": "high_unadj",
            "Low": "low_unadj",
            "Close": "close_unadj",
            "Adj Close": "close_adj",
            "Volume": "volume",
            "Dividends": "yf_dividend",
            "Stock Splits": "yf_split",
        }
    )

    hist["adj_factor"] = hist["close_adj"] / hist["close_unadj"]
    for col in ["open", "high", "low", "close"]:
        hist[f"{col}_adj"] = hist[f"{col}_unadj"] * hist["adj_factor"]
        hist[f"{col}_split_adj"] = hist[f"{col}_unadj"]

    cols = [
        "symbol", "isin", "trade_date",
        "open_unadj", "high_unadj", "low_unadj", "close_unadj",
        "open_split_adj", "high_split_adj", "low_split_adj", "close_split_adj",
        "open_adj", "high_adj", "low_adj", "close_adj",
        "adj_factor", "volume", "yf_dividend", "yf_split",
    ]
    return hist[cols].sort_values("trade_date").reset_index(drop=True)


def update_case_study_parquet() -> None:
    if PARQUET_FILE.exists():
        existing = pd.read_parquet(PARQUET_FILE)
        for col in ["open", "high", "low", "close"]:
            if f"{col}_split_adj" not in existing.columns:
                existing[f"{col}_split_adj"] = existing[f"{col}_unadj"]
        existing = existing[existing["symbol"] != "NIFTY50"].copy()
    else:
        existing = pd.DataFrame()

    print("Fetching NIFTY50 (^NSEI) daily history from 2016-01-01...")
    nifty = fetch_symbol_daily("^NSEI", symbol="NIFTY50", isin="IDX_NIFTY50", start="2016-01-01")
    if nifty.empty:
        print("WARNING: Could not fetch ^NSEI from yfinance.")
        return

    combined = pd.concat([existing, nifty], ignore_index=True)
    combined = combined.drop_duplicates(subset=["isin", "trade_date"]).sort_values(["symbol", "trade_date"])
    combined.to_parquet(PARQUET_FILE, index=False)
    print(f"Updated {PARQUET_FILE.name}:")
    summary = (
        combined.groupby(["symbol", "isin"])
        .agg(bars=("trade_date", "count"), start_dt=("trade_date", "min"), end_dt=("trade_date", "max"))
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    update_case_study_parquet()

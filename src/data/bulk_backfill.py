from __future__ import annotations

import argparse
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "data" / "parquet"
UNIVERSE_FILE = PARQUET_DIR / "universe_master.parquet"
DAILY_BY_ISIN_DIR = PARQUET_DIR / "daily_by_isin"
DAILY_BY_ISIN_DIR.mkdir(parents=True, exist_ok=True)


class HistoricalDataProvider(ABC):
    @abstractmethod
    def fetch_daily(self, symbol: str, isin: str, start: str) -> pd.DataFrame:
        raise NotImplementedError


class YahooHistoricalProvider(HistoricalDataProvider):
    def fetch_daily(self, symbol: str, isin: str, start: str = "2016-01-01") -> pd.DataFrame:
        hist = yf.Ticker(f"{symbol}.NS").history(start=start, auto_adjust=False, actions=True)
        if hist.empty:
            return pd.DataFrame()

        hist = hist.reset_index()
        dt = pd.to_datetime(hist["Date"])
        if dt.dt.tz is not None:
            dt = dt.dt.tz_localize(None)
        hist["trade_date"] = dt.dt.date
        hist["symbol"] = symbol
        hist["isin"] = isin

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
        return hist[cols].drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)


def select_stratified_sample(master: pd.DataFrame, total_stocks: int = 100) -> pd.DataFrame:
    """
    Selects a stratified multi-cap sample across Q1_LARGE, Q2_MID, Q3_SMALL, and Q4_MICRO
    so hypothesis testing is never biased toward Nifty 50 survivors alone.
    """
    eq = master[master["is_eq_series"]].copy()
    per_tier = max(1, total_stocks // 4)
    chunks = []
    for tier in ["Q1_LARGE", "Q2_MID", "Q3_SMALL", "Q4_MICRO"]:
        sub = eq[eq["liquidity_tier"] == tier]
        take = min(len(sub), per_tier)
        if take > 0:
            chunks.append(sub.sample(n=take, random_state=42))
    sample_df = pd.concat(chunks, ignore_index=True)

    # Always ensure MACPOWER and SAMBHV are included in the validation sample
    must_have = eq[eq["symbol"].isin(["MACPOWER", "SAMBHV"])]
    sample_df = pd.concat([must_have, sample_df], ignore_index=True).drop_duplicates(subset=["ISIN"])
    return sample_df.head(total_stocks).reset_index(drop=True)


def run_backfill(
    sample_size: int | None = 100,
    start_date: str = "2016-01-01",
    pause_seconds: float = 0.35,
    force_refresh: bool = False,
) -> None:
    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError("Run `python -m src.data.universe_master` first.")

    master = pd.read_parquet(UNIVERSE_FILE)
    if sample_size is not None:
        targets = select_stratified_sample(master, total_stocks=sample_size)
        print(f"Selected stratified sample of {len(targets)} EQ stocks across all 4 liquidity tiers.")
    else:
        targets = master[master["is_research_universe"]].copy().reset_index(drop=True)
        print(f"Selected FULL NSE Research Universe: {len(targets)} stocks.")

    provider = YahooHistoricalProvider()
    downloaded, skipped, failed = 0, 0, 0

    for idx, row in targets.iterrows():
        isin = str(row["ISIN"])
        sym = str(row["symbol"])
        out_path = DAILY_BY_ISIN_DIR / f"{isin}.parquet"

        if out_path.exists() and not force_refresh:
            skipped += 1
            continue

        try:
            df = provider.fetch_daily(sym, isin, start=start_date)
            if df.empty:
                failed += 1
                print(f"[{idx + 1}/{len(targets)}] EMPTY  {sym} ({isin})")
            else:
                df.to_parquet(out_path, index=False)
                downloaded += 1
                if downloaded % 10 == 0 or downloaded <= 5:
                    print(
                        f"[{idx + 1}/{len(targets)}] SAVED  {sym:<14} ({isin}) | "
                        f"bars={len(df):<4} | {df['trade_date'].min()} -> {df['trade_date'].max()}"
                    )
        except Exception as exc:
            failed += 1
            print(f"[{idx + 1}/{len(targets)}] ERROR  {sym} ({isin}): {exc}")

        time.sleep(pause_seconds)

    print(
        f"\nBackfill batch finished | Downloaded: {downloaded} | "
        f"Already Cached (Resumed): {skipped} | Empty/Failed: {failed}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NSE ISIN-indexed historical backfill")
    parser.add_argument("--sample", type=int, default=100, help="Stratified sample size (use 0 for full universe)")
    parser.add_argument("--start", type=str, default="2016-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="Re-download existing ISIN parquet files")
    args = parser.parse_args()

    sz = None if args.sample == 0 else args.sample
    run_backfill(sample_size=sz, start_date=args.start, force_refresh=args.force)

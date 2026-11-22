from __future__ import annotations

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

from __future__ import annotations

import io
import time
import zipfile
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import requests
from curl_cffi import requests as cffi_requests


class NSEClient:
    BASE_URL = "https://www.nseindia.com"
    ARCHIVE_URL = "https://nsearchives.nseindia.com"

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }

    def __init__(self, pause_seconds: float = 1.0) -> None:
        self.archive_session = requests.Session()
        self.archive_session.headers.update(self.HEADERS)
        self.api_session = cffi_requests.Session(impersonate="chrome")
        self.api_session.headers.update(self.HEADERS)
        self.pause_seconds = pause_seconds
        self._warmed = False

    def warm_up(self) -> None:
        if self._warmed:
            return
        resp = self.api_session.get(self.BASE_URL, timeout=10)
        resp.raise_for_status()
        time.sleep(self.pause_seconds)
        self._warmed = True

    def fetch_udiff_bhavcopy(self, trade_date: date) -> Optional[pd.DataFrame]:
        ymd = trade_date.strftime("%Y%m%d")
        url = f"{self.ARCHIVE_URL}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
        resp = self.archive_session.get(url, timeout=15)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return None
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f)

        df.columns = [c.strip() for c in df.columns]
        if "Sgmt" in df.columns:
            df = df[df["Sgmt"].astype(str).str.strip() == "CM"].copy()
        return df

    def fetch_mto_delivery(self, trade_date: date) -> Optional[pd.DataFrame]:
        dmy = trade_date.strftime("%d%m%Y")
        url = f"{self.ARCHIVE_URL}/archives/equities/mto/MTO_{dmy}.DAT"
        resp = self.archive_session.get(url, timeout=15)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        records = []
        for line in resp.text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7 and parts[0] == "20":
                records.append(
                    {
                        "symbol": parts[2],
                        "series": parts[3],
                        "traded_qty": int(parts[4]),
                        "deliverable_qty": int(parts[5]),
                        "delivery_pct": float(parts[6]),
                    }
                )
        return pd.DataFrame(records) if records else None

    def fetch_corporate_actions(
        self, symbol: str, from_date: date, to_date: date
    ) -> pd.DataFrame:
        try:
            self.warm_up()
            url = f"{self.BASE_URL}/api/corporates-corporateActions"
            params = {
                "index": "equities",
                "symbol": symbol.upper(),
                "from_date": from_date.strftime("%d-%m-%Y"),
                "to_date": to_date.strftime("%d-%m-%Y"),
            }
            resp = self.api_session.get(url, params=params, timeout=10)
            time.sleep(self.pause_seconds)
            if resp.status_code != 200:
                return pd.DataFrame()
            payload = resp.json()
            return pd.DataFrame(payload) if isinstance(payload, list) else pd.DataFrame()
        except Exception as exc:
            print(f"  [WARN] Corporate actions API skipped for {symbol}: {exc}")
            return pd.DataFrame()

    def get_latest_available_bhavcopy(
        self, max_lookback_days: int = 7
    ) -> tuple[Optional[date], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        cursor = date.today()
        for _ in range(max_lookback_days):
            print(f"Checking Bhavcopy for {cursor}...")
            bhav = self.fetch_udiff_bhavcopy(cursor)
            if bhav is not None and not bhav.empty:
                mto = self.fetch_mto_delivery(cursor)
                return cursor, bhav, mto
            cursor -= timedelta(days=1)
        return None, None, None

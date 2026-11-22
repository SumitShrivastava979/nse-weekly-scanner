from __future__ import annotations

import pandas as pd


def _resolve_ohlc_columns(df: pd.DataFrame, price_mode: str) -> tuple[str, str, str, str]:
    """
    Maps requested price_mode to DataFrame columns while preserving Milestone 1B compatibility:
      - "split_only": split/bonus adjusted, dividend unadjusted (matches TradingView default)
      - "adj": total-return adjusted (splits + dividends, legacy Milestone 1A/1B column naming)
      - "unadj": unadjusted / raw columns
    """
    if price_mode == "split_only":
        if "close_split_adj" in df.columns:
            return "open_split_adj", "high_split_adj", "low_split_adj", "close_split_adj"
        # In yfinance auto_adjust=False, Open/High/Low/Close are already split-adjusted (dividend unadjusted)
        return "open_unadj", "high_unadj", "low_unadj", "close_unadj"
    return f"open_{price_mode}", f"high_{price_mode}", f"low_{price_mode}", f"close_{price_mode}"


def build_weekly_candles(
    daily_df: pd.DataFrame,
    price_mode: str = "split_only",
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Aggregates daily OHLCV into weekly bars keyed by canonical calendar-week Monday (`week_start`),
    matching TradingView weekly bar labels even on Monday holidays.
    Preserves `actual_first_trade_date`, `week_end`, and `is_confirmed`.
    """
    df = daily_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if df["trade_date"].dt.tz is not None:
        df["trade_date"] = df["trade_date"].dt.tz_localize(None)
    df = df.sort_values("trade_date").reset_index(drop=True)

    # Canonical Monday of each trading date's calendar week (Mon=0 .. Sun=6)
    df["week_start"] = df["trade_date"] - pd.to_timedelta(df["trade_date"].dt.day_of_week, unit="D")
    iso = df["week_start"].dt.isocalendar()
    df["week_id"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    df["true_week_last_date"] = df.groupby("week_start")["trade_date"].transform("max")

    if as_of_date is not None:
        cutoff = pd.to_datetime(as_of_date)
        df = df[df["trade_date"] <= cutoff].copy()
        if df.empty:
            return pd.DataFrame()

    o_col, h_col, l_col, c_col = _resolve_ohlc_columns(df, price_mode)

    weekly = (
        df.groupby("week_start", sort=True)
        .agg(
            week_id=("week_id", "first"),
            symbol=("symbol", "first"),
            isin=("isin", "first"),
            actual_first_trade_date=("trade_date", "min"),
            week_end=("trade_date", "max"),
            true_week_last_date=("true_week_last_date", "first"),
            trading_days=("trade_date", "count"),
            open=(o_col, "first"),
            high=(h_col, "max"),
            low=(l_col, "min"),
            close=(c_col, "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
    )

    weekly["is_confirmed"] = weekly["week_end"] >= weekly["true_week_last_date"]
    return weekly

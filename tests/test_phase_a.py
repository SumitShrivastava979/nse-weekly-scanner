from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.core.indicators import compute_custom_supertrend, pine_atr, pine_rma, pine_rsi
from src.core.structure_engine import build_market_structure
from src.core.weekly_candles import build_weekly_candles
from src.core.zone_registry import ZoneRecord, build_zone_history
from src.scanner.event_engine import detect_events
from src.scanner.position_manager import HoldingProfile, evaluate_position_and_brief

ROOT = Path(__file__).resolve().parents[1]
PARQUET_FILE = ROOT / "data" / "parquet" / "reference_daily_ohlcv.parquet"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"
CASE_FILE = ROOT / "tests" / "case_library.yaml"


def _make_synthetic_daily(closes: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "symbol": "SYNTH",
            "isin": "SYNTH_ISIN",
            "trade_date": dates,
            "open_unadj": c * 0.995,
            "high_unadj": c * 1.015,
            "low_unadj": c * 0.985,
            "close_unadj": c,
            "open_split_adj": c * 0.995,
            "high_split_adj": c * 1.015,
            "low_split_adj": c * 0.985,
            "close_split_adj": c,
            "open_adj": c * 0.995,
            "high_adj": c * 1.015,
            "low_adj": c * 0.985,
            "close_adj": c,
            "volume": 100000,
        }
    )


class TestPhaseA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cls.params = yaml.safe_load(f)

    def test_01_monday_week_start_on_holiday_week(self) -> None:
        # 2026-03-02 is Monday; simulate Monday holiday so first trading day is Tuesday 2026-03-03
        dates = pd.to_datetime(["2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"])
        df = pd.DataFrame(
            {
                "symbol": "TEST",
                "isin": "INE_TEST",
                "trade_date": dates,
                "open_split_adj": [100, 102, 101, 103],
                "high_split_adj": [103, 105, 104, 106],
                "low_split_adj": [99, 101, 100, 102],
                "close_split_adj": [102, 101, 103, 105],
                "volume": [10, 20, 30, 40],
            }
        )
        wk = build_weekly_candles(df, price_mode="split_only")
        self.assertEqual(len(wk), 1)
        self.assertEqual(str(wk.iloc[0]["week_start"].date()), "2026-03-02")
        self.assertEqual(str(wk.iloc[0]["actual_first_trade_date"].date()), "2026-03-03")
        self.assertEqual(str(wk.iloc[0]["week_end"].date()), "2026-03-06")
        self.assertTrue(bool(wk.iloc[0]["is_confirmed"]))

    def test_02_pine_rma_sma_seeding_regression(self) -> None:
        arr = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        r = pine_rma(arr, 3)
        self.assertTrue(np.isnan(r[0]) and np.isnan(r[1]))
        self.assertAlmostEqual(r[2], 20.0, places=6)
        self.assertAlmostEqual(r[3], (40.0 / 3.0) + (2.0 / 3.0) * 20.0, places=6)

    def test_03_zone_lifecycle_candidate_before_confirmed_flip(self) -> None:
        # Construct weekly structure directly to verify strict Zone Lifecycle (Condition 3)
        dates = pd.date_range("2025-01-06", periods=10, freq="W-MON")
        # Bars 0..2: RSI_7 > 70 (3 consecutive) -> FORMING SZ [100..110]
        # Bar 3: RSI_7 drops -> ACTIVE SZ [100..110]
        # Bar 4: Closes at 115 (> 110) -> BROKEN_CANDIDATE_FLIP (NOT CONFIRMED_FLIPPED!)
        # Bar 5: Pulls back low=108, closes 114 -> CONFIRMED_FLIPPED
        df = pd.DataFrame(
            {
                "symbol": "SYNTH",
                "isin": "SYNTH_Z",
                "week_start": dates,
                "week_end": dates + pd.Timedelta(days=4),
                "is_confirmed": True,
                "open": [100, 102, 105, 104, 108, 113, 114, 115, 116, 117],
                "high": [105, 108, 110, 106, 116, 116, 118, 119, 120, 121],
                "low":  [98,  100, 100, 99,  107, 108, 113, 114, 115, 116],
                "close":[104, 107, 109, 102, 115, 114, 117, 118, 119, 120],
                "atr_14": [4.0] * 10,
                "rsi_7": [75.0, 78.0, 80.0, 60.0, 65.0, 62.0, 64.0, 66.0, 67.0, 68.0],
            }
        )
        _, snaps = build_zone_history(df, rsi_lengths=[7], ob=70.0, os_level=30.0, confirm_bars=3)
        self.assertEqual(snaps[2][0].state, "FORMING")
        self.assertEqual(snaps[3][0].state, "ACTIVE")
        self.assertEqual(snaps[4][0].state, "BROKEN_CANDIDATE_FLIP")
        self.assertEqual(snaps[4][0].current_role, "CANDIDATE_DEMAND")
        self.assertEqual(snaps[5][0].state, "CONFIRMED_FLIPPED")
        self.assertEqual(snaps[5][0].current_role, "CONFIRMED_DEMAND")

    def test_04_simultaneous_multi_zone_event_keys_and_policy_modes(self) -> None:
        # Two distinct active supply zones touched in the same week must produce 2 distinct event_ids
        dates = pd.date_range("2025-01-06", periods=3, freq="W-MON")
        df = pd.DataFrame(
            {
                "symbol": "SYNTH",
                "isin": "SYNTH_EV",
                "week_start": dates,
                "week_end": dates + pd.Timedelta(days=4),
                "is_confirmed": [True, True, True],
                "open": [100.0, 109.0, 112.0],
                "high": [104.0, 111.0, 115.0],
                "low":  [98.0,  99.0,  97.0],
                "close":[103.0, 100.0, 98.0],
                "atr_14": [5.0, 5.0, 5.0],
                "st_7_trend": [1, 1, 1],
                "st_7_line": [90.0, 91.0, 92.0],
                "st_10_trend": [1, 1, 1],
                "st_10_line": [88.0, 89.0, 90.0],
                "st_regime": ["Buy/Buy", "Buy/Buy", "Buy/Buy"],
                "Y_P": [101.0, 101.0, 101.0],
            }
        )
        z1 = ZoneRecord("SZ_R7_2024-06-03", "SYNTH_EV", "SYNTH", 7, "RSI_SUPPLY", "SUPPLY", "ACTIVE", 105.0, 112.0, "2024-06-03", "2024-06-07")
        z2 = ZoneRecord("SZ_R14_2024-08-05", "SYNTH_EV", "SYNTH", 14, "RSI_SUPPLY", "SUPPLY", "ACTIVE", 106.0, 114.0, "2024-08-05", "2024-08-09")
        snaps = [[z1, z2], [z1, z2], [z1, z2]]
        evs = detect_events(df, snaps, self.params)
        # Week 2 (2025-01-13): high=111 enters both zones without piercing highs -> 2 distinct SUPPLY_REJECTION events
        rej = [e for e in evs if e.event_type == "SUPPLY_REJECTION" and e.week_start == "2025-01-13"]
        self.assertEqual(len(rej), 2)
        self.assertNotEqual(rej[0].event_id, rej[1].event_id)
        # Week 3 (2025-01-20): high=115 pierces above both zone highs -> 2 distinct FAILED_BREAKOUT events
        fb = [e for e in evs if e.event_type == "FAILED_BREAKOUT" and e.week_start == "2025-01-20"]
        self.assertEqual(len(fb), 2)
        self.assertNotEqual(fb[0].event_id, fb[1].event_id)

        # Policy differentiation: TACTICAL -> EXIT_REVIEW, LONG_TERM -> RESISTANCE_WARNING
        tac = evaluate_position_and_brief(HoldingProfile("SYNTH_EV", "SYNTH", "TACTICAL", True), df.iloc[-1], [z1, z2], rej)
        lt = evaluate_position_and_brief(HoldingProfile("SYNTH_EV", "SYNTH", "LONG_TERM", True), df.iloc[-1], [z1, z2], rej)
        self.assertEqual(tac["action"], "EXIT_REVIEW")
        self.assertEqual(lt["action"], "RESISTANCE_WARNING")

    def test_05_zero_lookahead_truncation_invariance(self) -> None:
        # Generate 120 business days (~24 weeks) and verify truncating at week 18 produces
        # bit-for-bit identical indicators, pivots, and zones at week 18 as the full 24-week run.
        rng = np.random.default_rng(42)
        closes = list(100.0 + np.cumsum(rng.normal(0.1, 1.5, size=140)))
        daily = _make_synthetic_daily(closes, start="2025-01-01")

        full_struct = build_market_structure(daily, price_mode="split_only")
        _, full_snaps = build_zone_history(full_struct)

        cutoff_bar_idx = 18
        cutoff_date = full_struct.iloc[cutoff_bar_idx]["week_end"]
        trunc_struct = build_market_structure(daily, price_mode="split_only", as_of_date=cutoff_date)
        _, trunc_snaps = build_zone_history(trunc_struct)

        self.assertEqual(len(trunc_struct), cutoff_bar_idx + 1)
        for col in ["close", "st_7_line", "st_10_line", "rsi_7", "rsi_14", "M_P", "Q_P"]:
            v_full = full_struct.iloc[cutoff_bar_idx][col]
            v_trunc = trunc_struct.iloc[-1][col]
            if pd.isna(v_full):
                self.assertTrue(pd.isna(v_trunc))
            else:
                self.assertAlmostEqual(float(v_full), float(v_trunc), places=8, msg=f"Lookahead drift in {col}")

        self.assertEqual(
            [(z.zone_id, z.state, z.zone_low, z.zone_high) for z in full_snaps[cutoff_bar_idx]],
            [(z.zone_id, z.state, z.zone_low, z.zone_high) for z in trunc_snaps[-1]],
        )

    def test_06_real_case_studies_and_yaml_schema(self) -> None:
        with open(CASE_FILE, "r", encoding="utf-8") as f:
            lib = yaml.safe_load(f)
        self.assertGreaterEqual(len(lib["cases"]), 4)
        if not PARQUET_FILE.exists():
            self.skipTest("reference_daily_ohlcv.parquet not present")
        daily = pd.read_parquet(PARQUET_FILE)

        # Verify SAMBHV RSI(7) captures demand zone while W_EMA_200 remains unready
        if "SAMBHV" in daily["symbol"].values:
            s_df = build_market_structure(daily[daily["symbol"] == "SAMBHV"], price_mode="split_only")
            s_zones, _ = build_zone_history(s_df, rsi_lengths=[7, 14, 21, 28])
            self.assertFalse(bool(s_df["W_EMA_200_ready"].iloc[-1]))
            self.assertTrue(bool(s_df["W_EMA_63_ready"].iloc[-1]))
            r7_dz = [z for z in s_zones if z.origin_type == "RSI_DEMAND" and z.rsi_length == 7]
            self.assertGreaterEqual(len(r7_dz), 1, "Expected RSI(7) demand zone on SAMBHV")

        # Verify MACPOWER regime, ST ordering, and ~1% Yahoo-vs-TradingView feed tolerance
        if "MACPOWER" in daily["symbol"].values:
            m_df = build_market_structure(daily[daily["symbol"] == "MACPOWER"], price_mode="split_only")
            last = m_df.iloc[-1]
            self.assertEqual(str(last["st_regime"]), "Buy/Buy")
            self.assertGreater(float(last["st_10_line"]), float(last["st_7_line"]))
            self.assertAlmostEqual(float(last["st_7_line"]), 1527.8, delta=20.0)
            self.assertAlmostEqual(float(last["st_10_line"]), 1576.5, delta=20.0)


if __name__ == "__main__":
    unittest.main()

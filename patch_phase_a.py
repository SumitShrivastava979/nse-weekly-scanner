from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 1. Fix Pandas 3.1 .dt.day_of_week warning in weekly_candles.py
wc_path = ROOT / "src" / "core" / "weekly_candles.py"
wc_text = wc_path.read_text(encoding="utf-8").replace(".dt.weekday", ".dt.day_of_week")
wc_path.write_text(wc_text, encoding="utf-8")

# 2. Update test_04 (verify both SUPPLY_REJECTION and FAILED_BREAKOUT across 2 simultaneous zones)
#    and test_06 (verify MACPOWER regime, ordering, and feed-tolerance bounds)
test_path = ROOT / "tests" / "test_phase_a.py"
test_text = test_path.read_text(encoding="utf-8")

old_t4 = '''        # Two distinct active supply zones touched in the same week must produce 2 distinct event_ids
        dates = pd.date_range("2025-01-06", periods=3, freq="W-MON")
        df = pd.DataFrame(
            {
                "symbol": "SYNTH",
                "isin": "SYNTH_EV",
                "week_start": dates,
                "week_end": dates + pd.Timedelta(days=4),
                "is_confirmed": [True, True, True],
                "open": [100.0, 105.0, 112.0],
                "high": [104.0, 108.0, 115.0],
                "low":  [98.0,  102.0, 97.0],
                "close":[103.0, 104.0, 98.0],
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
        rej = [e for e in evs if e.event_type == "SUPPLY_REJECTION" and e.week_start == "2025-01-20"]
        self.assertEqual(len(rej), 2)
        self.assertNotEqual(rej[0].event_id, rej[1].event_id)'''

new_t4 = '''        # Two distinct active supply zones touched in the same week must produce 2 distinct event_ids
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
        self.assertNotEqual(fb[0].event_id, fb[1].event_id)'''

old_t6_end = '''        # Verify MACPOWER split_only ST lines match TradingView closely (within 1.5 rupees)
        if "MACPOWER" in daily["symbol"].values:
            m_df = build_market_structure(daily[daily["symbol"] == "MACPOWER"], price_mode="split_only")
            last = m_df.iloc[-1]
            self.assertAlmostEqual(float(last["st_7_line"]), 1527.8, delta=2.0)
            self.assertAlmostEqual(float(last["st_10_line"]), 1576.5, delta=2.0)'''

new_t6_end = '''        # Verify MACPOWER regime, ST ordering, and ~1% Yahoo-vs-TradingView feed tolerance
        if "MACPOWER" in daily["symbol"].values:
            m_df = build_market_structure(daily[daily["symbol"] == "MACPOWER"], price_mode="split_only")
            last = m_df.iloc[-1]
            self.assertEqual(str(last["st_regime"]), "Buy/Buy")
            self.assertGreater(float(last["st_10_line"]), float(last["st_7_line"]))
            self.assertAlmostEqual(float(last["st_7_line"]), 1527.8, delta=20.0)
            self.assertAlmostEqual(float(last["st_10_line"]), 1576.5, delta=20.0)'''

assert old_t4 in test_text and old_t6_end in test_text, "Target snippet not found"
test_text = test_text.replace(old_t4, new_t4).replace(old_t6_end, new_t6_end)
test_path.write_text(test_text, encoding="utf-8")
print("Patched weekly_candles.py and test_phase_a.py successfully.")
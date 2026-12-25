"""Unit tests for closed-candle pattern detection, no look-ahead bias, and confluence scoring."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from data_feed import CatalystInfo, PivotLevels
from signals import detect_candle_structure, evaluate_confluence, filter_closed_candles

IST = timezone(timedelta(hours=5, minutes=30))


def _make_bars(rows):
    start = datetime(2026, 12, 18, 9, 15, tzinfo=IST)
    data = []
    for i, (o, h, l, c, v, closed) in enumerate(rows):
        data.append(
            {
                "timestamp": start + timedelta(minutes=5 * i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "is_closed": closed,
            }
        )
    return pd.DataFrame(data)


def test_no_lookahead_bias_ignores_forming_candle():
    # Closed bars are flat/bearish; the LAST forming bar (is_closed=False) is a huge bullish breakout
    rows = [
        (100.0, 101.0, 99.5, 100.2, 1000, True),
        (100.2, 100.5, 99.8, 100.0, 1000, True),
        (100.0, 100.2, 99.0, 99.5, 1000, True),
        (99.5, 100.0, 99.0, 99.3, 1000, True),
        (99.3, 99.6, 98.8, 99.0, 1000, True),  # last closed bar is bearish
        (99.0, 110.0, 98.9, 109.5, 50000, False),  # forming candle must be ignored
    ]
    df = _make_bars(rows)
    closed = filter_closed_candles(df)
    assert len(closed) == 5
    assert float(closed.iloc[-1]["close"]) == 99.0

    ok, pattern = detect_candle_structure(df, "LONG")
    assert ok is False
    assert pattern == "NONE"


def test_bullish_and_bearish_engulfing_patterns():
    # Bullish engulfing on closed candles
    bull_df = _make_bars(
        [
            (102.0, 102.5, 100.0, 100.5, 1000, True),  # bearish
            (100.2, 103.5, 100.0, 103.2, 1500, True),  # bullish engulfing
        ]
    )
    ok_bull, pat_bull = detect_candle_structure(bull_df, "LONG")
    assert ok_bull is True
    assert pat_bull == "BULLISH_ENGULFING"

    # Bearish engulfing on closed candles
    bear_df = _make_bars(
        [
            (100.0, 102.0, 99.8, 101.8, 1000, True),  # bullish
            (102.0, 102.2, 99.0, 99.2, 1500, True),  # bearish engulfing
        ]
    )
    ok_bear, pat_bear = detect_candle_structure(bear_df, "SHORT")
    assert ok_bear is True
    assert pat_bear == "BEARISH_ENGULFING"


def test_hammer_and_shooting_star():
    hammer_df = _make_bars(
        [
            (101.0, 101.5, 100.0, 100.5, 1000, True),
            (100.4, 100.6, 97.0, 100.5, 1200, True),  # tiny body at top, long lower wick
        ]
    )
    ok_h, pat_h = detect_candle_structure(hammer_df, "LONG")
    assert ok_h is True
    assert pat_h == "HAMMER"

    star_df = _make_bars(
        [
            (100.0, 101.0, 99.5, 100.8, 1000, True),
            (100.8, 104.0, 100.5, 100.7, 1200, True),  # tiny body at bottom, long upper wick
        ]
    )
    ok_s, pat_s = detect_candle_structure(star_df, "SHORT")
    assert ok_s is True
    assert pat_s == "SHOOTING_STAR"


def test_confluence_scoring_long_and_short():
    # Build 12 closed bars trending UP for LONG 100/100 score
    long_rows = [
        (100 + i * 0.5, 100.8 + i * 0.5, 99.8 + i * 0.5, 100.6 + i * 0.5, 1000, True)
        for i in range(11)
    ]
    long_rows.append((105.5, 108.2, 105.3, 108.0, 2500, True))  # strong body + vol spike
    long_df = _make_bars(long_rows)

    cat = CatalystInfo("TCS", "IT", True, "EARNINGS", "Beat", days_since_event=2)
    piv = PivotLevels.from_prev_day(106.0, 99.0, 102.0)

    long_conf = evaluate_confluence(
        symbol="TCS",
        df=long_df,
        direction="LONG",
        catalyst=cat,
        pivots=piv,
        resistance=107.0,
        confirming_peers=["INFY"],
    )
    assert long_conf.total_score == 100
    assert long_conf.trend == "UP"

    # Build 12 closed bars trending DOWN for SHORT 100/100 score
    short_rows = [
        (120 - i * 0.5, 120.3 - i * 0.5, 119.2 - i * 0.5, 119.4 - i * 0.5, 1000, True)
        for i in range(11)
    ]
    short_rows.append((114.5, 114.7, 111.8, 112.0, 2600, True))
    short_df = _make_bars(short_rows)

    short_conf = evaluate_confluence(
        symbol="TCS",
        df=short_df,
        direction="SHORT",
        catalyst=cat,
        pivots=piv,
        support=113.0,
        confirming_peers=["INFY"],
    )
    assert short_conf.total_score == 100
    assert short_conf.trend == "DOWN"

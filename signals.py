"""Technical indicators, closed-candle pattern detection, and Multi-Factor Confluence Engine.

Strict engineering invariant:
- NO LOOK-AHEAD BIAS: all candle patterns, indicators, volume ratios, and breakout
  confirmations are computed exclusively on CLOSED candles (`is_closed == True`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from config import settings
from data_feed import CatalystInfo, PivotLevels


Direction = Literal["LONG", "SHORT"]
TrendState = Literal["UP", "DOWN", "CHOP"]


@dataclass
class ConfluenceBreakdown:
    """Detailed 0-100 multi-factor confluence score breakdown."""

    symbol: str
    direction: Direction
    total_score: int
    catalyst_pts: int
    breakout_volume_pts: int
    candle_structure_pts: int
    trend_alignment_pts: int
    graph_peer_pts: int
    trend: TrendState
    pattern_name: str
    volume_ratio: float
    ema9: float
    ema21: float
    vwap: float
    entry: float
    stop_loss: float
    target: float
    rr_ratio: float
    confirming_peers: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def filter_closed_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Return only closed candles to strictly prevent look-ahead bias."""
    if df.empty:
        return df.copy()
    if "is_closed" in df.columns:
        closed = df[df["is_closed"] == True].copy()  # noqa: E712
    else:
        closed = df.copy()
    return closed.reset_index(drop=True)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute EMA 9, EMA 21, and intraday VWAP on closed candles."""
    closed = filter_closed_candles(df)
    if closed.empty:
        return closed

    closed["ema9"] = closed["close"].ewm(span=9, adjust=False).mean()
    closed["ema21"] = closed["close"].ewm(span=21, adjust=False).mean()

    typical_price = (closed["high"] + closed["low"] + closed["close"]) / 3.0
    cum_vol = closed["volume"].cumsum().replace(0, np.nan)
    closed["vwap"] = (typical_price * closed["volume"]).cumsum() / cum_vol
    closed["vwap"] = closed["vwap"].ffill().fillna(closed["close"])

    # RSI(14) and ATR(14) on closed candles
    delta = closed["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    rs = gain / loss
    closed["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    tr = pd.concat(
        [
            closed["high"] - closed["low"],
            (closed["high"] - closed["close"].shift(1)).abs(),
            (closed["low"] - closed["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    closed["atr14"] = tr.rolling(14, min_periods=1).mean()
    return closed


def classify_trend(last_row: pd.Series) -> TrendState:
    """Classify intraday trend using EMA 9, EMA 21, and VWAP."""
    close = float(last_row["close"])
    ema9 = float(last_row["ema9"])
    ema21 = float(last_row["ema21"])
    vwap = float(last_row["vwap"])

    if close > ema9 > ema21 and close > vwap:
        return "UP"
    if close < ema9 < ema21 and close < vwap:
        return "DOWN"
    return "CHOP"


def detect_candle_structure(
    df: pd.DataFrame, direction: Direction
) -> Tuple[bool, str]:
    """Detect closed-candle structure for LONG or SHORT setups.

    Evaluates ONLY the last two closed candles (never any forming candle):
    - Bullish / Bearish Engulfing
    - Hammer / Shooting Star
    - Strong directional body (> 55% of total high-low range)
    """
    closed = filter_closed_candles(df)
    if len(closed) < 2:
        return False, "INSUFFICIENT_BARS"

    prev = closed.iloc[-2]
    curr = closed.iloc[-1]

    o, h, l, c = float(curr["open"]), float(curr["high"]), float(curr["low"]), float(curr["close"])
    po, pc = float(prev["open"]), float(prev["close"])

    total_range = max(h - l, 1e-9)
    body = abs(c - o)
    body_pct = body / total_range
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    if direction == "LONG":
        # Bullish Engulfing
        if pc < po and c > o and c >= po and o <= pc and body > abs(pc - po):
            return True, "BULLISH_ENGULFING"
        # Hammer (small body near top, long lower wick >= 2x body, minimal upper wick)
        if body_pct <= 0.40 and lower_wick >= 2.0 * max(body, 1e-6) and upper_wick <= max(body, 0.15 * total_range):
            return True, "HAMMER"
        # Strong Bullish Body > 55%
        if c > o and body_pct > 0.55:
            return True, "STRONG_BULLISH_BODY"
        return False, "NONE"

    # SHORT
    # Bearish Engulfing
    if pc > po and c < o and c <= po and o >= pc and body > abs(pc - po):
        return True, "BEARISH_ENGULFING"
    # Shooting Star (small body near bottom, long upper wick >= 2x body, minimal lower wick)
    if body_pct <= 0.40 and upper_wick >= 2.0 * max(body, 1e-6) and lower_wick <= max(body, 0.15 * total_range):
        return True, "SHOOTING_STAR"
    # Strong Bearish Body > 55%
    if c < o and body_pct > 0.55:
        return True, "STRONG_BEARISH_BODY"
    return False, "NONE"


def evaluate_confluence(
    symbol: str,
    df: pd.DataFrame,
    direction: Direction,
    catalyst: Optional[CatalystInfo] = None,
    pivots: Optional[PivotLevels] = None,
    resistance: Optional[float] = None,
    support: Optional[float] = None,
    target_override: Optional[float] = None,
    confirming_peers: Optional[List[str]] = None,
    volume_multiplier: float = settings.VOLUME_SPIKE_MULTIPLIER,
    catalyst_window_days: int = settings.CATALYST_WINDOW_DAYS,
) -> ConfluenceBreakdown:
    """Compute the 0-100 multi-factor confluence score strictly on closed candles."""
    closed = compute_indicators(df)
    if len(closed) < 5:
        raise ValueError(f"Need at least 5 closed candles for {symbol}, got {len(closed)}")

    last = closed.iloc[-1]
    close_price = float(last["close"])
    high_price = float(last["high"])
    low_price = float(last["low"])
    curr_vol = float(last["volume"])

    # Rolling average volume over prior up-to-20 closed bars
    prior_vols = closed["volume"].iloc[-21:-1]
    avg_vol = float(prior_vols.mean()) if not prior_vols.empty else curr_vol
    vol_ratio = round(curr_vol / max(avg_vol, 1.0), 2)

    reasons: List[str] = []

    # 1. Catalyst active (+20)
    catalyst_pts = 0
    if catalyst is not None and catalyst.is_active(catalyst_window_days):
        catalyst_pts = 20
        reasons.append(f"Active catalyst ({catalyst.catalyst_type}, {catalyst.days_since_event}d ago)")

    # 2. Fresh Resistance/Support breakout confirmed on candle close + volume > 1.3x avg (+25)
    # Require breaking the actual recent 10-bar closed High/Low (or explicit webhook level)
    # so staying below yesterday's S1 all day doesn't repeatedly count as a fresh breakout.
    recent_high = float(closed["high"].iloc[-11:-1].max())
    recent_low = float(closed["low"].iloc[-11:-1].min())
    breakout_level_long = resistance if resistance is not None else recent_high
    breakout_level_short = support if support is not None else recent_low

    bar_range = max(high_price - low_price, 0.0)
    atr14 = float(last.get("atr14", bar_range) or bar_range)
    meaningful_range = bar_range >= (0.65 * atr14) if atr14 > 0 else True
    rsi14 = float(last.get("rsi14", 50.0)) if len(closed) >= 15 else 50.0

    if direction == "LONG":
        price_broke = close_price > breakout_level_long
        rsi_ok = rsi14 <= 74.0
        level_desc = f"Close {close_price:.2f} > R {breakout_level_long:.2f}"
    else:
        price_broke = close_price < breakout_level_short
        rsi_ok = rsi14 >= 26.0
        level_desc = f"Close {close_price:.2f} < S {breakout_level_short:.2f}"

    vol_confirmed = vol_ratio >= volume_multiplier
    breakout_volume_pts = 0
    if price_broke and vol_confirmed and meaningful_range and rsi_ok:
        breakout_volume_pts = 25
        # Check Opening Range Breakout (first 3 bars of today's session) for extra intel
        orb_note = ""
        if "timestamp" in closed.columns and len(closed) >= 6:
            try:
                last_date = pd.Timestamp(last["timestamp"]).date()
                today_bars = closed[pd.to_datetime(closed["timestamp"]).dt.date == last_date]
                if len(today_bars) >= 4:
                    orh = float(today_bars["high"].iloc[:3].max())
                    orl = float(today_bars["low"].iloc[:3].min())
                    if direction == "LONG" and close_price > orh:
                        orb_note = ", ORB+"
                    elif direction == "SHORT" and close_price < orl:
                        orb_note = ", ORB-"
            except Exception:
                pass
        reasons.append(f"Fresh breakout ({level_desc}, Vol {vol_ratio:.2f}x, RSI {rsi14:.1f}{orb_note})")
    elif price_broke and not rsi_ok:
        reasons.append(f"Breakout skipped: RSI {rsi14:.1f} exhausted")
    elif price_broke:
        reasons.append(f"Price broke level ({level_desc}) but volume {vol_ratio:.2f}x / range too weak")

    # 3. Closed candle structure (+20)
    structure_ok, pattern_name = detect_candle_structure(closed, direction)
    candle_structure_pts = 20 if structure_ok else 0
    if structure_ok:
        reasons.append(f"Closed candle pattern: {pattern_name}")

    # 4. Intraday trend alignment: EMA 9, EMA 21, VWAP + EMA9 slope (+15)
    trend = classify_trend(last)
    prev_ema9 = float(closed.iloc[-2]["ema9"])
    curr_ema9 = float(last["ema9"])
    trend_aligned = (
        (direction == "LONG" and trend == "UP" and curr_ema9 > prev_ema9)
        or (direction == "SHORT" and trend == "DOWN" and curr_ema9 < prev_ema9)
    )
    trend_alignment_pts = 15 if trend_aligned else 0
    if trend_aligned:
        reasons.append(f"Trend aligned & accelerating ({trend}: EMA9/EMA21/VWAP)")

    # 5. Graph peer confirmation (+20)
    peers = confirming_peers or []
    graph_peer_pts = 20 if len(peers) >= 1 else 0
    if graph_peer_pts > 0:
        reasons.append(f"Graph peers confirming: {', '.join(peers)}")

    total_score = (
        catalyst_pts
        + breakout_volume_pts
        + candle_structure_pts
        + trend_alignment_pts
        + graph_peer_pts
    )

    # Compute Entry, Stop Loss, Target, R:R
    entry = round(close_price, 2)
    fee_floor_pct = settings.ROUND_TRIP_FEE_PCT
    min_risk_pct = 0.012 if fee_floor_pct > 0 else 0.002
    min_target_pct = (fee_floor_pct + 0.8) / 100.0 if fee_floor_pct > 0 else 0.0

    if direction == "LONG":
        raw_sl = min(low_price, close_price * (1.0 - max(0.006, min_risk_pct)))
        if support is not None and support < entry:
            raw_sl = max(raw_sl, support)
        stop_loss = round(min(raw_sl, entry * (1.0 - min_risk_pct / 2.0)), 2)
        risk = max(entry - stop_loss, entry * min_risk_pct)
        min_tgt = entry * (1.0 + min_target_pct)
        default_tgt = max(entry + 2.0 * risk, min_tgt)
        target = round(target_override if target_override is not None else default_tgt, 2)
        reward = max(target - entry, 0.0)
    else:
        raw_sl = max(high_price, close_price * (1.0 + max(0.006, min_risk_pct)))
        if resistance is not None and resistance > entry:
            raw_sl = min(raw_sl, resistance)
        stop_loss = round(max(raw_sl, entry * (1.0 + min_risk_pct / 2.0)), 2)
        risk = max(stop_loss - entry, entry * min_risk_pct)
        min_tgt = entry * (1.0 - min_target_pct)
        default_tgt = min(entry - 2.0 * risk, min_tgt) if min_target_pct > 0 else entry - 2.0 * risk
        target = round(target_override if target_override is not None else default_tgt, 2)
        reward = max(entry - target, 0.0)

    rr_ratio = round(reward / max(risk, 1e-6), 2)

    return ConfluenceBreakdown(
        symbol=symbol.upper(),
        direction=direction,
        total_score=total_score,
        catalyst_pts=catalyst_pts,
        breakout_volume_pts=breakout_volume_pts,
        candle_structure_pts=candle_structure_pts,
        trend_alignment_pts=trend_alignment_pts,
        graph_peer_pts=graph_peer_pts,
        trend=trend,
        pattern_name=pattern_name,
        volume_ratio=vol_ratio,
        ema9=round(float(last["ema9"]), 2),
        ema21=round(float(last["ema21"]), 2),
        vwap=round(float(last["vwap"]), 2),
        entry=entry,
        stop_loss=stop_loss,
        target=target,
        rr_ratio=rr_ratio,
        confirming_peers=peers,
        reasons=reasons,
    )

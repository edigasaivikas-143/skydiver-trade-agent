"""Data feed adapters, Pre-Market Catalyst module, and Synthetic NSE OHLCV generator.

Provides:
- `DataFeedAdapter`: clean interface for plugging in Zerodha Kite Connect, DhanHQ, or live NSE feeds.
- `SyntheticNSEDataFeed`: offline-capable realistic 5-min NSE intraday OHLCV + sector-correlated
  peer return generator, pre-market earnings catalyst tracker, and daily Pivot/R1/R2/S1/S2/PDH/PDL levels.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import time as time_mod
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True)
class PivotLevels:
    """Standard floor pivot levels plus Previous Day High/Low."""

    pdh: float
    pdl: float
    pdc: float
    pivot: float
    r1: float
    r2: float
    s1: float
    s2: float

    @classmethod
    def from_prev_day(cls, high: float, low: float, close: float) -> "PivotLevels":
        pivot = (high + low + close) / 3.0
        r1 = 2.0 * pivot - low
        s1 = 2.0 * pivot - high
        r2 = pivot + (high - low)
        s2 = pivot - (high - low)
        return cls(
            pdh=round(high, 2),
            pdl=round(low, 2),
            pdc=round(close, 2),
            pivot=round(pivot, 2),
            r1=round(r1, 2),
            r2=round(r2, 2),
            s1=round(s1, 2),
            s2=round(s2, 2),
        )


@dataclass
class CatalystInfo:
    """Pre-market / earnings catalyst metadata for a watchlist ticker."""

    symbol: str
    sector: str
    has_catalyst: bool
    catalyst_type: str = "NONE"
    headline: str = ""
    days_since_event: Optional[int] = None
    eps_surprise_pct: float = 0.0
    sentiment: str = "NEUTRAL"  # POSITIVE, NEUTRAL, NEGATIVE

    def is_active(self, window_days: int = 10) -> bool:
        return (
            self.has_catalyst
            and self.sentiment != "NEGATIVE"
            and self.days_since_event is not None
            and 0 <= self.days_since_event <= window_days
        )


@dataclass
class WatchlistEntry:
    """Complete pre-market context for a tracked symbol."""

    symbol: str
    sector: str
    catalyst: CatalystInfo
    pivots: PivotLevels
    base_price: float


class DataFeedAdapter(ABC):
    """Abstract adapter interface for market data (Synthetic, Kite Connect, DhanHQ)."""

    @abstractmethod
    def get_watchlist(self) -> List[WatchlistEntry]:
        """Return tracked symbols with catalyst and daily pivot metadata."""

    @abstractmethod
    def get_ohlcv(
        self,
        symbol: str,
        bars: int = 75,
        include_forming: bool = False,
    ) -> pd.DataFrame:
        """Return OHLCV DataFrame with columns:
        [timestamp, open, high, low, close, volume, is_closed].
        """

    @abstractmethod
    def get_peer_returns(self, lookback_bars: int = 24) -> pd.DataFrame:
        """Return DataFrame of closed-bar percentage returns indexed by timestamp, columns=symbols."""

    def get_watchlist_entry(self, symbol: str) -> Optional[WatchlistEntry]:
        """Return WatchlistEntry for a symbol if tracked."""
        for entry in self.get_watchlist():
            if entry.symbol == symbol.upper():
                return entry
        return None

    def step_bar(self) -> None:
        """Advance synthetic feed by one bar (no-op for live feeds)."""
        return None

    def update_news_catalyst(
        self,
        symbol: str,
        headline: str,
        sentiment: str = "NEGATIVE",
        catalyst_type: str = "BREAKING_NEWS",
    ) -> WatchlistEntry:
        """Update news/catalyst sentiment for a tracked symbol."""
        raise NotImplementedError("News catalyst update not supported on this adapter")


DEFAULT_NSE_UNIVERSE: List[Dict] = [
    {
        "symbol": "TCS",
        "sector": "IT",
        "base_price": 4120.0,
        "catalyst": True,
        "catalyst_type": "Q3_EARNINGS_BEAT",
        "headline": "Q3 net profit +11.4% YoY; strong BFSI deal wins",
        "days_since_event": 3,
        "eps_surprise_pct": 6.2,
    },
    {
        "symbol": "INFY",
        "sector": "IT",
        "base_price": 1895.0,
        "catalyst": True,
        "catalyst_type": "GUIDANCE_RAISE",
        "headline": "FY guidance revised upward on cloud momentum",
        "days_since_event": 5,
        "eps_surprise_pct": 4.8,
    },
    {
        "symbol": "HDFCBANK",
        "sector": "BANKING",
        "base_price": 1740.0,
        "catalyst": True,
        "catalyst_type": "NIM_EXPANSION",
        "headline": "Deposit growth outpaces credit; stable asset quality",
        "days_since_event": 2,
        "eps_surprise_pct": 3.5,
    },
    {
        "symbol": "ICICIBANK",
        "sector": "BANKING",
        "base_price": 1315.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "Sector peer tracking HDFC Bank",
        "days_since_event": 18,
        "eps_surprise_pct": 1.1,
    },
    {
        "symbol": "SBIN",
        "sector": "BANKING",
        "base_price": 842.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "PSU banking index constituent",
        "days_since_event": 24,
        "eps_surprise_pct": 0.4,
    },
    {
        "symbol": "RELIANCE",
        "sector": "ENERGY",
        "base_price": 1285.0,
        "catalyst": True,
        "catalyst_type": "RETAIL_ARPU_BEAT",
        "headline": "Jio ARPU expansion & O2C margin recovery",
        "days_since_event": 7,
        "eps_surprise_pct": 5.1,
    },
    {
        "symbol": "IOC",
        "sector": "ENERGY",
        "base_price": 140.0,
        "catalyst": True,
        "catalyst_type": "REFINING_MARGIN",
        "headline": "OMCs see strong marketing margin recovery",
        "days_since_event": 4,
        "eps_surprise_pct": 5.5,
    },
    {
        "symbol": "BAJFINANCE",
        "sector": "NBFC",
        "base_price": 7120.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "AUM update inline with expectations",
        "days_since_event": 14,
        "eps_surprise_pct": 0.9,
    },
    {
        "symbol": "TATASTEEL",
        "sector": "METALS",
        "base_price": 145.0,
        "catalyst": True,
        "catalyst_type": "STEEL_SPREAD_RECOVERY",
        "headline": "Domestic steel demand & margin recovery",
        "days_since_event": 4,
        "eps_surprise_pct": 3.8,
    },
    {
        "symbol": "WIPRO",
        "sector": "IT",
        "base_price": 305.0,
        "catalyst": True,
        "catalyst_type": "LARGE_DEAL_WIN",
        "headline": "Multi-year cloud transformation deal win",
        "days_since_event": 3,
        "eps_surprise_pct": 4.1,
    },
    {
        "symbol": "NTPC",
        "sector": "POWER",
        "base_price": 355.0,
        "catalyst": True,
        "catalyst_type": "CAPACITY_ADDITION",
        "headline": "Renewable capacity commissioning milestone",
        "days_since_event": 5,
        "eps_surprise_pct": 3.2,
    },
    {
        "symbol": "ONGC",
        "sector": "ENERGY",
        "base_price": 255.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "Upstream production update inline",
        "days_since_event": 12,
        "eps_surprise_pct": 1.2,
    },
    {
        "symbol": "POWERGRID",
        "sector": "POWER",
        "base_price": 300.0,
        "catalyst": True,
        "catalyst_type": "GRID_CAPEX",
        "headline": "Interstate transmission project award",
        "days_since_event": 4,
        "eps_surprise_pct": 3.0,
    },
    {
        "symbol": "NHPC",
        "sector": "POWER",
        "base_price": 82.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "Hydro power generation steady",
        "days_since_event": 11,
        "eps_surprise_pct": 1.5,
    },
    {
        "symbol": "PNB",
        "sector": "BANKING",
        "base_price": 105.0,
        "catalyst": True,
        "catalyst_type": "NPA_IMPROVEMENT",
        "headline": "Asset quality & credit growth improvement",
        "days_since_event": 6,
        "eps_surprise_pct": 4.2,
    },
    {
        "symbol": "BANKBARODA",
        "sector": "BANKING",
        "base_price": 240.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "PSU banking sector peer",
        "days_since_event": 15,
        "eps_surprise_pct": 1.8,
    },
    {
        "symbol": "SAIL",
        "sector": "METALS",
        "base_price": 115.0,
        "catalyst": False,
        "catalyst_type": "NONE",
        "headline": "Domestic steel sector peer",
        "days_since_event": 16,
        "eps_surprise_pct": 1.0,
    },
    {
        "symbol": "BPCL",
        "sector": "ENERGY",
        "base_price": 290.0,
        "catalyst": True,
        "catalyst_type": "MARKETING_MARGIN",
        "headline": "Stable crude & marketing margins",
        "days_since_event": 5,
        "eps_surprise_pct": 3.6,
    },
    {
        "symbol": "BEL",
        "sector": "DEFENCE",
        "base_price": 290.0,
        "catalyst": True,
        "catalyst_type": "DEFENCE_ORDER_BOOK",
        "headline": "Strong defence electronics order pipeline",
        "days_since_event": 3,
        "eps_surprise_pct": 5.2,
    },
]


class SyntheticNSEDataFeed(DataFeedAdapter):
    """Deterministic-seedable synthetic NSE 5-minute intraday data feed.

    Generates sector-correlated returns so the NetworkX correlation graph naturally
    discovers IT (TCS/INFY) and Banking (HDFCBANK/ICICIBANK/SBIN) clusters.
    """

    def __init__(self, seed: int = 42, bar_minutes: int = 5) -> None:
        self.seed = seed
        self.bar_minutes = bar_minutes
        self._rng = np.random.default_rng(seed)
        self._watchlist: Dict[str, WatchlistEntry] = {}
        self._bars: Dict[str, pd.DataFrame] = {}
        self._initialize_universe()

    def _initialize_universe(self, total_bars: int = 80) -> None:
        now_ist = datetime.now(IST).replace(second=0, microsecond=0)
        # Align to 5-min boundary
        minute_aligned = (now_ist.minute // self.bar_minutes) * self.bar_minutes
        end_ts = now_ist.replace(minute=minute_aligned)
        timestamps = [
            end_ts - timedelta(minutes=self.bar_minutes * (total_bars - 1 - i))
            for i in range(total_bars)
        ]

        # Generate shared sector shocks + idiosyncratic shocks for realistic peer correlation
        sectors = sorted({item["sector"] for item in DEFAULT_NSE_UNIVERSE})
        sector_shocks = {
            sec: self._rng.normal(0.0002, 0.0022, size=total_bars) for sec in sectors
        }
        market_shock = self._rng.normal(0.0001, 0.0012, size=total_bars)

        for idx, item in enumerate(DEFAULT_NSE_UNIVERSE):
            sym = item["symbol"]
            sec = item["sector"]
            base = float(item["base_price"])

            # Previous day levels around base price
            prev_high = round(base * 1.011, 2)
            prev_low = round(base * 0.988, 2)
            prev_close = round(base * 0.998, 2)
            pivots = PivotLevels.from_prev_day(prev_high, prev_low, prev_close)

            catalyst = CatalystInfo(
                symbol=sym,
                sector=sec,
                has_catalyst=bool(item["catalyst"]),
                catalyst_type=item["catalyst_type"],
                headline=item["headline"],
                days_since_event=item["days_since_event"],
                eps_surprise_pct=float(item["eps_surprise_pct"]),
                sentiment="POSITIVE" if item["catalyst"] else "NEUTRAL",
            )
            self._watchlist[sym] = WatchlistEntry(
                symbol=sym,
                sector=sec,
                catalyst=catalyst,
                pivots=pivots,
                base_price=base,
            )

            # Construct correlated 5m returns
            idio = self._rng.normal(0.0, 0.0010, size=total_bars)
            drift = 0.00025 if idx % 2 == 0 else -0.00015
            rets = 0.55 * sector_shocks[sec] + 0.30 * market_shock + 0.45 * idio + drift

            # Inject a clean breakout / volume surge on the last closed bar for TCS & HDFCBANK
            if sym in ("TCS", "HDFCBANK"):
                rets[-2] = 0.0068  # strong bullish closed bar
            elif sym == "INFY":
                rets[-2] = 0.0042  # confirming IT peer
            elif sym == "ICICIBANK":
                rets[-2] = 0.0036  # confirming Banking peer

            closes = np.empty(total_bars, dtype=float)
            opens = np.empty(total_bars, dtype=float)
            highs = np.empty(total_bars, dtype=float)
            lows = np.empty(total_bars, dtype=float)
            volumes = np.empty(total_bars, dtype=float)

            price = base
            base_vol = 45_000.0 + idx * 8_000.0
            for i in range(total_bars):
                o = price
                c = round(o * (1.0 + rets[i]), 2)
                spread = abs(c - o) + o * self._rng.uniform(0.0004, 0.0014)
                if c >= o:
                    h = round(max(o, c) + spread * 0.25, 2)
                    l = round(min(o, c) - spread * 0.15, 2)
                else:
                    h = round(max(o, c) + spread * 0.15, 2)
                    l = round(min(o, c) - spread * 0.25, 2)
                vol = int(base_vol * self._rng.uniform(0.75, 1.25))
                if i == total_bars - 2 and sym in ("TCS", "HDFCBANK", "INFY"):
                    vol = int(base_vol * 1.95)  # Volume spike > 1.3x avg on closed bar
                opens[i] = round(o, 2)
                closes[i] = c
                highs[i] = h
                lows[i] = l
                volumes[i] = vol
                price = c

            is_closed = [True] * (total_bars - 1) + [False]  # Last bar is forming
            df = pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": volumes,
                    "is_closed": is_closed,
                }
            )
            self._bars[sym] = df

    def get_watchlist(self) -> List[WatchlistEntry]:
        return list(self._watchlist.values())

    def get_watchlist_entry(self, symbol: str) -> Optional[WatchlistEntry]:
        return self._watchlist.get(symbol.upper())

    def update_news_catalyst(
        self,
        symbol: str,
        headline: str,
        sentiment: str = "NEGATIVE",
        catalyst_type: str = "BREAKING_NEWS",
    ) -> WatchlistEntry:
        """Dynamically update a symbol's news/catalyst state so the agent can react."""
        sym = symbol.upper()
        if sym not in self._watchlist:
            raise KeyError(f"Unknown symbol: {sym}")
        entry = self._watchlist[sym]
        norm_sent = sentiment.upper()
        entry.catalyst = CatalystInfo(
            symbol=sym,
            sector=entry.sector,
            has_catalyst=(norm_sent == "POSITIVE"),
            catalyst_type=catalyst_type,
            headline=headline,
            days_since_event=0,
            eps_surprise_pct=entry.catalyst.eps_surprise_pct,
            sentiment=norm_sent,
        )
        return entry

    def get_ohlcv(
        self,
        symbol: str,
        bars: int = 75,
        include_forming: bool = False,
    ) -> pd.DataFrame:
        sym = symbol.upper()
        if sym not in self._bars:
            raise KeyError(f"Unknown symbol: {sym}")
        df = self._bars[sym].copy()
        if not include_forming:
            df = df[df["is_closed"]].copy()
        return df.tail(bars).reset_index(drop=True)

    def get_peer_returns(self, lookback_bars: int = 24) -> pd.DataFrame:
        series_map: Dict[str, pd.Series] = {}
        for sym, df in self._bars.items():
            closed = df[df["is_closed"]].tail(lookback_bars + 1).copy()
            rets = closed["close"].pct_change().dropna()
            rets.index = closed["timestamp"].iloc[1:].values
            series_map[sym] = rets
        return pd.DataFrame(series_map).dropna()

    def step_bar(self) -> None:
        """Advance all symbols by one 5-min bar (closes the forming bar and opens a new one)."""
        sectors = sorted({w.sector for w in self._watchlist.values()})
        sector_shocks = {
            sec: float(self._rng.normal(0.0001, 0.0020)) for sec in sectors
        }
        market_shock = float(self._rng.normal(0.0, 0.0010))

        for sym, df in self._bars.items():
            entry = self._watchlist[sym]
            # Finalize forming bar
            df.iloc[-1, df.columns.get_loc("is_closed")] = True
            last_close = float(df.iloc[-1]["close"])
            last_ts = df.iloc[-1]["timestamp"]
            new_ts = last_ts + timedelta(minutes=self.bar_minutes)

            ret = (
                0.55 * sector_shocks[entry.sector]
                + 0.30 * market_shock
                + 0.45 * float(self._rng.normal(0.0, 0.0010))
            )
            new_open = last_close
            new_close = round(new_open * (1.0 + ret), 2)
            spread = abs(new_close - new_open) + new_open * 0.0008
            new_high = round(max(new_open, new_close) + spread * 0.2, 2)
            new_low = round(min(new_open, new_close) - spread * 0.2, 2)
            avg_vol = float(df["volume"].tail(20).mean())
            new_vol = int(avg_vol * float(self._rng.uniform(0.8, 1.5)))

            new_row = pd.DataFrame(
                [
                    {
                        "timestamp": new_ts,
                        "open": new_open,
                        "high": new_high,
                        "low": new_low,
                        "close": new_close,
                        "volume": new_vol,
                        "is_closed": False,
                    }
                ]
            )
            self._bars[sym] = pd.concat([df, new_row], ignore_index=True).tail(120).reset_index(drop=True)



class KiteDataFeedAdapter(DataFeedAdapter):
    """Live Zerodha Kite Connect 5-minute NSE data feed adapter.

    Requires `kiteconnect` (`pip install kiteconnect`) and valid daily
    KITE_API_KEY + KITE_ACCESS_TOKEN credentials.
    """

    def __init__(
        self,
        api_key: str,
        access_token: str,
        universe: Optional[List[Dict[str, Any]]] = None,
        bar_minutes: int = 5,
        kite_client: Any = None,
    ) -> None:
        if not api_key or not access_token:
            raise ValueError("Kite API key and access token are required")
        self.bar_minutes = bar_minutes
        self._universe = universe or DEFAULT_NSE_UNIVERSE
        if kite_client is not None:
            self.kite = kite_client
        else:
            from kiteconnect import KiteConnect  # type: ignore

            self.kite = KiteConnect(api_key=api_key)
            self.kite.set_access_token(access_token)

        self._tokens: Dict[str, int] = {}
        self._watchlist: Dict[str, WatchlistEntry] = {}
        self._init_instruments_and_watchlist()

    def _init_instruments_and_watchlist(self) -> None:
        symbols = [item["symbol"].upper() for item in self._universe]
        ltp_keys = [f"NSE:{s}" for s in symbols]
        ltp_data = self.kite.ltp(ltp_keys)

        now_ist = datetime.now(IST)
        from_day = now_ist - timedelta(days=7)

        for item in self._universe:
            sym = item["symbol"].upper()
            quote = ltp_data.get(f"NSE:{sym}", {})
            token = int(quote.get("instrument_token", 0))
            last_price = float(quote.get("last_price", item["base_price"]))
            if token:
                self._tokens[sym] = token
                day_bars = self.kite.historical_data(token, from_day, now_ist, "day")
                if len(day_bars) >= 2:
                    prev = day_bars[-2]
                    pivots = PivotLevels.from_prev_day(
                        float(prev["high"]), float(prev["low"]), float(prev["close"])
                    )
                else:
                    pivots = PivotLevels.from_prev_day(
                        last_price * 1.01, last_price * 0.99, last_price
                    )
            else:
                pivots = PivotLevels.from_prev_day(
                    last_price * 1.01, last_price * 0.99, last_price
                )

            catalyst = CatalystInfo(
                symbol=sym,
                sector=item["sector"],
                has_catalyst=bool(item["catalyst"]),
                catalyst_type=item["catalyst_type"],
                headline=item["headline"],
                days_since_event=item["days_since_event"],
                eps_surprise_pct=float(item["eps_surprise_pct"]),
                sentiment="POSITIVE" if item["catalyst"] else "NEUTRAL",
            )
            self._watchlist[sym] = WatchlistEntry(
                symbol=sym,
                sector=item["sector"],
                catalyst=catalyst,
                pivots=pivots,
                base_price=last_price,
            )

    def get_watchlist(self) -> List[WatchlistEntry]:
        return list(self._watchlist.values())

    def get_watchlist_entry(self, symbol: str) -> Optional[WatchlistEntry]:
        return self._watchlist.get(symbol.upper())

    def update_news_catalyst(
        self,
        symbol: str,
        headline: str,
        sentiment: str = "NEGATIVE",
        catalyst_type: str = "BREAKING_NEWS",
    ) -> WatchlistEntry:
        sym = symbol.upper()
        if sym not in self._watchlist:
            raise KeyError(f"Unknown symbol: {sym}")
        entry = self._watchlist[sym]
        norm_sent = sentiment.upper()
        entry.catalyst = CatalystInfo(
            symbol=sym,
            sector=entry.sector,
            has_catalyst=(norm_sent == "POSITIVE"),
            catalyst_type=catalyst_type,
            headline=headline,
            days_since_event=0,
            eps_surprise_pct=entry.catalyst.eps_surprise_pct,
            sentiment=norm_sent,
        )
        return entry

    def get_ohlcv(
        self,
        symbol: str,
        bars: int = 75,
        include_forming: bool = False,
    ) -> pd.DataFrame:
        sym = symbol.upper()
        token = self._tokens.get(sym)
        if not token:
            raise KeyError(f"No Kite instrument_token resolved for {sym}")

        now_ist = datetime.now(IST)
        from_dt = now_ist - timedelta(days=5)
        raw = self.kite.historical_data(token, from_dt, now_ist, f"{self.bar_minutes}minute")
        if not raw:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume", "is_closed"]
            )

        df = pd.DataFrame(raw)
        df = df.rename(columns={"date": "timestamp"})
        # Mark a candle closed only if its 5-min window has completed
        current_bucket_start = now_ist.replace(
            minute=(now_ist.minute // self.bar_minutes) * self.bar_minutes,
            second=0,
            microsecond=0,
        )
        ts_series = pd.to_datetime(df["timestamp"])
        if ts_series.dt.tz is None:
            ts_series = ts_series.dt.tz_localize(IST)
        else:
            ts_series = ts_series.dt.tz_convert(IST)
        df["timestamp"] = ts_series
        df["is_closed"] = df["timestamp"] < current_bucket_start

        if not include_forming:
            df = df[df["is_closed"]].copy()
        cols = ["timestamp", "open", "high", "low", "close", "volume", "is_closed"]
        return df[cols].tail(bars).reset_index(drop=True)

    def get_peer_returns(self, lookback_bars: int = 24) -> pd.DataFrame:
        self._prefetch_all_bars(limit=max(lookback_bars + 10, 80))
        series_map: Dict[str, pd.Series] = {}
        for sym in self._watchlist:
            if sym not in self._tokens:
                continue
            closed = self.get_ohlcv(sym, bars=lookback_bars + 1, include_forming=False)
            if len(closed) < 2:
                continue
            rets = closed["close"].pct_change().dropna()
            rets.index = closed["timestamp"].iloc[1:].values
            series_map[sym] = rets
        return pd.DataFrame(series_map).dropna() if series_map else pd.DataFrame()


DEFAULT_CRYPTO_UNIVERSE: List[Dict[str, Any]] = [
    {"symbol": "BTCINR", "pair": "I-BTC_INR", "sector": "L1", "base_price": 8200000.0, "catalyst": True, "catalyst_type": "MACRO_FLOW", "headline": "24/7 Spot BTC/INR momentum", "days_since_event": 1, "eps_surprise_pct": 4.0},
    {"symbol": "ETHINR", "pair": "I-ETH_INR", "sector": "L1", "base_price": 290000.0, "catalyst": True, "catalyst_type": "STAKING_FLOW", "headline": "24/7 Spot ETH/INR momentum", "days_since_event": 2, "eps_surprise_pct": 3.2},
    {"symbol": "SOLINR", "pair": "I-SOL_INR", "sector": "L1", "base_price": 17500.0, "catalyst": True, "catalyst_type": "DEX_VOLUME", "headline": "High-beta L1 peer tracking BTC/ETH", "days_since_event": 3, "eps_surprise_pct": 5.0},
    {"symbol": "XRPINR", "pair": "I-XRP_INR", "sector": "PAYMENTS", "base_price": 210.0, "catalyst": False, "catalyst_type": "NONE", "headline": "24/7 Spot XRP/INR", "days_since_event": 15, "eps_surprise_pct": 1.0},
    {"symbol": "BNBINR", "pair": "I-BNB_INR", "sector": "EXCHANGE", "base_price": 58000.0, "catalyst": False, "catalyst_type": "NONE", "headline": "24/7 Spot BNB/INR", "days_since_event": 12, "eps_surprise_pct": 1.5},
    {"symbol": "ADAINR", "pair": "I-ADA_INR", "sector": "L1", "base_price": 88.0, "catalyst": False, "catalyst_type": "NONE", "headline": "24/7 Spot ADA/INR", "days_since_event": 20, "eps_surprise_pct": 0.5},
]


class CoinDCXDataFeedAdapter(DataFeedAdapter):
    """Live 24/7 CoinDCX public 5-minute candle data feed."""

    CANDLES_URL = "https://public.coindcx.com/market_data/candles"
    MARKETS_URL = "https://api.coindcx.com/exchange/v1/markets_details"
    TICKER_URL = "https://api.coindcx.com/exchange/ticker"

    def __init__(
        self,
        universe: Optional[List[Dict[str, Any]]] = None,
        bar_minutes: int = 15,
        http_client: Any = None,
        cache_ttl_seconds: float = 10.0,
    ) -> None:
        self.bar_minutes = bar_minutes
        self._http_client = http_client
        self._cache_ttl = float(cache_ttl_seconds)
        self._candle_cache: Dict[str, tuple[float, List[Dict[str, Any]]]] = {}
        self.precision_map: Dict[str, int] = {
            "BTCINR": 5,
            "ETHINR": 4,
            "SOLINR": 3,
            "BNBINR": 3,
            "XRPINR": 1,
            "ADAINR": 1,
        }
        self._universe = universe if universe is not None else self._discover_universe()
        self._pairs: Dict[str, str] = {
            item["symbol"].upper(): item["pair"] for item in self._universe
        }
        self._watchlist: Dict[str, WatchlistEntry] = {}
        self._init_watchlist()

    def _discover_universe(self, max_pairs: int = 8) -> List[Dict[str, Any]]:
        """Scan all CoinDCX INR pairs for tight-spread, high-volume, positive-momentum movers."""
        if self._http_client is not None:
            return list(DEFAULT_CRYPTO_UNIVERSE)
        try:
            import httpx

            transport = httpx.HTTPTransport(local_address="0.0.0.0")
            with httpx.Client(transport=transport, timeout=8.0) as client:
                md_resp = client.get(self.MARKETS_URL)
                tk_resp = client.get(self.TICKER_URL)
                md_resp.raise_for_status()
                tk_resp.raise_for_status()
                markets = md_resp.json()
                tickers = {
                    t["market"]: t
                    for t in tk_resp.json()
                    if isinstance(t, dict) and str(t.get("market", "")).endswith("INR")
                }

            candidates: List[Dict[str, Any]] = []
            for m in markets:
                sym = str(m.get("coindcx_name", "")).upper()
                pair = str(m.get("pair", ""))
                if (
                    m.get("status") != "active"
                    or not sym.endswith("INR")
                    or not pair.startswith("I-")
                    or sym not in tickers
                ):
                    continue
                if float(m.get("min_notional", 100) or 100) > 100:
                    continue

                tk = tickers[sym]
                last_px = float(tk.get("last_price") or 0.0)
                bid = float(tk.get("bid") or 0.0)
                ask = float(tk.get("ask") or 0.0)
                chg_24h = float(tk.get("change_24_hour") or 0.0)
                vol_inr = float(tk.get("volume") or 0.0)
                if last_px <= 0 or bid <= 0 or ask <= 0:
                    continue
                spread_pct = ((ask - bid) / last_px) * 100.0

                # Low-risk liquidity & momentum filter: tight spread (<0.8%), price >= Rs 1, healthy volume
                if last_px >= 1.0 and 0.0 < chg_24h < 25.0 and spread_pct < 0.8 and vol_inr >= 100_000.0:
                    raw_prec = m.get("target_currency_precision")
                    prec = int(raw_prec) if raw_prec is not None else 4
                    self.precision_map[sym] = prec
                    candidates.append(
                        {
                            "symbol": sym,
                            "pair": pair,
                            "sector": "MOMENTUM",
                            "base_price": last_px,
                            "catalyst": chg_24h >= 3.0,
                            "catalyst_type": f"24H_GAIN_{chg_24h:.1f}%",
                            "headline": f"24h +{chg_24h:.1f}% | Spread {spread_pct:.2f}% | Vol ₹{vol_inr:,.0f}",
                            "days_since_event": 0,
                            "eps_surprise_pct": round(chg_24h, 2),
                            "_score": chg_24h * (1.0 - spread_pct),
                        }
                    )

            candidates.sort(key=lambda x: x["_score"], reverse=True)
            selected = candidates[:max_pairs]
            if selected:
                return selected
        except Exception:
            pass
        return list(DEFAULT_CRYPTO_UNIVERSE)

    def _fetch_candles(self, pair: str, interval: str, limit: int = 100) -> List[Dict[str, Any]]:
        import httpx

        cache_key = f"{pair}:{interval}:{limit}"
        now_mono = time_mod.monotonic()
        cached = self._candle_cache.get(cache_key)
        if cached and (now_mono - cached[0]) < self._cache_ttl:
            return cached[1]

        params = {"pair": pair, "interval": interval, "limit": limit}
        if self._http_client is not None:
            resp = self._http_client.get(self.CANDLES_URL, params=params)
        else:
            transport = httpx.HTTPTransport(local_address="0.0.0.0")
            with httpx.Client(transport=transport, timeout=5.0) as client:
                resp = client.get(self.CANDLES_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
        result = data if isinstance(data, list) else []
        self._candle_cache[cache_key] = (now_mono, result)
        return result

    def _prefetch_all_bars(self, limit: int = 80) -> None:
        """Fetch 15m candles for all pairs in parallel to avoid sequential latency."""
        if self._http_client is not None:
            return
        with ThreadPoolExecutor(max_workers=len(self._pairs)) as pool:
            futures = [
                pool.submit(self._fetch_candles, pair, f"{self.bar_minutes}m", limit)
                for pair in self._pairs.values()
            ]
            for fut in futures:
                try:
                    fut.result()
                except Exception:
                    pass

    def _init_watchlist(self) -> None:
        def _load_one(item: Dict[str, Any]) -> None:
            sym = item["symbol"].upper()
            pair = item["pair"]
            base_px = float(item["base_price"])
            try:
                day_bars = self._fetch_candles(pair, "1d", limit=5)
                day_bars = sorted(day_bars, key=lambda x: x["time"])
                if len(day_bars) >= 2:
                    prev = day_bars[-2]
                    pivots = PivotLevels.from_prev_day(
                        float(prev["high"]), float(prev["low"]), float(prev["close"])
                    )
                    base_px = float(day_bars[-1]["close"])
                else:
                    pivots = PivotLevels.from_prev_day(base_px * 1.02, base_px * 0.98, base_px)
            except Exception:
                pivots = PivotLevels.from_prev_day(base_px * 1.02, base_px * 0.98, base_px)

            catalyst = CatalystInfo(
                symbol=sym,
                sector=item["sector"],
                has_catalyst=bool(item["catalyst"]),
                catalyst_type=item["catalyst_type"],
                headline=item["headline"],
                days_since_event=item["days_since_event"],
                eps_surprise_pct=float(item["eps_surprise_pct"]),
                sentiment="POSITIVE" if item["catalyst"] else "NEUTRAL",
            )
            self._watchlist[sym] = WatchlistEntry(
                symbol=sym,
                sector=item["sector"],
                catalyst=catalyst,
                pivots=pivots,
                base_price=base_px,
            )

        if self._http_client is not None:
            for item in self._universe:
                _load_one(item)
        else:
            with ThreadPoolExecutor(max_workers=len(self._universe)) as pool:
                list(pool.map(_load_one, self._universe))

    def get_watchlist(self) -> List[WatchlistEntry]:
        return list(self._watchlist.values())

    def get_watchlist_entry(self, symbol: str) -> Optional[WatchlistEntry]:
        return self._watchlist.get(symbol.upper())

    def update_news_catalyst(
        self,
        symbol: str,
        headline: str,
        sentiment: str = "NEGATIVE",
        catalyst_type: str = "BREAKING_NEWS",
    ) -> WatchlistEntry:
        sym = symbol.upper()
        if sym not in self._watchlist:
            raise KeyError(f"Unknown symbol: {sym}")
        entry = self._watchlist[sym]
        norm_sent = sentiment.upper()
        entry.catalyst = CatalystInfo(
            symbol=sym,
            sector=entry.sector,
            has_catalyst=(norm_sent == "POSITIVE"),
            catalyst_type=catalyst_type,
            headline=headline,
            days_since_event=0,
            eps_surprise_pct=entry.catalyst.eps_surprise_pct,
            sentiment=norm_sent,
        )
        return entry

    def get_ohlcv(
        self,
        symbol: str,
        bars: int = 75,
        include_forming: bool = False,
    ) -> pd.DataFrame:
        sym = symbol.upper()
        pair = self._pairs.get(sym)
        if not pair:
            raise KeyError(f"Unknown CoinDCX symbol: {sym}")

        raw = self._fetch_candles(pair, f"{self.bar_minutes}m", limit=max(bars + 5, 80))
        if not raw:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume", "is_closed"]
            )

        raw_sorted = sorted(raw, key=lambda x: x["time"])
        now_ist = datetime.now(IST)
        current_bucket_start = now_ist.replace(
            minute=(now_ist.minute // self.bar_minutes) * self.bar_minutes,
            second=0,
            microsecond=0,
        )

        rows = []
        for c in raw_sorted:
            ts = datetime.fromtimestamp(float(c["time"]) / 1000.0, tz=IST)
            rows.append(
                {
                    "timestamp": ts,
                    "open": float(c["open"]),
                    "high": float(c["high"]),
                    "low": float(c["low"]),
                    "close": float(c["close"]),
                    "volume": float(c["volume"]),
                    "is_closed": ts < current_bucket_start,
                }
            )
        df = pd.DataFrame(rows)
        if not include_forming:
            df = df[df["is_closed"]].copy()
        return df.tail(bars).reset_index(drop=True)

    def get_peer_returns(self, lookback_bars: int = 24) -> pd.DataFrame:
        self._prefetch_all_bars(limit=max(lookback_bars + 10, 80))
        series_map: Dict[str, pd.Series] = {}
        for sym in self._watchlist:
            try:
                closed = self.get_ohlcv(sym, bars=lookback_bars + 1, include_forming=False)
                if len(closed) < 2:
                    continue
                rets = closed["close"].pct_change().dropna()
                rets.index = closed["timestamp"].iloc[1:].values
                series_map[sym] = rets
            except Exception:
                continue
        return pd.DataFrame(series_map).dropna() if series_map else pd.DataFrame()


class YahooNSEDataFeed(DataFeedAdapter):
    """Free live 5-minute NSE OHLCV feed via Yahoo Finance public chart API.

    Used automatically for Zerodha Kite Personal apps (which allow live orders
    without the paid Rs 2,000/month historical/quote add-on).
    """

    CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.NS"

    def __init__(
        self,
        universe: Optional[List[Dict[str, Any]]] = None,
        bar_minutes: int = 5,
        cache_ttl_seconds: float = 30.0,
        http_client: Any = None,
    ) -> None:
        self.bar_minutes = bar_minutes
        self._universe = universe or DEFAULT_NSE_UNIVERSE
        self._cache_ttl = float(cache_ttl_seconds)
        self._http_client = http_client
        self._candle_cache: Dict[str, tuple[float, pd.DataFrame]] = {}
        self._watchlist: Dict[str, WatchlistEntry] = {}
        self._init_watchlist()

    def _fetch_chart(self, symbol: str) -> pd.DataFrame:
        import httpx

        sym = symbol.upper()
        now_mono = time_mod.monotonic()
        cached = self._candle_cache.get(sym)
        if cached and (now_mono - cached[0]) < self._cache_ttl:
            return cached[1].copy()

        url = self.CHART_URL.format(symbol=sym)
        params = {"interval": f"{self.bar_minutes}m", "range": "5d"}
        headers = {"User-Agent": "Mozilla/5.0"}

        if self._http_client is not None:
            resp = self._http_client.get(url, params=params, headers=headers)
        else:
            transport = httpx.HTTPTransport(local_address="0.0.0.0")
            with httpx.Client(transport=transport, timeout=4.0) as client:
                resp = client.get(url, params=params, headers=headers)
        resp.raise_for_status()
        payload = resp.json()
        res = payload["chart"]["result"][0]
        timestamps = res["timestamp"]
        quote = res["indicators"]["quote"][0]

        now_ist = datetime.now(IST)
        current_bucket_start = now_ist.replace(
            minute=(now_ist.minute // self.bar_minutes) * self.bar_minutes,
            second=0,
            microsecond=0,
        )

        rows = []
        for i, ts_epoch in enumerate(timestamps):
            o = quote["open"][i]
            h = quote["high"][i]
            l = quote["low"][i]
            c = quote["close"][i]
            v = quote["volume"][i]
            if None in (o, h, l, c):
                continue
            ts = datetime.fromtimestamp(float(ts_epoch), tz=IST)
            rows.append(
                {
                    "timestamp": ts,
                    "open": round(float(o), 2),
                    "high": round(float(h), 2),
                    "low": round(float(l), 2),
                    "close": round(float(c), 2),
                    "volume": float(v or 0.0),
                    "is_closed": ts < current_bucket_start,
                }
            )
        df = pd.DataFrame(rows)
        self._candle_cache[sym] = (now_mono, df)
        return df.copy()

    def _prefetch_all(self) -> None:
        if self._http_client is not None:
            return
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(self._fetch_chart, item["symbol"]) for item in self._universe]
            for fut in futures:
                try:
                    fut.result()
                except Exception:
                    pass

    def _init_watchlist(self) -> None:
        self._prefetch_all()
        for item in self._universe:
            sym = item["symbol"].upper()
            base_px = float(item["base_price"])
            try:
                df = self._fetch_chart(sym)
                if not df.empty:
                    df_dates = df["timestamp"].dt.date
                    today = datetime.now(IST).date()
                    prev_df = df[df_dates < today]
                    if not prev_df.empty:
                        last_prev_date = prev_df["timestamp"].dt.date.max()
                        day_df = prev_df[prev_df["timestamp"].dt.date == last_prev_date]
                        pivots = PivotLevels.from_prev_day(
                            float(day_df["high"].max()),
                            float(day_df["low"].min()),
                            float(day_df["close"].iloc[-1]),
                        )
                        base_px = float(df["close"].iloc[-1])
                    else:
                        pivots = PivotLevels.from_prev_day(base_px * 1.01, base_px * 0.99, base_px)
                else:
                    pivots = PivotLevels.from_prev_day(base_px * 1.01, base_px * 0.99, base_px)
            except Exception:
                pivots = PivotLevels.from_prev_day(base_px * 1.01, base_px * 0.99, base_px)

            catalyst = CatalystInfo(
                symbol=sym,
                sector=item["sector"],
                has_catalyst=bool(item["catalyst"]),
                catalyst_type=item["catalyst_type"],
                headline=item["headline"],
                days_since_event=item["days_since_event"],
                eps_surprise_pct=float(item["eps_surprise_pct"]),
                sentiment="POSITIVE" if item["catalyst"] else "NEUTRAL",
            )
            self._watchlist[sym] = WatchlistEntry(
                symbol=sym,
                sector=item["sector"],
                catalyst=catalyst,
                pivots=pivots,
                base_price=base_px,
            )

    def get_watchlist(self) -> List[WatchlistEntry]:
        return list(self._watchlist.values())

    def get_watchlist_entry(self, symbol: str) -> Optional[WatchlistEntry]:
        return self._watchlist.get(symbol.upper())

    def update_news_catalyst(
        self,
        symbol: str,
        headline: str,
        sentiment: str = "NEGATIVE",
        catalyst_type: str = "BREAKING_NEWS",
    ) -> WatchlistEntry:
        sym = symbol.upper()
        if sym not in self._watchlist:
            raise KeyError(f"Unknown symbol: {sym}")
        entry = self._watchlist[sym]
        norm_sent = sentiment.upper()
        entry.catalyst = CatalystInfo(
            symbol=sym,
            sector=entry.sector,
            has_catalyst=(norm_sent == "POSITIVE"),
            catalyst_type=catalyst_type,
            headline=headline,
            days_since_event=0,
            eps_surprise_pct=entry.catalyst.eps_surprise_pct,
            sentiment=norm_sent,
        )
        return entry

    def get_ohlcv(
        self,
        symbol: str,
        bars: int = 75,
        include_forming: bool = False,
    ) -> pd.DataFrame:
        df = self._fetch_chart(symbol)
        if df.empty:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume", "is_closed"]
            )
        if not include_forming:
            df = df[df["is_closed"]].copy()
        return df.tail(bars).reset_index(drop=True)

    def get_peer_returns(self, lookback_bars: int = 24) -> pd.DataFrame:
        self._prefetch_all()
        series_map: Dict[str, pd.Series] = {}
        for sym in self._watchlist:
            try:
                closed = self.get_ohlcv(sym, bars=lookback_bars + 1, include_forming=False)
                if len(closed) < 2:
                    continue
                rets = closed["close"].pct_change().dropna()
                rets.index = closed["timestamp"].iloc[1:].values
                series_map[sym] = rets
            except Exception:
                continue
        return pd.DataFrame(series_map).dropna() if series_map else pd.DataFrame()

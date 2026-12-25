"""Live NSE & Indian Market News / RSS Catalyst Scanner.

Fetches public Indian financial RSS feeds (no API key required), matches headlines
to tracked NSE symbols, classifies POSITIVE / NEGATIVE / NEUTRAL sentiment, and
updates `DataFeedAdapter` catalyst metadata so `AutonomousAgent` can enter on
high-conviction catalysts and exit immediately on breaking negative news.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

DEFAULT_RSS_FEEDS: List[str] = [
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://www.livemint.com/rss/markets",
]

SYMBOL_ALIASES: Dict[str, List[str]] = {
    "RELIANCE": ["RELIANCE", "JIO", "RIL"],
    "TCS": ["TCS", "TATA CONSULTANCY"],
    "INFY": ["INFY", "INFOSYS"],
    "HDFCBANK": ["HDFCBANK", "HDFC BANK"],
    "ICICIBANK": ["ICICIBANK", "ICICI BANK"],
    "SBIN": ["SBIN", "STATE BANK", "SBI"],
    "IOC": ["IOC", "INDIAN OIL", "INDIANOIL"],
    "BAJFINANCE": ["BAJFINANCE", "BAJAJ FINANCE"],
    "TATASTEEL": ["TATASTEEL", "TATA STEEL"],
    "WIPRO": ["WIPRO"],
    "NTPC": ["NTPC"],
    "ONGC": ["ONGC", "OIL AND NATURAL GAS"],
    "POWERGRID": ["POWERGRID", "POWER GRID"],
    "NHPC": ["NHPC"],
    "PNB": ["PNB", "PUNJAB NATIONAL BANK"],
    "BANKBARODA": ["BANKBARODA", "BANK OF BARODA", "BOB"],
    "SAIL": ["SAIL", "STEEL AUTHORITY"],
    "BPCL": ["BPCL", "BHARAT PETROLEUM"],
    "BEL": ["BEL", "BHARAT ELECTRONICS"],
}

POSITIVE_KEYWORDS = (
    "surge",
    "jumps",
    "beat",
    "beats",
    "order win",
    "bags order",
    "upgrade",
    "rally",
    "profit rises",
    "profit jumps",
    "approval",
    "record high",
    "expansion",
    "buyback",
    "dividend",
    "outperform",
)

NEGATIVE_KEYWORDS = (
    "probe",
    "penalty",
    "fine",
    "fraud",
    "downgrade",
    "plunge",
    "slump",
    "crash",
    "loss",
    "default",
    "sebi notice",
    "warning",
    "ban",
    "lawsuit",
    "raid",
    "resigns",
)


@dataclass(frozen=True)
class NewsItem:
    symbol: str
    headline: str
    sentiment: str  # POSITIVE, NEGATIVE, NEUTRAL
    source_url: str = ""


def classify_headline_sentiment(headline: str) -> str:
    """Classify financial headline sentiment using word-boundary catalyst keywords."""
    lower = headline.lower()
    pos_hits = sum(1 for kw in POSITIVE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", lower))
    neg_hits = sum(1 for kw in NEGATIVE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", lower))
    if neg_hits > pos_hits:
        return "NEGATIVE"
    if pos_hits > neg_hits:
        return "POSITIVE"
    return "NEUTRAL"


def parse_rss_items(xml_text: str, tracked_symbols: Optional[List[str]] = None) -> List[NewsItem]:
    """Parse RSS XML text and match headlines to tracked symbols."""
    root = ET.fromstring(xml_text)
    items: List[NewsItem] = []
    allowed = {s.upper() for s in tracked_symbols} if tracked_symbols else set(SYMBOL_ALIASES.keys())

    for item_el in root.findall(".//item"):
        title_el = item_el.find("title")
        if title_el is None or not title_el.text:
            continue
        headline = title_el.text.strip()
        upper = headline.upper()

        matched_sym: Optional[str] = None
        for sym in allowed:
            aliases = SYMBOL_ALIASES.get(sym, [sym])
            if any(alias in upper for alias in aliases):
                matched_sym = sym
                break

        if matched_sym is None:
            continue

        sentiment = classify_headline_sentiment(headline)
        if sentiment == "NEUTRAL":
            continue

        items.append(NewsItem(symbol=matched_sym, headline=headline, sentiment=sentiment))
    return items


class LiveNewsScanner:
    """Polls public RSS feeds with TTL caching to avoid slowing down the trading loop."""

    def __init__(
        self,
        feed_urls: Optional[List[str]] = None,
        refresh_interval_seconds: float = 180.0,
        http_client: Any = None,
    ) -> None:
        self.feed_urls = feed_urls or list(DEFAULT_RSS_FEEDS)
        self.refresh_interval = float(refresh_interval_seconds)
        self._http_client = http_client
        self._last_fetch: float = 0.0
        self._last_items: List[NewsItem] = []
        self._seen_headlines: set[str] = set()

    def fetch_latest(self, tracked_symbols: List[str], force: bool = False) -> List[NewsItem]:
        now = time.monotonic()
        if not force and (now - self._last_fetch) < self.refresh_interval:
            return []

        self._last_fetch = now
        collected: List[NewsItem] = []

        for url in self.feed_urls:
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(url)
                else:
                    transport = httpx.HTTPTransport(local_address="0.0.0.0")
                    with httpx.Client(transport=transport, timeout=5.0, follow_redirects=True) as client:
                        resp = client.get(url)
                if getattr(resp, "status_code", 200) >= 400:
                    continue
                collected.extend(parse_rss_items(resp.text, tracked_symbols=tracked_symbols))
            except Exception:
                continue

        self._last_items = collected
        fresh: List[NewsItem] = []
        for item in collected:
            key = f"{item.symbol}:{item.headline}"
            if key not in self._seen_headlines:
                self._seen_headlines.add(key)
                fresh.append(item)
        return fresh

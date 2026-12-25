"""Unit tests for live NSE RSS news scanner and AutonomousAgent news reaction."""

from agent_loop import AutonomousAgent
from config import Settings
from data_feed import SyntheticNSEDataFeed
from executor import TradeExecutor
from graph_engine import CorrelationGraphEngine
from news_feed import LiveNewsScanner, classify_headline_sentiment, parse_rss_items
from risk import RiskGuard


SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Indian Markets</title>
    <item>
      <title>TCS bags order win worth Rs 2,500 crore in Europe</title>
    </item>
    <item>
      <title>HDFC Bank faces SEBI notice and penalty probe</title>
    </item>
    <item>
      <title>Unrelated global weather update</title>
    </item>
  </channel>
</rss>
"""


class MockRSSResponse:
    status_code = 200
    text = SAMPLE_RSS


class MockRSSClient:
    def get(self, url):
        return MockRSSResponse()


def test_rss_parsing_and_sentiment():
    assert classify_headline_sentiment("Infosys profit jumps 14% YoY, beats estimates") == "POSITIVE"
    assert classify_headline_sentiment("Company faces fraud probe and penalty") == "NEGATIVE"

    items = parse_rss_items(SAMPLE_RSS, tracked_symbols=["TCS", "HDFCBANK"])
    assert len(items) == 2
    assert items[0].symbol == "TCS"
    assert items[0].sentiment == "POSITIVE"
    assert items[1].symbol == "HDFCBANK"
    assert items[1].sentiment == "NEGATIVE"


def test_agent_ingests_live_rss_intel(tmp_path):
    s = Settings(
        DRY_RUN=True,
        BROKER_PROVIDER="none",
        INITIAL_CAPITAL=100_000.0,
        ROUND_TRIP_FEE_PCT=0.0,
        SQLITE_DB_PATH=str(tmp_path / "news.db"),
        JSONL_LOG_PATH=str(tmp_path / "news.jsonl"),
    )
    feed = SyntheticNSEDataFeed(seed=42)
    graph = CorrelationGraphEngine()
    risk = RiskGuard(
        capital=100_000.0,
        round_trip_fee_pct=0.0,
        allow_fractional_qty=False,
        enable_eod_square_off=False,
    )
    executor = TradeExecutor(app_settings=s)
    scanner = LiveNewsScanner(
        feed_urls=["https://example.com/rss"],
        refresh_interval_seconds=180.0,
        http_client=MockRSSClient(),
    )
    agent = AutonomousAgent(feed, graph, risk, executor, news_scanner=scanner)

    res = agent.run_cycle(min_score=65)
    assert any("NEWS INTEL TCS (POSITIVE)" in ev for ev in res["events"])
    assert any("NEWS INTEL HDFCBANK (NEGATIVE)" in ev for ev in res["events"])
    assert feed.get_watchlist_entry("HDFCBANK").catalyst.sentiment == "NEGATIVE"

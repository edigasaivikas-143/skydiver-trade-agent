"""Unit tests for CoinDCX adapters, 5% fee guard, and fractional Rs 200 sizing."""

import json
from datetime import datetime, timedelta, timezone

from app import AgentRuntime
from config import Settings
from data_feed import CoinDCXDataFeedAdapter
from executor import CoinDCXAdapter, PaperBrokerAdapter, TradeExecutor
from risk import RiskGuard

IST = timezone(timedelta(hours=5, minutes=30))


class MockHTTPResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class MockHTTPClient:
    def __init__(self):
        self.posts = []

    def get(self, url, params=None):
        now = datetime.now(IST)
        if params and params.get("interval") == "1d":
            return MockHTTPResponse(
                [
                    {"time": int((now - timedelta(days=2)).timestamp() * 1000), "open": 8000000, "high": 8150000, "low": 7950000, "close": 8100000, "volume": 100},
                    {"time": int((now - timedelta(days=1)).timestamp() * 1000), "open": 8100000, "high": 8250000, "low": 8050000, "close": 8200000, "volume": 120},
                ]
            )
        bucket = now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
        bars = []
        for i in range(10, 0, -1):
            ts = bucket - timedelta(minutes=15 * i)
            bars.append({"time": int(ts.timestamp() * 1000), "open": 8190000, "high": 8210000, "low": 8180000, "close": 8200000, "volume": 15})
        # Forming bar
        bars.append({"time": int(bucket.timestamp() * 1000), "open": 8200000, "high": 8300000, "low": 8190000, "close": 8290000, "volume": 99})
        return MockHTTPResponse(bars)

    def post(self, url, content=None, headers=None):
        self.posts.append({"url": url, "body": json.loads(content), "headers": headers})
        return MockHTTPResponse({"orders": [{"id": "DCX-TEST-001"}]})


def test_fractional_sizing_200_inr_and_5pct_fee_guard():
    guard = RiskGuard(
        capital=200.0,
        risk_per_trade_pct=2.0,
        round_trip_fee_pct=5.0,
        allow_fractional_qty=True,
        enable_eod_square_off=False,
    )
    # 2% target move does NOT clear 5% round-trip fee -> BLOCKED
    blocked = guard.evaluate_trade(
        entry=100.0,
        stop_loss=98.0,
        rr_ratio=1.5,
        open_positions_count=0,
        realized_pnl=0.0,
        target=102.0,
    )
    assert blocked.allowed is False
    assert "round-trip fee" in blocked.reason.lower()

    # 7% target move clears 5% fee -> ALLOWED with fractional BTCINR quantity
    allowed = guard.evaluate_trade(
        entry=8_000_000.0,
        stop_loss=7_800_000.0,
        rr_ratio=2.8,
        open_positions_count=0,
        realized_pnl=0.0,
        target=8_560_000.0,
    )
    assert allowed.allowed is True
    assert 0.0 < allowed.quantity <= (200.0 / 8_000_000.0)


def test_coindcx_feed_and_hmac_order_adapter(tmp_path):
    mock_http = MockHTTPClient()
    feed = CoinDCXDataFeedAdapter(http_client=mock_http)
    closed_df = feed.get_ohlcv("BTCINR", bars=20, include_forming=False)
    assert len(closed_df) == 10
    assert float(closed_df.iloc[-1]["close"]) == 8200000.0

    s = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="coindcx",
        COINDCX_API_KEY="dcx_key",
        COINDCX_API_SECRET="dcx_secret",
        INITIAL_CAPITAL=200.0,
        ROUND_TRIP_FEE_PCT=5.0,
        ALLOW_FRACTIONAL_QTY=True,
        SQLITE_DB_PATH=str(tmp_path / "dcx.db"),
        JSONL_LOG_PATH=str(tmp_path / "dcx.jsonl"),
    )
    rt = AgentRuntime(app_settings=s, http_client=mock_http)
    assert rt.executor.dry_run is False
    assert isinstance(rt.executor.broker, CoinDCXAdapter)
    assert rt.get_market_status() == "CRYPTO 24/7 (COINDCX)"

    rec = rt.executor.execute_entry("BTCINR", "LONG", 0.000024, 8200000.0, 8000000.0, 8700000.0, 85)
    assert rec.trade_id == "DCX-TEST-001"
    assert mock_http.posts[0]["headers"]["X-AUTH-APIKEY"] == "dcx_key"
    assert len(mock_http.posts[0]["headers"]["X-AUTH-SIGNATURE"]) == 64

    # In DRY_RUN=True, CoinDCX feed still works in paper mode
    s_dry = Settings(
        DRY_RUN=True,
        BROKER_PROVIDER="coindcx",
        INITIAL_CAPITAL=200.0,
        SQLITE_DB_PATH=str(tmp_path / "dcx_dry.db"),
        JSONL_LOG_PATH=str(tmp_path / "dcx_dry.jsonl"),
    )
    rt_dry = AgentRuntime(app_settings=s_dry, http_client=mock_http)
    assert rt_dry.executor.dry_run is True
    assert isinstance(rt_dry.executor.broker, PaperBrokerAdapter)

"""Unit tests for Zerodha Kite Connect adapters (mocked KiteConnect client)."""

from datetime import datetime, timedelta, timezone

from app import AgentRuntime
from config import Settings
from data_feed import KiteDataFeedAdapter
from executor import PaperBrokerAdapter, TradeExecutor, ZerodhaKiteAdapter

IST = timezone(timedelta(hours=5, minutes=30))


class MockKiteClient:
    def __init__(self) -> None:
        self.orders = []

    def ltp(self, keys):
        return {
            k: {"instrument_token": 1000 + idx, "last_price": 4100.0 + idx * 10}
            for idx, k in enumerate(keys)
        }

    def historical_data(self, token, from_dt, to_dt, interval):
        now = datetime.now(IST)
        if interval == "day":
            return [
                {"date": now - timedelta(days=2), "open": 4000, "high": 4080, "low": 3980, "close": 4050, "volume": 100000},
                {"date": now - timedelta(days=1), "open": 4050, "high": 4120, "low": 4020, "close": 4100, "volume": 120000},
            ]
        # 5minute bars: 10 closed bars + 1 current forming bar
        bucket = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0)
        bars = []
        for i in range(10, 0, -1):
            ts = bucket - timedelta(minutes=5 * i)
            bars.append({"date": ts, "open": 4090.0, "high": 4110.0, "low": 4085.0, "close": 4105.0, "volume": 5000})
        # Forming bar at current bucket (must be excluded when include_forming=False)
        bars.append({"date": bucket, "open": 4105.0, "high": 4200.0, "low": 4100.0, "close": 4195.0, "volume": 99999})
        return bars

    def place_order(self, **kwargs):
        self.orders.append(kwargs)
        return f"KITE-{len(self.orders)}"


def test_kite_data_feed_excludes_forming_candle():
    mock_kite = MockKiteClient()
    universe = [
        {
            "symbol": "TCS",
            "sector": "IT",
            "base_price": 4100.0,
            "catalyst": True,
            "catalyst_type": "Q3_EARNINGS_BEAT",
            "headline": "Beat",
            "days_since_event": 3,
            "eps_surprise_pct": 5.0,
        }
    ]
    feed = KiteDataFeedAdapter(
        api_key="key",
        access_token="tok",
        universe=universe,
        kite_client=mock_kite,
    )
    closed_df = feed.get_ohlcv("TCS", bars=20, include_forming=False)
    assert len(closed_df) == 10
    assert float(closed_df.iloc[-1]["close"]) == 4105.0

    all_df = feed.get_ohlcv("TCS", bars=20, include_forming=True)
    assert len(all_df) == 11
    assert bool(all_df.iloc[-1]["is_closed"]) is False


def test_kite_executor_places_entry_sl_and_exit_orders(tmp_path):
    mock_kite = MockKiteClient()
    s = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="kite",
        KITE_API_KEY="api_key",
        KITE_API_SECRET="api_secret",
        KITE_ACCESS_TOKEN="access_token",
        SQLITE_DB_PATH=str(tmp_path / "kite.db"),
        JSONL_LOG_PATH=str(tmp_path / "kite.jsonl"),
    )
    assert s.is_live_mode_allowed is True

    broker = ZerodhaKiteAdapter("api_key", "access_token", kite_client=mock_kite)
    executor = TradeExecutor(app_settings=s, broker=broker)
    assert executor.dry_run is False

    rec = executor.execute_entry("TCS", "LONG", 10, 4100.0, 4080.0, 4140.0, 90)
    assert rec.mode == "LIVE"
    assert len(mock_kite.orders) == 2
    assert mock_kite.orders[0]["transaction_type"] == "BUY"
    assert mock_kite.orders[0]["order_type"] == "LIMIT"
    assert mock_kite.orders[1]["transaction_type"] == "SELL"
    assert mock_kite.orders[1]["order_type"] == "SL"
    assert mock_kite.orders[1]["trigger_price"] == 4080.0

    closed = executor.close_position(rec.trade_id, exit_price=4140.0, reason="AUTO_TARGET_HIT")
    assert closed is not None
    assert closed.realized_pnl == 400.0
    assert len(mock_kite.orders) == 3
    assert mock_kite.orders[2]["transaction_type"] == "SELL"
    assert mock_kite.orders[2]["order_type"] == "LIMIT"


def test_runtime_selects_kite_only_when_live_allowed(tmp_path):
    mock_kite = MockKiteClient()
    live_settings = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="kite",
        KITE_API_KEY="k",
        KITE_API_SECRET="s",
        KITE_ACCESS_TOKEN="t",
        SQLITE_DB_PATH=str(tmp_path / "rt.db"),
        JSONL_LOG_PATH=str(tmp_path / "rt.jsonl"),
    )
    rt_live = AgentRuntime(app_settings=live_settings, kite_client=mock_kite)
    assert rt_live.executor.dry_run is False
    assert isinstance(rt_live.data_feed, KiteDataFeedAdapter)
    assert isinstance(rt_live.executor.broker, ZerodhaKiteAdapter)

    # Missing secret -> falls back to DRY_RUN paper mode
    incomplete_settings = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="kite",
        KITE_API_KEY="k",
        KITE_API_SECRET="",
        KITE_ACCESS_TOKEN="t",
        SQLITE_DB_PATH=str(tmp_path / "rt2.db"),
        JSONL_LOG_PATH=str(tmp_path / "rt2.jsonl"),
    )
    rt_safe = AgentRuntime(app_settings=incomplete_settings, kite_client=mock_kite)
    assert rt_safe.executor.dry_run is True
    assert isinstance(rt_safe.executor.broker, PaperBrokerAdapter)


def test_kite_persists_sl_id_syncs_fill_price_and_blocks_rejected_order(tmp_path):
    class RichMockKiteClient(MockKiteClient):
        def __init__(self) -> None:
            self.placed = []
            self.cancelled = []
            self.force_reject = False

        def place_order(self, **kwargs):
            self.placed.append(kwargs)
            return f"KITE-{len(self.placed)}"

        def order_history(self, order_id):
            if self.force_reject:
                return [{"order_id": order_id, "status": "REJECTED", "average_price": 0.0, "status_message": "Insufficient funds"}]
            return [{"order_id": order_id, "status": "COMPLETE", "average_price": 158.44, "status_message": ""}]

        def orders(self):
            return [
                {"order_id": "ORPHAN-99", "tradingsymbol": "TATASTEEL", "status": "TRIGGER PENDING", "order_type": "SL"}
            ]

        def cancel_order(self, variety, order_id):
            self.cancelled.append(order_id)
            return order_id

    mock_kite = RichMockKiteClient()
    s = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="kite",
        KITE_API_KEY="k",
        KITE_API_SECRET="s",
        KITE_ACCESS_TOKEN="t",
        SQLITE_DB_PATH=str(tmp_path / "persist.db"),
        JSONL_LOG_PATH=str(tmp_path / "persist.jsonl"),
    )

    broker1 = ZerodhaKiteAdapter("k", "t", kite_client=mock_kite)
    ex1 = TradeExecutor(app_settings=s, broker=broker1)
    # Signal price 158.16, actual fill average_price 158.44
    rec = ex1.execute_entry("TATASTEEL", "LONG", 14, 158.16, 156.25, 161.96, 90)
    assert rec.entry_price == 158.44
    assert rec.sl_order_id == "KITE-2"

    # Simulate server restart: brand-new broker & executor reloading from SQLite
    broker2 = ZerodhaKiteAdapter("k", "t", kite_client=mock_kite)
    ex2 = TradeExecutor(app_settings=s, broker=broker2)
    assert broker2._sl_orders[rec.trade_id] == "KITE-2"

    # Closing after restart cancels both persisted SL and any orphan pending SL on Kite
    ex2.close_position(rec.trade_id, exit_price=159.0, reason="MANUAL_CLOSE")
    assert "KITE-2" in mock_kite.cancelled
    assert "ORPHAN-99" in mock_kite.cancelled

    # Async broker REJECTED must raise and NOT leave a phantom open position
    mock_kite.force_reject = True
    try:
        ex2.execute_entry("NTPC", "SHORT", 7, 319.0, 323.0, 311.0, 85)
        assert False, "Expected RuntimeError for rejected order"
    except RuntimeError as exc:
        assert "Insufficient funds" in str(exc)
    assert len(ex2.open_positions) == 0

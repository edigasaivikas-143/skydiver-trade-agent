"""Unit tests for DRY_RUN isolation, SQLite/JSONL logging, and kill-switch behavior."""

import json
import sqlite3

import pytest

from config import Settings
from executor import TradeExecutor, ZerodhaKiteAdapter


def test_dry_run_isolation_blocks_live_without_credentials(tmp_path):
    s = Settings(
        DRY_RUN=False,
        BROKER_PROVIDER="kite",
        KITE_API_KEY="",
        SQLITE_DB_PATH=str(tmp_path / "test.db"),
        JSONL_LOG_PATH=str(tmp_path / "test.jsonl"),
    )
    assert s.is_live_mode_allowed is False
    executor = TradeExecutor(app_settings=s)
    assert executor.dry_run is True

    # Attempting to attach a live broker while dry_run=True must raise
    executor_bad = TradeExecutor(
        app_settings=s,
        broker=ZerodhaKiteAdapter(api_key="k", access_token="t"),
    )
    with pytest.raises(RuntimeError, match="DRY_RUN"):
        executor_bad.execute_entry("TCS", "LONG", 10, 4000.0, 3980.0, 4040.0, 80)


def test_kill_switch_closes_positions_and_logs(tmp_path):
    db_path = tmp_path / "trades.db"
    jsonl_path = tmp_path / "trades.jsonl"
    s = Settings(
        DRY_RUN=True,
        SQLITE_DB_PATH=str(db_path),
        JSONL_LOG_PATH=str(jsonl_path),
    )
    executor = TradeExecutor(app_settings=s)
    t1 = executor.execute_entry("TCS", "LONG", 10, 4100.0, 4080.0, 4140.0, 85)
    assert t1.mode == "DRY_RUN"
    assert len(executor.open_positions) == 1

    closed = executor.close_all_positions(price_lookup={"TCS": 4110.0}, reason="KILL_SWITCH")
    assert len(closed) == 1
    assert closed[0].status == "CLOSED"
    assert closed[0].realized_pnl == 100.0
    assert len(executor.open_positions) == 0

    # Verify SQLite persistence
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status, close_reason, realized_pnl FROM trades WHERE trade_id = ?", (t1.trade_id,)).fetchone()
    assert row == ("CLOSED", "KILL_SWITCH", 100.0)

    # Verify JSONL persistence
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert [l["event"] for l in lines] == ["TRADE_OPENED", "TRADE_CLOSED"]

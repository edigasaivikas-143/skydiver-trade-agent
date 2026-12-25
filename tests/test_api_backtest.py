"""Integration tests for Backtester and FastAPI endpoints (/webhook/breakout, /api/kill-switch)."""

from fastapi.testclient import TestClient

import app as app_module
from backtester import Backtester, generate_synthetic_history
from config import Settings


def test_backtester_produces_metrics_and_equity_curve():
    history = generate_synthetic_history(days=6, bars_per_day=50, seed=77)
    bt = Backtester(initial_capital=100_000.0, min_confluence_score=55)
    res = bt.run(history=history, bars_per_day=50)
    assert len(res.equity_curve) > 0
    assert res.total_trades >= 1
    assert 0.0 <= res.win_rate_pct <= 100.0
    assert res.max_drawdown_pct >= 0.0


def test_api_webhook_and_kill_switch(tmp_path):
    orig_runtime = app_module.runtime
    app_module.runtime = app_module.AgentRuntime(
        app_settings=Settings(
            DRY_RUN=True,
            BROKER_PROVIDER="none",
            INITIAL_CAPITAL=100_000.0,
            ROUND_TRIP_FEE_PCT=0.0,
            MIN_CONFLUENCE_SCORE=65,
            ALLOW_FRACTIONAL_QTY=False,
            SQLITE_DB_PATH=str(tmp_path / "api.db"),
            JSONL_LOG_PATH=str(tmp_path / "api.jsonl"),
        )
    )
    try:
        with TestClient(app_module.app) as client:
            app_module.runtime.risk_guard.resume()

            state_res = client.get("/api/state")
            assert state_res.status_code == 200
            assert state_res.json()["mode"] == "DRY_RUN"

            wh_res = client.post(
                "/webhook/breakout",
                json={"symbol": "TCS", "direction": "LONG", "resistance": 4000.0},
            )
            assert wh_res.status_code == 200
            body = wh_res.json()
            assert body["executed"] is True
            assert body["mode"] == "DRY_RUN"

            ks_res = client.post("/api/kill-switch")
            assert ks_res.status_code == 200
            assert ks_res.json()["status"] == "HALTED"
            assert ks_res.json()["closed_count"] >= 1

            blocked = client.post(
                "/webhook/breakout",
                json={"symbol": "TCS", "direction": "LONG", "resistance": 4000.0},
            )
            assert blocked.status_code == 200
            assert blocked.json()["executed"] is False
            assert "halted" in blocked.json()["reason"].lower()

            app_module.runtime.risk_guard.resume()
    finally:
        app_module.runtime = orig_runtime

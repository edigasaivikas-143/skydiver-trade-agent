"""Unit tests for position sizing and Hard Risk Guard blocking."""

from datetime import datetime, timedelta, timezone

from risk import RiskGuard

IST = timezone(timedelta(hours=5, minutes=30))


def test_position_sizing_math():
    guard = RiskGuard(capital=100_000.0, risk_per_trade_pct=1.0)
    # Risk budget = 1,000 INR; stop distance = 10 INR -> qty = 100
    qty, risk_amt = guard.compute_position_size(entry=500.0, stop_loss=490.0)
    assert qty == 100
    assert risk_amt == 1000.0


def test_risk_gate_blocks_daily_loss_max_positions_low_rr_and_square_off():
    guard = RiskGuard(
        capital=100_000.0,
        risk_per_trade_pct=1.0,
        max_daily_loss_pct=3.0,
        max_open_positions=2,
        min_rr_ratio=1.2,
        square_off_time_ist="15:15",
    )
    morning = datetime(2026, 12, 18, 10, 30, tzinfo=IST)

    # 1. Valid trade passes
    ok = guard.evaluate_trade(
        entry=500.0,
        stop_loss=490.0,
        rr_ratio=1.5,
        open_positions_count=0,
        realized_pnl=0.0,
        now_ist=morning,
    )
    assert ok.allowed is True
    assert ok.quantity == 100

    # 2. Daily max loss circuit breaker (>= 3.0% loss = -3000)
    blocked_loss = guard.evaluate_trade(
        entry=500.0,
        stop_loss=490.0,
        rr_ratio=1.5,
        open_positions_count=0,
        realized_pnl=-3000.0,
        now_ist=morning,
    )
    assert blocked_loss.allowed is False
    assert "circuit breaker" in blocked_loss.reason.lower()

    # 3. Max open positions cap (2/2)
    blocked_pos = guard.evaluate_trade(
        entry=500.0,
        stop_loss=490.0,
        rr_ratio=1.5,
        open_positions_count=2,
        realized_pnl=0.0,
        now_ist=morning,
    )
    assert blocked_pos.allowed is False
    assert "max open positions" in blocked_pos.reason.lower()

    # 4. Low Reward-to-Risk (< 1.2)
    blocked_rr = guard.evaluate_trade(
        entry=500.0,
        stop_loss=490.0,
        rr_ratio=1.1,
        open_positions_count=0,
        realized_pnl=0.0,
        now_ist=morning,
    )
    assert blocked_rr.allowed is False
    assert "reward-to-risk" in blocked_rr.reason.lower()

    # 5. Past 15:15 IST square-off cutoff
    eod = datetime(2026, 12, 18, 15, 16, tzinfo=IST)
    blocked_eod = guard.evaluate_trade(
        entry=500.0,
        stop_loss=490.0,
        rr_ratio=1.5,
        open_positions_count=0,
        realized_pnl=0.0,
        now_ist=eod,
    )
    assert blocked_eod.allowed is False
    assert "square-off" in blocked_eod.reason.lower()

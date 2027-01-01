"""Unit & integration tests for AutonomousAgent buy/SL/target & dynamic factor reactions."""

from agent_loop import AutonomousAgent
from config import Settings
from data_feed import SyntheticNSEDataFeed
from executor import TradeExecutor
from graph_engine import CorrelationGraphEngine
from risk import RiskGuard


def _setup_agent(tmp_path):
    s = Settings(
        DRY_RUN=True,
        BROKER_PROVIDER="none",
        INITIAL_CAPITAL=100_000.0,
        RISK_PER_TRADE_PCT=1.0,
        ROUND_TRIP_FEE_PCT=0.0,
        ALLOW_FRACTIONAL_QTY=False,
        SQLITE_DB_PATH=str(tmp_path / "agent.db"),
        JSONL_LOG_PATH=str(tmp_path / "agent.jsonl"),
    )
    feed = SyntheticNSEDataFeed(seed=42)
    graph = CorrelationGraphEngine()
    risk = RiskGuard(
        capital=100_000.0,
        risk_per_trade_pct=1.0,
        round_trip_fee_pct=0.0,
        allow_fractional_qty=False,
        enable_eod_square_off=False,
    )
    executor = TradeExecutor(app_settings=s)
    agent = AutonomousAgent(feed, graph, risk, executor)
    return feed, executor, agent


def test_autonomous_agent_buys_and_manages_sl_target(tmp_path):
    feed, executor, agent = _setup_agent(tmp_path)

    res = agent.run_cycle(min_score=65)
    assert res["status"] == "ACTIVE"
    assert len(executor.open_positions) >= 1

    # Re-running on the exact same closed candle must NOT immediately SL-exit
    first_id = next(iter(executor.open_positions.keys()))
    pos = executor.open_positions[first_id]
    agent.run_cycle(min_score=65)
    assert first_id in executor.open_positions

    # Advance to next closed candle and trigger SL hit
    feed.step_bar()
    df = feed._bars[pos.symbol]
    closed_idx = df[df["is_closed"]].index[-1]
    if pos.direction == "LONG":
        df.loc[closed_idx, "low"] = pos.stop_loss - 1.0
    else:
        df.loc[closed_idx, "high"] = pos.stop_loss + 1.0

    res2 = agent.run_cycle(min_score=65)
    assert first_id not in executor.open_positions
    assert any(
        t.close_reason == "AUTO_SL_HIT"
        for t in executor.trade_history
        if t.trade_id == first_id
    )
    assert any("AUTO_SL_HIT" in ev for ev in res2["events"])


def test_autonomous_agent_reacts_to_negative_news_and_trailing_sl(tmp_path):
    feed, executor, agent = _setup_agent(tmp_path)
    agent.run_cycle(min_score=65)
    assert len(executor.open_positions) >= 1

    # Pick an open LONG position, advance to next closed bar, and simulate 1R profit
    long_pos = next((p for p in executor.open_positions.values() if p.direction == "LONG"), None)
    assert long_pos is not None
    feed.step_bar()
    risk_dist = abs(long_pos.target - long_pos.entry_price) / 2.0
    df = feed._bars[long_pos.symbol]
    closed_idx = df[df["is_closed"]].index[-1]
    # Move close up by 1.1R (still below 2R target)
    df.loc[closed_idx, "close"] = round(long_pos.entry_price + 1.1 * risk_dist, 2)
    df.loc[closed_idx, "high"] = round(long_pos.entry_price + 1.2 * risk_dist, 2)
    df.loc[closed_idx, "low"] = round(long_pos.entry_price + 0.5 * risk_dist, 2)

    res_trail = agent.run_cycle(min_score=65)
    assert long_pos.stop_loss > long_pos.entry_price
    assert any("TRAIL SL" in ev for ev in res_trail["events"])

    # Now inject breaking NEGATIVE news on that symbol while keeping candle low above trailed SL -> must exit via NEWS_RISK_EXIT
    df.loc[closed_idx, "low"] = long_pos.stop_loss + 0.5
    feed.update_news_catalyst(
        symbol=long_pos.symbol,
        headline="Regulatory probe announced",
        sentiment="NEGATIVE",
    )
    res_news = agent.run_cycle(min_score=65)
    assert long_pos.trade_id not in executor.open_positions
    assert any(
        t.close_reason == "NEWS_RISK_EXIT"
        for t in executor.trade_history
        if t.trade_id == long_pos.trade_id
    )
    assert any("NEWS RISK EXIT" in ev for ev in res_news["events"])


def test_autonomous_agent_trails_profit_above_target(tmp_path):
    feed, executor, agent = _setup_agent(tmp_path)
    agent.run_cycle(min_score=65)
    long_pos = next((p for p in executor.open_positions.values() if p.direction == "LONG"), None)
    assert long_pos is not None

    orig_target = long_pos.target
    feed.step_bar()
    df = feed._bars[long_pos.symbol]
    closed_idx = df[df["is_closed"]].index[-1]
    # Price hits/exceeds 2R target -> should trail SL above entry and extend target
    df.loc[closed_idx, "high"] = orig_target + 5.0
    df.loc[closed_idx, "low"] = long_pos.entry_price + 1.0
    df.loc[closed_idx, "close"] = orig_target + 2.0

    res_trail = agent.run_cycle(min_score=65)
    assert long_pos.trade_id in executor.open_positions
    assert long_pos.stop_loss > long_pos.entry_price
    assert long_pos.target > orig_target
    assert any("TRAIL PROFIT" in ev for ev in res_trail["events"])

    # Next bar pulls back to hit the trailed profit SL -> closes with TRAILING_PROFIT_EXIT
    feed.step_bar()
    df2 = feed._bars[long_pos.symbol]
    closed_idx2 = df2[df2["is_closed"]].index[-1]
    df2.loc[closed_idx2, "low"] = long_pos.stop_loss - 1.0
    res_exit = agent.run_cycle(min_score=65)
    assert long_pos.trade_id not in executor.open_positions
    closed = next(t for t in executor.trade_history if t.trade_id == long_pos.trade_id)
    assert closed.close_reason == "TRAILING_PROFIT_EXIT"
    assert closed.realized_pnl > 0
    assert any("TRAILING_PROFIT_EXIT" in ev for ev in res_exit["events"])


def test_stepped_ratcheting_trailing_sl_never_loosens(tmp_path):
    feed, executor, agent = _setup_agent(tmp_path)
    agent.run_cycle(min_score=65)
    long_pos = next((p for p in executor.open_positions.values() if p.direction == "LONG"), None)
    assert long_pos is not None

    risk_dist = abs(long_pos.target - long_pos.entry_price) / 2.0

    def _set_bar(mult_close: float):
        feed.step_bar()
        df = feed._bars[long_pos.symbol]
        idx = df[df["is_closed"]].index[-1]
        close_px = round(long_pos.entry_price + mult_close * risk_dist, 2)
        df.loc[idx, "close"] = close_px
        df.loc[idx, "high"] = round(close_px + 0.05 * risk_dist, 2)
        df.loc[idx, "low"] = round(long_pos.entry_price + max(0.0, mult_close - 0.1) * risk_dist, 2)
        return agent.run_cycle(min_score=65)

    # +0.45R -> at least NET BREAKEVEN (or tighter 85%/90% peak-retention lock!)
    r1 = _set_bar(0.45)
    assert long_pos.stop_loss >= round(long_pos.entry_price, 2)
    sl_after_r1 = long_pos.stop_loss
    assert any("TRAIL SL" in ev for ev in r1["events"])

    # +0.85R -> locks strictly higher than +0.40R (85%/90% peak retention)
    r2 = _set_bar(0.85)
    expected_r2 = round(long_pos.entry_price + 0.40 * risk_dist, 2)
    assert long_pos.stop_loss >= max(sl_after_r1, expected_r2)
    sl_after_r2 = long_pos.stop_loss
    assert any("TRAIL SL" in ev for ev in r2["events"])

    # +1.30R -> locks strictly higher than +0.80R (90% peak retention)
    r3 = _set_bar(1.30)
    expected_r3 = round(long_pos.entry_price + 0.80 * risk_dist, 2)
    assert long_pos.stop_loss >= max(sl_after_r2, expected_r3)
    sl_after_r3 = long_pos.stop_loss
    assert any("TRAIL SL" in ev for ev in r3["events"])

    # Slight pullback to +0.95R breaches the locked 90% peak SL (~+1.17R) -> locks real profit automatically!
    res_exit = _set_bar(0.95)
    assert long_pos.trade_id not in executor.open_positions
    closed = next(t for t in executor.trade_history if t.trade_id == long_pos.trade_id)
    assert closed.close_reason == "TRAILING_PROFIT_EXIT"
    assert closed.realized_pnl > 0
    assert long_pos.stop_loss == sl_after_r3
    assert any("TRAILING_PROFIT_EXIT" in ev for ev in res_exit["events"])


def test_momentum_giveback_guard_protects_green_trade(tmp_path):
    feed, executor, agent = _setup_agent(tmp_path)
    agent.run_cycle(min_score=65)
    long_pos = next((p for p in executor.open_positions.values() if p.direction == "LONG"), None)
    assert long_pos is not None

    # Bar 1: spikes up +0.50% (peaks green)
    feed.step_bar()
    df = feed._bars[long_pos.symbol]
    idx1 = df[df["is_closed"]].index[-1]
    peak_px = round(long_pos.entry_price * 1.005, 2)
    df.loc[idx1, "close"] = peak_px
    df.loc[idx1, "high"] = peak_px
    df.loc[idx1, "low"] = long_pos.entry_price
    agent.run_cycle(min_score=65)
    assert long_pos.trade_id in executor.open_positions

    # Bar 2: pulls back to +0.02% -> 85% peak-retention SL (or giveback guard) closes cleanly in profit!
    feed.step_bar()
    df2 = feed._bars[long_pos.symbol]
    idx2 = df2[df2["is_closed"]].index[-1]
    pullback_px = round(long_pos.entry_price * 1.0002, 2)
    df2.loc[idx2, "close"] = pullback_px
    df2.loc[idx2, "high"] = pullback_px
    df2.loc[idx2, "low"] = pullback_px
    feed.get_ltp = lambda sym: pullback_px
    res = agent.run_cycle(min_score=65)
    assert long_pos.trade_id not in executor.open_positions
    closed = next(t for t in executor.trade_history if t.trade_id == long_pos.trade_id)
    assert closed.close_reason in ("TRAILING_PROFIT_EXIT", "MOMENTUM_GIVEBACK_EXIT")
    assert closed.realized_pnl > 0
    assert any(("TRAILING_PROFIT_EXIT" in ev or "MOMENTUM GIVEBACK EXIT" in ev) for ev in res["events"])

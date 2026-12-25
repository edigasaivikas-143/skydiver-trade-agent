"""Event-driven 5-minute OHLCV Backtester for Skydiver Trade Agent.

Replays closed 5-min bars with zero look-ahead bias, applies configurable
brokerage + slippage per trade, and outputs win rate, profit factor, max
drawdown, net PnL, Sharpe approximation, and equity curve JSON for the UI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import settings
from data_feed import CatalystInfo, DEFAULT_NSE_UNIVERSE, PivotLevels
from graph_engine import CorrelationGraphEngine
from risk import RiskGuard
from signals import evaluate_confluence

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class BacktestTrade:
    symbol: str
    direction: str
    quantity: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    costs: float
    net_pnl: float
    exit_reason: str
    entry_time: str
    exit_time: str
    confluence_score: int


@dataclass
class BacktestResult:
    initial_capital: float
    final_equity: float
    net_pnl: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    max_drawdown_pct: float
    sharpe_approx: float
    equity_curve: List[Dict[str, object]]
    trades: List[Dict[str, object]]


def generate_synthetic_history(
    days: int = 8,
    bars_per_day: int = 60,
    seed: int = 101,
) -> Dict[str, pd.DataFrame]:
    """Generate multi-day 5-min OHLCV bars for all default NSE symbols."""
    rng = np.random.default_rng(seed)
    total_bars = days * bars_per_day
    start_dt = datetime(2026, 12, 1, 9, 15, tzinfo=IST)

    timestamps: List[datetime] = []
    for d in range(days):
        day_start = start_dt + timedelta(days=d)
        for b in range(bars_per_day):
            timestamps.append(day_start + timedelta(minutes=5 * b))

    sectors = sorted({item["sector"] for item in DEFAULT_NSE_UNIVERSE})
    sector_shocks = {
        sec: rng.normal(0.00015, 0.0024, size=total_bars) for sec in sectors
    }
    market_shock = rng.normal(0.00008, 0.0012, size=total_bars)

    history: Dict[str, pd.DataFrame] = {}
    for idx, item in enumerate(DEFAULT_NSE_UNIVERSE):
        sym = item["symbol"]
        sec = item["sector"]
        price = float(item["base_price"])
        base_vol = 42_000.0 + idx * 7_500.0

        idio = rng.normal(0.0, 0.0011, size=total_bars)
        rets = 0.55 * sector_shocks[sec] + 0.30 * market_shock + 0.45 * idio

        # Inject periodic momentum breakouts + volume surges
        for k in range(28, total_bars - 5, 37):
            if idx % 2 == 0:
                rets[k] = 0.0062
            else:
                rets[k] = -0.0060

        rows = []
        for i in range(total_bars):
            o = price
            c = round(o * (1.0 + rets[i]), 2)
            spread = abs(c - o) + o * float(rng.uniform(0.0004, 0.0013))
            h = round(max(o, c) + spread * 0.25, 2)
            l = round(min(o, c) - spread * 0.20, 2)
            vol = int(base_vol * float(rng.uniform(0.75, 1.25)))
            if abs(rets[i]) > 0.0045:
                vol = int(base_vol * 1.9)
            rows.append(
                {
                    "timestamp": timestamps[i],
                    "open": round(o, 2),
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": vol,
                    "is_closed": True,
                }
            )
            price = c

        history[sym] = pd.DataFrame(rows)
    return history


class Backtester:
    """Bar-by-bar event-driven backtester with brokerage & slippage modeling."""

    def __init__(
        self,
        initial_capital: float = settings.INITIAL_CAPITAL,
        brokerage_per_order: float = settings.BACKTEST_BROKERAGE_PER_ORDER,
        slippage_pct: float = settings.BACKTEST_SLIPPAGE_PCT,
        min_confluence_score: int = 60,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.brokerage_per_order = float(brokerage_per_order)
        self.slippage_pct = float(slippage_pct)
        self.min_confluence_score = int(min_confluence_score)

    def run(
        self,
        history: Optional[Dict[str, pd.DataFrame]] = None,
        bars_per_day: int = 60,
    ) -> BacktestResult:
        if history is None:
            history = generate_synthetic_history(days=8, bars_per_day=bars_per_day)

        symbols = sorted(history.keys())
        min_len = min(len(df) for df in history.values())
        if min_len < 30:
            raise ValueError("Need at least 30 bars per symbol for backtesting")

        catalyst_map = {
            item["symbol"]: CatalystInfo(
                symbol=item["symbol"],
                sector=item["sector"],
                has_catalyst=bool(item["catalyst"]),
                catalyst_type=item["catalyst_type"],
                headline=item["headline"],
                days_since_event=item["days_since_event"],
                eps_surprise_pct=float(item["eps_surprise_pct"]),
            )
            for item in DEFAULT_NSE_UNIVERSE
        }

        graph_engine = CorrelationGraphEngine()
        risk_guard = RiskGuard(capital=self.initial_capital)

        equity = self.initial_capital
        daily_pnl = 0.0
        open_positions: Dict[str, Dict] = {}
        closed_trades: List[BacktestTrade] = []
        equity_curve: List[Dict[str, object]] = []

        warmup = 25
        for bar_idx in range(warmup, min_len):
            is_day_start = (bar_idx % bars_per_day) == 0
            is_day_end = ((bar_idx + 1) % bars_per_day) == 0
            if is_day_start:
                daily_pnl = 0.0
                risk_guard.capital = equity

            # 1. Check exits on existing open positions using current closed bar
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                bar = history[sym].iloc[bar_idx]
                high_px = float(bar["high"])
                low_px = float(bar["low"])
                close_px = float(bar["close"])
                ts_str = str(bar["timestamp"])

                exit_px: Optional[float] = None
                exit_reason = ""
                if pos["direction"] == "LONG":
                    if low_px <= pos["stop_loss"]:
                        exit_px = pos["stop_loss"] * (1.0 - self.slippage_pct / 100.0)
                        exit_reason = "STOP_LOSS"
                    elif high_px >= pos["target"]:
                        exit_px = pos["target"] * (1.0 - self.slippage_pct / 100.0)
                        exit_reason = "TARGET"
                else:
                    if high_px >= pos["stop_loss"]:
                        exit_px = pos["stop_loss"] * (1.0 + self.slippage_pct / 100.0)
                        exit_reason = "STOP_LOSS"
                    elif low_px <= pos["target"]:
                        exit_px = pos["target"] * (1.0 + self.slippage_pct / 100.0)
                        exit_reason = "TARGET"

                if exit_px is None and is_day_end:
                    exit_px = close_px
                    exit_reason = "EOD_SQUARE_OFF"

                if exit_px is not None:
                    qty = pos["quantity"]
                    if pos["direction"] == "LONG":
                        gross = (exit_px - pos["entry_price"]) * qty
                    else:
                        gross = (pos["entry_price"] - exit_px) * qty
                    costs = 2.0 * self.brokerage_per_order
                    net = gross - costs
                    equity += net
                    daily_pnl += net
                    closed_trades.append(
                        BacktestTrade(
                            symbol=sym,
                            direction=pos["direction"],
                            quantity=qty,
                            entry_price=round(pos["entry_price"], 2),
                            exit_price=round(exit_px, 2),
                            gross_pnl=round(gross, 2),
                            costs=round(costs, 2),
                            net_pnl=round(net, 2),
                            exit_reason=exit_reason,
                            entry_time=pos["entry_time"],
                            exit_time=ts_str,
                            confluence_score=pos["score"],
                        )
                    )
                    del open_positions[sym]

            # 2. Evaluate new entries if not end of day and below max open positions
            if not is_day_end and len(open_positions) < risk_guard.max_open_positions:
                # Build returns strictly up to bar_idx (no look-ahead)
                rets_map = {}
                for s in symbols:
                    sub_close = history[s]["close"].iloc[max(0, bar_idx - 24) : bar_idx + 1]
                    rets_map[s] = sub_close.pct_change().dropna().values
                min_r = min(len(v) for v in rets_map.values())
                rets_df = pd.DataFrame({s: rets_map[s][-min_r:] for s in symbols})

                for sym in symbols:
                    if sym in open_positions or len(open_positions) >= risk_guard.max_open_positions:
                        continue
                    sub_df = history[sym].iloc[: bar_idx + 1].copy()
                    last_bar = sub_df.iloc[-1]
                    direction = "LONG" if float(last_bar["close"]) >= float(last_bar["open"]) else "SHORT"

                    peer_conf = graph_engine.check_peer_confirmation(sym, direction, rets_df)
                    pivots = PivotLevels.from_prev_day(
                        float(sub_df["high"].iloc[-15:-1].max()),
                        float(sub_df["low"].iloc[-15:-1].min()),
                        float(sub_df["close"].iloc[-2]),
                    )
                    conf = evaluate_confluence(
                        symbol=sym,
                        df=sub_df,
                        direction=direction,
                        catalyst=catalyst_map.get(sym),
                        pivots=pivots,
                        confirming_peers=peer_conf.confirming_peers,
                    )
                    if conf.total_score < self.min_confluence_score:
                        continue

                    decision = risk_guard.evaluate_trade(
                        entry=conf.entry,
                        stop_loss=conf.stop_loss,
                        rr_ratio=conf.rr_ratio,
                        open_positions_count=len(open_positions),
                        realized_pnl=daily_pnl,
                    )
                    if not decision.allowed:
                        continue

                    slip = self.slippage_pct / 100.0
                    fill_entry = (
                        conf.entry * (1.0 + slip)
                        if direction == "LONG"
                        else conf.entry * (1.0 - slip)
                    )
                    open_positions[sym] = {
                        "direction": direction,
                        "quantity": decision.quantity,
                        "entry_price": fill_entry,
                        "stop_loss": conf.stop_loss,
                        "target": conf.target,
                        "entry_time": str(last_bar["timestamp"]),
                        "score": conf.total_score,
                    }

            ts_label = str(history[symbols[0]].iloc[bar_idx]["timestamp"])
            equity_curve.append(
                {
                    "step": bar_idx - warmup,
                    "timestamp": ts_label,
                    "equity": round(equity, 2),
                }
            )

        # Compute summary metrics
        total_trades = len(closed_trades)
        wins = [t for t in closed_trades if t.net_pnl > 0]
        losses = [t for t in closed_trades if t.net_pnl <= 0]
        win_rate = round((len(wins) / total_trades) * 100.0, 2) if total_trades else 0.0

        gross_profit = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        if gross_loss > 0:
            profit_factor = round(gross_profit / gross_loss, 2)
        else:
            profit_factor = round(gross_profit, 2) if gross_profit > 0 else 0.0

        # Max drawdown from equity curve
        eq_series = pd.Series([pt["equity"] for pt in equity_curve], dtype=float)
        if not eq_series.empty:
            roll_max = eq_series.cummax()
            dd = ((roll_max - eq_series) / roll_max.replace(0, np.nan)) * 100.0
            max_dd = round(float(dd.max()), 2) if not dd.isna().all() else 0.0
        else:
            max_dd = 0.0

        # Sharpe approximation on trade returns
        if total_trades >= 2:
            trade_rets = np.array([t.net_pnl / self.initial_capital for t in closed_trades])
            std = float(np.std(trade_rets, ddof=1))
            sharpe = round(float(np.mean(trade_rets) / std) * np.sqrt(total_trades), 2) if std > 0 else 0.0
        else:
            sharpe = 0.0

        return BacktestResult(
            initial_capital=self.initial_capital,
            final_equity=round(equity, 2),
            net_pnl=round(equity - self.initial_capital, 2),
            total_trades=total_trades,
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate_pct=win_rate,
            profit_factor=profit_factor,
            max_drawdown_pct=max_dd,
            sharpe_approx=sharpe,
            equity_curve=equity_curve,
            trades=[asdict(t) for t in closed_trades],
        )


if __name__ == "__main__":
    bt = Backtester()
    res = bt.run()
    print("=== Skydiver Trade Agent Backtest Summary ===")
    print(f"Initial Capital : INR {res.initial_capital:,.2f}")
    print(f"Final Equity    : INR {res.final_equity:,.2f}")
    print(f"Net PnL         : INR {res.net_pnl:,.2f}")
    print(f"Total Trades    : {res.total_trades} (Wins: {res.winning_trades}, Losses: {res.losing_trades})")
    print(f"Win Rate        : {res.win_rate_pct:.2f}%")
    print(f"Profit Factor   : {res.profit_factor:.2f}")
    print(f"Max Drawdown    : {res.max_drawdown_pct:.2f}%")
    print(f"Sharpe (approx) : {res.sharpe_approx:.2f}")

"""Hard Risk Guard for Skydiver Trade Agent.

Enforces:
- Fixed-fractional position sizing: capital * risk_per_trade_pct / abs(entry - stop_loss)
- Daily max loss circuit breaker (default 3.0%)
- Max open positions cap (default 2)
- Minimum Reward-to-Risk ratio (>= 1.2)
- Auto square-off time gate (15:15 IST)
- Emergency kill-switch halt flag
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Optional

from config import settings

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class RiskDecision:
    """Result of evaluating a proposed trade against all risk limits."""

    allowed: bool
    quantity: float
    reason: str
    risk_amount: float
    daily_loss_used_pct: float


class RiskGuard:
    """Stateful intraday risk manager."""

    def __init__(
        self,
        capital: float = settings.INITIAL_CAPITAL,
        risk_per_trade_pct: float = settings.RISK_PER_TRADE_PCT,
        max_daily_loss_pct: float = settings.MAX_DAILY_LOSS_PCT,
        max_open_positions: int = settings.MAX_OPEN_POSITIONS,
        min_rr_ratio: float = settings.MIN_RR_RATIO,
        square_off_time_ist: str = settings.SQUARE_OFF_TIME_IST,
        round_trip_fee_pct: float = settings.ROUND_TRIP_FEE_PCT,
        allow_fractional_qty: bool = settings.ALLOW_FRACTIONAL_QTY,
        enable_eod_square_off: bool = True,
        intraday_leverage: float = 1.0,
    ) -> None:
        self.capital = float(capital)
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.max_open_positions = int(max_open_positions)
        self.min_rr_ratio = float(min_rr_ratio)
        hh, mm = (int(x) for x in square_off_time_ist.split(":"))
        self.square_off_time = time(hour=hh, minute=mm)
        self.round_trip_fee_pct = float(round_trip_fee_pct)
        self.allow_fractional_qty = bool(allow_fractional_qty)
        self.enable_eod_square_off = bool(enable_eod_square_off)
        self.intraday_leverage = max(1.0, float(intraday_leverage))
        self.halted: bool = False
        self.halt_reason: str = ""

    def halt(self, reason: str = "KILL_SWITCH") -> None:
        self.halted = True
        self.halt_reason = reason

    def resume(self) -> None:
        self.halted = False
        self.halt_reason = ""

    def is_past_square_off(self, now_ist: Optional[datetime] = None) -> bool:
        """Return True if current IST time is at or past the auto square-off cutoff (15:15 IST)."""
        if not self.enable_eod_square_off or now_ist is None:
            return False
        local_dt = now_ist.astimezone(IST) if now_ist.tzinfo else now_ist.replace(tzinfo=IST)
        return local_dt.time() >= self.square_off_time

    def compute_position_size(self, entry: float, stop_loss: float) -> tuple[float, float]:
        """Compute share/coin quantity from capital * risk_pct / abs(entry - stop_loss)."""
        stop_dist = abs(entry - stop_loss)
        if stop_dist <= 0 or entry <= 0:
            return 0, 0.0
        risk_budget = self.capital * (self.risk_per_trade_pct / 100.0)
        if self.allow_fractional_qty:
            raw_qty = risk_budget / stop_dist
            # Reserve 5% of capital for exchange fees/rounding so live orders don't 422
            max_affordable = (self.capital * 0.95) / entry
            qty = round(max(0.0, min(raw_qty, max_affordable)), 6)
            actual_risk = round(qty * stop_dist, 2)
            return qty, actual_risk

        raw_qty = math.floor(risk_budget / stop_dist)
        # Cap notional exposure to available capital * intraday MIS leverage
        max_affordable = math.floor((self.capital * self.intraday_leverage) / entry)
        qty = max(0, min(raw_qty, max_affordable))
        actual_risk = round(qty * stop_dist, 2)
        return qty, actual_risk

    def daily_loss_used_pct(self, realized_pnl: float) -> float:
        if realized_pnl >= 0:
            return 0.0
        return round((abs(realized_pnl) / self.capital) * 100.0, 2)

    def evaluate_trade(
        self,
        entry: float,
        stop_loss: float,
        rr_ratio: float,
        open_positions_count: int,
        realized_pnl: float,
        now_ist: Optional[datetime] = None,
        target: Optional[float] = None,
    ) -> RiskDecision:
        """Validate a proposed trade against every hard risk guard rule."""
        loss_pct = self.daily_loss_used_pct(realized_pnl)

        if self.halted:
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason=f"Trading halted ({self.halt_reason})",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        if self.is_past_square_off(now_ist):
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason=f"Past auto square-off cutoff ({self.square_off_time.strftime('%H:%M')} IST)",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        if loss_pct >= self.max_daily_loss_pct:
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason=f"Daily max loss circuit breaker hit ({loss_pct:.2f}% >= {self.max_daily_loss_pct:.2f}%)",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        if open_positions_count >= self.max_open_positions:
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason=f"Max open positions cap reached ({open_positions_count}/{self.max_open_positions})",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        if rr_ratio < self.min_rr_ratio:
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason=f"Reward-to-Risk {rr_ratio:.2f} below minimum {self.min_rr_ratio:.2f}",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        if self.round_trip_fee_pct > 0 and target is not None and entry > 0:
            expected_move_pct = (abs(target - entry) / entry) * 100.0
            if expected_move_pct <= self.round_trip_fee_pct:
                return RiskDecision(
                    allowed=False,
                    quantity=0,
                    reason=(
                        f"Target move {expected_move_pct:.2f}% does not clear "
                        f"round-trip fee {self.round_trip_fee_pct:.2f}%"
                    ),
                    risk_amount=0.0,
                    daily_loss_used_pct=loss_pct,
                )

        qty, actual_risk = self.compute_position_size(entry, stop_loss)
        if qty <= 0:
            return RiskDecision(
                allowed=False,
                quantity=0,
                reason="Computed position size is 0 (stop distance or capital insufficient)",
                risk_amount=0.0,
                daily_loss_used_pct=loss_pct,
            )

        return RiskDecision(
            allowed=True,
            quantity=qty,
            reason="APPROVED",
            risk_amount=actual_risk,
            daily_loss_used_pct=loss_pct,
        )

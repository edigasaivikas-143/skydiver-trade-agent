"""Autonomous Intraday Trading Agent Loop with Dynamic Factor & Risk Reactions.

Continuously:
1. Monitors open positions for SL/Target hits on closed candles.
2. Reacts dynamically to live News/Catalyst shifts, Intraday Trend Reversals
   (EMA9/EMA21/VWAP), NetworkX Graph Peer Divergence, and 1R profit trailing SL.
3. Scans the watchlist using closed-candle Multi-Factor Confluence + Graph Peer
   confirmation and executes LONG/SHORT entries when RiskGuard approves.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional

from config import settings
from data_feed import DataFeedAdapter
from executor import TradeExecutor, ZerodhaKiteAdapter
from graph_engine import CorrelationGraphEngine
from news_feed import LiveNewsScanner
from risk import RiskGuard
from signals import classify_trend, compute_indicators, evaluate_confluence

IST = timezone(timedelta(hours=5, minutes=30))


class AutonomousAgent:
    """Self-driving intraday trading loop respecting RiskGuard and DRY_RUN isolation."""

    def __init__(
        self,
        data_feed: DataFeedAdapter,
        graph_engine: CorrelationGraphEngine,
        risk_guard: RiskGuard,
        executor: TradeExecutor,
        spot_long_only: bool = False,
        news_scanner: Optional[LiveNewsScanner] = None,
    ) -> None:
        self.data_feed = data_feed
        self.graph_engine = graph_engine
        self.risk_guard = risk_guard
        self.executor = executor
        self.spot_long_only = spot_long_only
        self.news_scanner = news_scanner
        self.enabled: bool = True
        self.last_cycle_events: List[str] = []
        self.activity_log: List[str] = []
        self._entry_bar_ts: Dict[str, str] = {}
        self._peak_price: Dict[str, float] = {}
        self._rejected_cooldown: Dict[str, datetime] = {}
        self.reject_cooldown_seconds: int = 300

    def run_cycle(self, min_score: int = settings.MIN_CONFLUENCE_SCORE) -> Dict[str, Any]:
        """Execute one full monitor, dynamic risk-reaction, and scan cycle."""
        events: List[str] = []
        now_ist = datetime.now(IST)

        if self.risk_guard.halted:
            msg = f"Agent paused: RiskGuard halted ({self.risk_guard.halt_reason})"
            self.last_cycle_events = [msg]
            return {"status": "HALTED", "events": self.last_cycle_events}

        # 0. Poll live NSE RSS news (throttled by scanner TTL)
        if self.news_scanner is not None:
            tracked = [w.symbol for w in self.data_feed.get_watchlist()]
            for item in self.news_scanner.fetch_latest(tracked):
                try:
                    self.data_feed.update_news_catalyst(
                        symbol=item.symbol,
                        headline=item.headline,
                        sentiment=item.sentiment,
                        catalyst_type="LIVE_RSS_NEWS",
                    )
                    events.append(f"NEWS INTEL {item.symbol} ({item.sentiment}): {item.headline}")
                except Exception:
                    pass

        returns_df = self.data_feed.get_peer_returns(settings.GRAPH_LOOKBACK_BARS)

        # 1. Monitor open positions: SL/Target + News + Trend Reversal + Graph Divergence + Trailing SL
        for trade_id in list(self.executor.open_positions.keys()):
            pos = self.executor.open_positions[trade_id]
            df = self.data_feed.get_ohlcv(pos.symbol, bars=30, include_forming=False)
            if df.empty:
                continue

            ind_df = compute_indicators(df)
            last = ind_df.iloc[-1]
            bar_ts_str = str(last["timestamp"])
            high_px = float(last["high"])
            low_px = float(last["low"])
            close_px = float(last["close"])
            trend = classify_trend(last)
            entry_meta = self.data_feed.get_watchlist_entry(pos.symbol)

            # Skip SL/Target evaluation on the exact same closed candle that opened the trade
            if self._entry_bar_ts.get(trade_id) == bar_ts_str:
                continue

            # Track real-time High-Water-Mark (HWM) across 8s ticks & closed candle
            try:
                live_px = float(self.data_feed.get_ltp(pos.symbol) or close_px)
            except Exception:
                live_px = close_px
            if pos.direction == "LONG":
                prev_peak = self._peak_price.get(trade_id, pos.entry_price)
                peak_px = max(prev_peak, live_px, close_px)
                peak_move = peak_px - pos.entry_price
                live_pct = ((live_px - pos.entry_price) / pos.entry_price) * 100.0
            else:
                prev_peak = self._peak_price.get(trade_id, pos.entry_price)
                peak_px = min(prev_peak, live_px, close_px)
                peak_move = pos.entry_price - peak_px
                live_pct = ((pos.entry_price - live_px) / pos.entry_price) * 100.0
            self._peak_price[trade_id] = peak_px
            peak_pct = (peak_move / pos.entry_price) * 100.0 if pos.entry_price > 0 else 0.0

            # 1a. Hard SL check first; if Target is reached, trail SL up & extend Target to ride momentum!
            closed_trade = None
            risk_dist = abs(pos.target - pos.entry_price) / 2.0
            if pos.direction == "LONG":
                if low_px <= pos.stop_loss:
                    reason = "TRAILING_PROFIT_EXIT" if pos.stop_loss > pos.entry_price else "AUTO_SL_HIT"
                    closed_trade = self.executor.close_position(
                        trade_id, exit_price=pos.stop_loss, reason=reason
                    )
                elif high_px >= pos.target and risk_dist > 0:
                    # Lock in profit below current target and extend target +1R to ride runners
                    new_sl = round(max(pos.stop_loss, pos.target - risk_dist), 2)
                    new_tgt = round(pos.target + risk_dist, 2)
                    pos.stop_loss = new_sl
                    pos.target = new_tgt
                    self.executor._persist_sqlite(pos)
                    if not self.executor.dry_run and isinstance(self.executor.broker, ZerodhaKiteAdapter):
                        self.executor.broker.modify_sl_order(trade_id, pos.direction, new_sl)
                    events.append(
                        f"TRAIL PROFIT {pos.symbol}: SL -> {new_sl}, Target -> {new_tgt}"
                    )
            else:
                if high_px >= pos.stop_loss:
                    reason = "TRAILING_PROFIT_EXIT" if pos.stop_loss < pos.entry_price else "AUTO_SL_HIT"
                    closed_trade = self.executor.close_position(
                        trade_id, exit_price=pos.stop_loss, reason=reason
                    )
                elif low_px <= pos.target and risk_dist > 0:
                    new_sl = round(min(pos.stop_loss, pos.target + risk_dist), 2)
                    new_tgt = round(pos.target - risk_dist, 2)
                    pos.stop_loss = new_sl
                    pos.target = new_tgt
                    self.executor._persist_sqlite(pos)
                    if not self.executor.dry_run and isinstance(self.executor.broker, ZerodhaKiteAdapter):
                        self.executor.broker.modify_sl_order(trade_id, pos.direction, new_sl)
                    events.append(
                        f"TRAIL PROFIT {pos.symbol}: SL -> {new_sl}, Target -> {new_tgt}"
                    )

            if closed_trade is not None:
                self._peak_price.pop(trade_id, None)
                events.append(
                    f"AUTO EXIT ({closed_trade.close_reason}) {closed_trade.symbol} "
                    f"@ {closed_trade.exit_price} | PnL: {closed_trade.realized_pnl:+.2f}"
                )
                continue

            # 1a-ii. Momentum Giveback Guard: never let a +0.40% winner ride back to red
            fee_pct_early = self.risk_guard.round_trip_fee_pct
            if (
                fee_pct_early <= 0.5
                and peak_pct >= 0.40
                and live_pct <= (fee_pct_early + 0.05)
            ):
                exited = self.executor.close_position(
                    trade_id, exit_price=live_px, reason="MOMENTUM_GIVEBACK_EXIT"
                )
                if exited:
                    self._peak_price.pop(trade_id, None)
                    events.append(
                        f"MOMENTUM GIVEBACK EXIT {exited.symbol} (peak {peak_pct:+.2f}% -> {live_pct:+.2f}%) "
                        f"@ {live_px:.2f} | PnL: {exited.realized_pnl:+.2f}"
                    )
                continue

            # 1b. News / Catalyst Risk Reaction
            if entry_meta and entry_meta.catalyst.sentiment == "NEGATIVE" and pos.direction == "LONG":
                exited = self.executor.close_position(
                    trade_id, exit_price=close_px, reason="NEWS_RISK_EXIT"
                )
                if exited:
                    events.append(
                        f"NEWS RISK EXIT {exited.symbol} @ {close_px:.2f} "
                        f"({entry_meta.catalyst.headline}) | PnL: {exited.realized_pnl:+.2f}"
                    )
                continue

            # 1c. Intraday Trend Reversal Reaction (only cut underwater losses or lock net-after-fee profits)
            unrealized_pct = (
                ((close_px - pos.entry_price) / pos.entry_price) * 100.0
                if pos.direction == "LONG"
                else ((pos.entry_price - close_px) / pos.entry_price) * 100.0
            )
            fee_pct = self.risk_guard.round_trip_fee_pct
            should_cut_loss = unrealized_pct <= -0.5
            should_lock_net_profit = unrealized_pct >= (fee_pct + 0.5)

            if (
                (pos.direction == "LONG" and trend == "DOWN")
                or (pos.direction == "SHORT" and trend == "UP")
            ) and (should_cut_loss or should_lock_net_profit):
                exited = self.executor.close_position(
                    trade_id, exit_price=close_px, reason="TREND_REVERSAL_EXIT"
                )
                if exited:
                    events.append(
                        f"TREND REVERSAL EXIT {exited.symbol} ({pos.direction} -> {trend}) "
                        f"@ {close_px:.2f} | PnL: {exited.realized_pnl:+.2f}"
                    )
                continue

            # 1d. Graph Peer Divergence Reaction
            opp_dir: Literal["LONG", "SHORT"] = "SHORT" if pos.direction == "LONG" else "LONG"
            same_peers = self.graph_engine.check_peer_confirmation(pos.symbol, pos.direction, returns_df)
            opp_peers = self.graph_engine.check_peer_confirmation(pos.symbol, opp_dir, returns_df)
            unrealized = (
                (close_px - pos.entry_price) if pos.direction == "LONG" else (pos.entry_price - close_px)
            )

            if (
                not same_peers.confirmed
                and len(opp_peers.confirming_peers) >= 2
                and unrealized_pct <= -0.6
            ):
                exited = self.executor.close_position(
                    trade_id, exit_price=close_px, reason="GRAPH_DIVERGENCE_EXIT"
                )
                if exited:
                    events.append(
                        f"GRAPH DIVERGENCE EXIT {exited.symbol} (peers {', '.join(opp_peers.confirming_peers)} "
                        f"flipped {opp_dir}) @ {close_px:.2f} | PnL: {exited.realized_pnl:+.2f}"
                    )
                continue

            # 1e. Live HWM Stepped + 85%/90% Peak-Retention Trailing Stop-Loss (full position — never partial-sells)
            if risk_dist > 0:
                if fee_pct > 0.5:
                    # High-fee crypto tiers
                    tiers = [(1.75, 1.00), (1.25, 0.50), (0.75, 0.0)]
                else:
                    # NSE intraday tiers: move to net breakeven early, then ratchet profit upward
                    tiers = [(1.75, 1.25), (1.25, 0.80), (0.80, 0.40), (0.35, 0.0)]

                r_multiple = peak_move / risk_dist
                locked_r = None
                for trigger_r, lock_r in tiers:
                    if r_multiple >= trigger_r:
                        locked_r = lock_r
                        break

                # Trend-Adaptive Hybrid Peak-Retention Lock (NSE):
                # - Strong aligned trend + no peer divergence -> give 25% pullback room (75% lock; 85% >= +1.2%)
                #   so normal dips (₹100 -> ₹95 -> ₹130) don't shake out winners early.
                # - Weakening/CHOP trend, opposing candle, or peer divergence -> snap tight to 90% of peak profit!
                trend_aligned = (
                    (pos.direction == "LONG" and trend == "UP")
                    or (pos.direction == "SHORT" and trend == "DOWN")
                )
                peers_weak = (not same_peers.confirmed) and len(opp_peers.confirming_peers) >= 1
                candle_opposing = (
                    (pos.direction == "LONG" and float(last["close"]) < float(last["open"]))
                    or (pos.direction == "SHORT" and float(last["close"]) > float(last["open"]))
                )
                momentum_fading = (not trend_aligned) or peers_weak or candle_opposing

                retention_ratio = 0.0
                if fee_pct <= 0.5 and peak_pct >= 0.30:
                    if momentum_fading:
                        retention_ratio = 0.90
                    elif peak_pct >= 1.20:
                        retention_ratio = 0.85
                    else:
                        retention_ratio = 0.75

                if locked_r is not None or retention_ratio > 0.0:
                    ref_px = min(live_px, close_px) if pos.direction == "LONG" else max(live_px, close_px)
                    if pos.direction == "LONG":
                        be_px = pos.entry_price * (1.0 + fee_pct / 100.0)
                        candidates_sl = [be_px]
                        if locked_r is not None and locked_r > 0.0:
                            candidates_sl.append(pos.entry_price + locked_r * risk_dist)
                        if retention_ratio > 0.0:
                            candidates_sl.append(pos.entry_price + retention_ratio * peak_move)
                        candidate_sl = round(max(candidates_sl), 2)
                        if candidate_sl > pos.stop_loss and candidate_sl < ref_px:
                            pos.stop_loss = candidate_sl
                            self.executor._persist_sqlite(pos)
                            if not self.executor.dry_run and isinstance(self.executor.broker, ZerodhaKiteAdapter):
                                self.executor.broker.modify_sl_order(trade_id, pos.direction, candidate_sl)
                            if retention_ratio > 0.0:
                                label = f"LOCK {int(retention_ratio * 100)}% PEAK"
                            elif locked_r == 0.0:
                                label = "NET BREAKEVEN"
                            else:
                                label = f"+{locked_r:.2f}R LOCK"
                            events.append(f"TRAIL SL -> {label} {pos.symbol} @ {candidate_sl:.2f}")
                    else:
                        be_px = pos.entry_price * (1.0 - fee_pct / 100.0)
                        candidates_sl = [be_px]
                        if locked_r is not None and locked_r > 0.0:
                            candidates_sl.append(pos.entry_price - locked_r * risk_dist)
                        if retention_ratio > 0.0:
                            candidates_sl.append(pos.entry_price - retention_ratio * peak_move)
                        candidate_sl = round(min(candidates_sl), 2)
                        if candidate_sl < pos.stop_loss and candidate_sl > ref_px:
                            pos.stop_loss = candidate_sl
                            self.executor._persist_sqlite(pos)
                            if not self.executor.dry_run and isinstance(self.executor.broker, ZerodhaKiteAdapter):
                                self.executor.broker.modify_sl_order(trade_id, pos.direction, candidate_sl)
                            if retention_ratio > 0.0:
                                label = f"LOCK {int(retention_ratio * 100)}% PEAK"
                            elif locked_r == 0.0:
                                label = "NET BREAKEVEN"
                            else:
                                label = f"+{locked_r:.2f}R LOCK"
                            events.append(f"TRAIL SL -> {label} {pos.symbol} @ {candidate_sl:.2f}")

        # 2. Scan watchlist for new autonomous entries if enabled and slots available
        candidates = []
        if self.enabled and len(self.executor.open_positions) < self.risk_guard.max_open_positions:
            open_symbols = {p.symbol for p in self.executor.open_positions.values()}
            candidates = []

            max_buying_power = self.risk_guard.capital * self.risk_guard.intraday_leverage
            for entry in self.data_feed.get_watchlist():
                if entry.symbol in open_symbols:
                    continue
                cooldown_until = self._rejected_cooldown.get(entry.symbol)
                if cooldown_until is not None and now_ist < cooldown_until:
                    continue
                # Capital-aware selection: skip stocks too expensive for current capital * leverage
                if not self.risk_guard.allow_fractional_qty and entry.base_price > max_buying_power:
                    continue
                df = self.data_feed.get_ohlcv(entry.symbol, bars=75, include_forming=False)
                if len(df) < 5:
                    continue
                last_bar = df.iloc[-1]
                direction: Literal["LONG", "SHORT"] = (
                    "LONG" if float(last_bar["close"]) >= float(last_bar["open"]) else "SHORT"
                )
                if self.spot_long_only and direction == "SHORT":
                    continue
                if entry.catalyst.sentiment == "NEGATIVE" and direction == "LONG":
                    continue

                peer_conf = self.graph_engine.check_peer_confirmation(
                    entry.symbol, direction, returns_df
                )
                conf = evaluate_confluence(
                    symbol=entry.symbol,
                    df=df,
                    direction=direction,
                    catalyst=entry.catalyst,
                    pivots=entry.pivots,
                    confirming_peers=peer_conf.confirming_peers,
                )
                # NSE time-of-day & candle quality filter:
                # - Wait until 09:20 IST so the first live 5m candle closes & settles opening noise
                # - Require strong candle body (>= 45% of range) to avoid wicky fakeouts
                # - Require Score 100 during midday chop (12:00-13:15 IST)
                # - Avoid new entries after 14:55 IST
                required_score = min_score
                if not self.risk_guard.allow_fractional_qty and self.risk_guard.enable_eod_square_off:
                    candle_rng = float(last_bar["high"]) - float(last_bar["low"])
                    candle_body = abs(float(last_bar["close"]) - float(last_bar["open"]))
                    if candle_rng > 0 and (candle_body / candle_rng) < 0.45:
                        continue
                    t_now = now_ist.time()
                    if (
                        datetime.strptime("09:15", "%H:%M").time()
                        <= t_now
                        < datetime.strptime("09:20", "%H:%M").time()
                    ):
                        continue
                    if t_now >= datetime.strptime("14:55", "%H:%M").time():
                        continue
                    if (
                        datetime.strptime("12:00", "%H:%M").time()
                        <= t_now
                        < datetime.strptime("13:15", "%H:%M").time()
                    ):
                        required_score = max(min_score, 100)

                if conf.total_score >= required_score and (
                    conf.catalyst_pts > 0
                    and conf.breakout_volume_pts > 0
                    and conf.trend_alignment_pts > 0
                ):
                    candidates.append((conf, str(last_bar["timestamp"])))

            candidates.sort(key=lambda item: item[0].total_score, reverse=True)

            for conf, entry_bar_ts in candidates:
                if len(self.executor.open_positions) >= self.risk_guard.max_open_positions:
                    break
                decision = self.risk_guard.evaluate_trade(
                    entry=conf.entry,
                    stop_loss=conf.stop_loss,
                    rr_ratio=conf.rr_ratio,
                    open_positions_count=len(self.executor.open_positions),
                    realized_pnl=self.executor.realized_pnl,
                    now_ist=now_ist,
                    target=conf.target,
                )
                if not decision.allowed:
                    events.append(f"SKIP {conf.symbol} {conf.direction}: {decision.reason}")
                    continue

                try:
                    trade = self.executor.execute_entry(
                        symbol=conf.symbol,
                        direction=conf.direction,
                        quantity=decision.quantity,
                        entry_price=conf.entry,
                        stop_loss=conf.stop_loss,
                        target=conf.target,
                        confluence_score=conf.total_score,
                    )
                    self._entry_bar_ts[trade.trade_id] = entry_bar_ts
                    events.append(
                        f"AUTO {trade.direction} {trade.symbol} x{trade.quantity} @ {trade.entry_price} "
                        f"(SL {trade.stop_loss}, TGT {trade.target}, Score {trade.confluence_score})"
                    )
                except Exception as exc:
                    self._rejected_cooldown[conf.symbol] = now_ist + timedelta(
                        seconds=self.reject_cooldown_seconds
                    )
                    events.append(
                        f"ORDER FAILED {conf.symbol} {conf.direction} (cooldown {self.reject_cooldown_seconds}s): {exc}"
                    )

        if not events:
            best_txt = ""
            if candidates:
                top_conf = candidates[0][0]
                best_txt = f" | Best: {top_conf.symbol} (Score {top_conf.total_score})"
            events.append(
                f"Scan complete ({now_ist.strftime('%H:%M:%S')} IST): "
                f"{len(self.executor.open_positions)}/{self.risk_guard.max_open_positions} open{best_txt}"
            )

        ts_prefix = now_ist.strftime("%H:%M:%S IST")
        stamped = [f"[{ts_prefix}] {ev}" if not ev.startswith("[") and "IST)" not in ev else ev for ev in events]
        self.last_cycle_events = stamped[-10:]
        # Keep rolling 30-entry plain-English activity feed (avoid duplicate idle lines back-to-back)
        for line in stamped:
            if line.startswith("Scan complete") and self.activity_log and self.activity_log[-1].startswith("Scan complete"):
                self.activity_log[-1] = line
            else:
                self.activity_log.append(line)
        self.activity_log = self.activity_log[-30:]
        return {
            "status": "ACTIVE" if self.enabled else "PAUSED",
            "events": self.last_cycle_events,
            "activity_log": list(reversed(self.activity_log)),
            "open_positions": [asdict(t) for t in self.executor.open_positions.values()],
        }

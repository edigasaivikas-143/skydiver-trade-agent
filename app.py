"""FastAPI + WebSocket backend for Skydiver Trade Agent."""

from __future__ import annotations

import asyncio
import ctypes
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

from agent_loop import AutonomousAgent
from backtester import Backtester
from config import Settings, settings
from data_feed import (
    CoinDCXDataFeedAdapter,
    DataFeedAdapter,
    KiteDataFeedAdapter,
    SyntheticNSEDataFeed,
    YahooNSEDataFeed,
)
from executor import (
    CoinDCXAdapter,
    PaperBrokerAdapter,
    TradeExecutor,
    ZerodhaKiteAdapter,
)
from graph_engine import CorrelationGraphEngine
from news_feed import LiveNewsScanner
from risk import RiskGuard
from signals import evaluate_confluence

IST = timezone(timedelta(hours=5, minutes=30))
STATIC_DIR = Path(__file__).resolve().parent / "static"


class BreakoutWebhookPayload(BaseModel):
    """Validated payload for POST /webhook/breakout (JSON or form)."""

    symbol: str = Field(..., min_length=1, max_length=24)
    direction: Literal["LONG", "SHORT"] = Field(default="LONG")
    resistance: Optional[float] = Field(default=None, gt=0)
    support: Optional[float] = Field(default=None, gt=0)
    target: Optional[float] = Field(default=None, gt=0)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Symbol must be alphanumeric")
        return cleaned

    @field_validator("direction", mode="before")
    @classmethod
    def normalize_direction(cls, v: Any) -> str:
        return str(v).strip().upper()


class BacktestRequest(BaseModel):
    days: int = Field(default=8, ge=2, le=30)
    brokerage_per_order: float = Field(default=settings.BACKTEST_BROKERAGE_PER_ORDER, ge=0.0)
    slippage_pct: float = Field(default=settings.BACKTEST_SLIPPAGE_PCT, ge=0.0, le=2.0)
    min_confluence_score: int = Field(default=60, ge=0, le=100)


class NewsEventRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=24)
    headline: str = Field(..., min_length=3, max_length=200)
    sentiment: Literal["POSITIVE", "NEUTRAL", "NEGATIVE"] = Field(default="NEGATIVE")
    catalyst_type: str = Field(default="BREAKING_NEWS")


class AgentRuntime:
    """Holds runtime state for the trading agent."""

    def __init__(
        self,
        app_settings: Settings = settings,
        kite_client: Any = None,
        http_client: Any = None,
    ) -> None:
        self.settings = app_settings
        is_crypto = app_settings.BROKER_PROVIDER == "coindcx"

        if is_crypto:
            dcx_feed = CoinDCXDataFeedAdapter(http_client=http_client)
            self.data_feed: DataFeedAdapter = dcx_feed
            if app_settings.is_live_mode_allowed:
                broker = CoinDCXAdapter(
                    api_key=app_settings.COINDCX_API_KEY,
                    api_secret=app_settings.COINDCX_API_SECRET,
                    precision_map=dcx_feed.precision_map,
                    http_client=http_client,
                )
            else:
                broker = PaperBrokerAdapter()
        elif app_settings.BROKER_PROVIDER == "kite":
            if app_settings.is_live_mode_allowed:
                try:
                    self.data_feed = KiteDataFeedAdapter(
                        api_key=app_settings.KITE_API_KEY,
                        access_token=app_settings.KITE_ACCESS_TOKEN,
                        kite_client=kite_client,
                    )
                except Exception:
                    # Free Kite Personal apps lack quote/historical API -> use free live Yahoo 5m NSE feed
                    self.data_feed = YahooNSEDataFeed()
                broker = ZerodhaKiteAdapter(
                    api_key=app_settings.KITE_API_KEY,
                    access_token=app_settings.KITE_ACCESS_TOKEN,
                    kite_client=kite_client,
                )
            else:
                # DRY_RUN with BROKER_PROVIDER=kite: use live 5m NSE candles on paper unless mocked in tests
                self.data_feed = (
                    SyntheticNSEDataFeed(seed=42)
                    if kite_client is not None
                    else YahooNSEDataFeed()
                )
                broker = PaperBrokerAdapter()
        else:
            self.data_feed = SyntheticNSEDataFeed(seed=42)
            broker = PaperBrokerAdapter()

        self.graph_engine = CorrelationGraphEngine()
        self.risk_guard = RiskGuard(
            capital=app_settings.INITIAL_CAPITAL,
            risk_per_trade_pct=app_settings.RISK_PER_TRADE_PCT,
            max_daily_loss_pct=app_settings.MAX_DAILY_LOSS_PCT,
            max_open_positions=app_settings.MAX_OPEN_POSITIONS,
            min_rr_ratio=app_settings.MIN_RR_RATIO,
            square_off_time_ist=app_settings.SQUARE_OFF_TIME_IST,
            round_trip_fee_pct=app_settings.ROUND_TRIP_FEE_PCT,
            allow_fractional_qty=app_settings.ALLOW_FRACTIONAL_QTY or is_crypto,
            enable_eod_square_off=not is_crypto,
            intraday_leverage=5.0 if app_settings.BROKER_PROVIDER == "kite" else 1.0,
        )
        self.executor = TradeExecutor(app_settings=app_settings, broker=broker)
        self.agent = AutonomousAgent(
            data_feed=self.data_feed,
            graph_engine=self.graph_engine,
            risk_guard=self.risk_guard,
            executor=self.executor,
            spot_long_only=is_crypto,
            news_scanner=None if is_crypto else LiveNewsScanner(),
        )
        self.ws_clients: Set[WebSocket] = set()
        self._last_square_off_date: Optional[str] = None

    def get_market_status(self, now_ist: Optional[datetime] = None) -> str:
        if self.settings.BROKER_PROVIDER == "coindcx":
            return "CRYPTO 24/7 (COINDCX)"
        now = now_ist or datetime.now(IST)
        t = now.time()
        if now.weekday() >= 5:
            return "WEEKEND (SYNTHETIC)"
        if t.hour < 9 or (t.hour == 9 and t.minute < 15):
            return "PRE-MARKET"
        if t.hour > 15 or (t.hour == 15 and t.minute >= 30):
            return "POST-MARKET (SYNTHETIC)"
        return "NSE OPEN"

    def build_watchlist_snapshot(self) -> List[Dict[str, Any]]:
        returns_df = self.data_feed.get_peer_returns(settings.GRAPH_LOOKBACK_BARS)
        rows: List[Dict[str, Any]] = []
        for entry in self.data_feed.get_watchlist():
            try:
                df = self.data_feed.get_ohlcv(entry.symbol, bars=75, include_forming=False)
                if len(df) < 5:
                    continue
                last_bar = df.iloc[-1]
                # Infer natural direction from last closed bar
                inferred_dir: Literal["LONG", "SHORT"] = (
                    "LONG" if float(last_bar["close"]) >= float(last_bar["open"]) else "SHORT"
                )
                peer_conf = self.graph_engine.check_peer_confirmation(
                    entry.symbol, inferred_dir, returns_df
                )
                conf = evaluate_confluence(
                    symbol=entry.symbol,
                    df=df,
                    direction=inferred_dir,
                    catalyst=entry.catalyst,
                    pivots=entry.pivots,
                    confirming_peers=peer_conf.confirming_peers,
                )
                rows.append(
                    {
                        "symbol": entry.symbol,
                        "sector": entry.sector,
                        "ltp": conf.entry,
                        "catalyst_active": entry.catalyst.is_active(settings.CATALYST_WINDOW_DAYS),
                        "catalyst_type": entry.catalyst.catalyst_type,
                        "catalyst_headline": entry.catalyst.headline,
                        "pivots": asdict(entry.pivots),
                        "direction": conf.direction,
                        "score": conf.total_score,
                        "breakdown": {
                            "catalyst": conf.catalyst_pts,
                            "breakout_vol": conf.breakout_volume_pts,
                            "candle": conf.candle_structure_pts,
                            "trend": conf.trend_alignment_pts,
                            "graph": conf.graph_peer_pts,
                        },
                        "trend": conf.trend,
                        "pattern": conf.pattern_name,
                        "volume_ratio": conf.volume_ratio,
                        "confirming_peers": conf.confirming_peers,
                        "entry": conf.entry,
                        "stop_loss": conf.stop_loss,
                        "target": conf.target,
                        "rr_ratio": conf.rr_ratio,
                    }
                )
            except Exception:
                continue
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows

    def get_state_snapshot(self) -> Dict[str, Any]:
        watchlist = self.build_watchlist_snapshot()
        ltp_map = {row["symbol"]: float(row["ltp"]) for row in watchlist}
        realized = self.executor.realized_pnl

        open_list = []
        total_unrealized = 0.0
        for t in self.executor.open_positions.values():
            d = asdict(t)
            cur_px = ltp_map.get(t.symbol, t.entry_price)
            try:
                live_df = self.data_feed.get_ohlcv(t.symbol, bars=2, include_forming=True)
                if not live_df.empty:
                    cur_px = float(live_df.iloc[-1]["close"])
            except Exception:
                pass
            upnl = (
                (cur_px - t.entry_price) * t.quantity
                if t.direction == "LONG"
                else (t.entry_price - cur_px) * t.quantity
            )
            upnl = round(upnl, 2)
            total_unrealized += upnl
            d["current_price"] = round(cur_px, 2)
            d["unrealized_pnl"] = upnl
            open_list.append(d)

        total_unrealized = round(total_unrealized, 2)
        open_upnl_map = {item["trade_id"]: item["unrealized_pnl"] for item in open_list}
        open_px_map = {item["trade_id"]: item["current_price"] for item in open_list}

        # Estimate Zerodha intraday equity charges (brokerage + STT + exchange + SEBI + stamp + GST)
        est_charges = 0.0
        for t in self.executor.trade_history:
            exit_px = (
                float(t.exit_price)
                if t.status == "CLOSED" and t.exit_price is not None
                else float(open_px_map.get(t.trade_id, t.entry_price))
            )
            buy_px = t.entry_price if t.direction == "LONG" else exit_px
            sell_px = exit_px if t.direction == "LONG" else t.entry_price
            buy_val = buy_px * t.quantity
            sell_val = sell_px * t.quantity
            turnover = buy_val + sell_val
            brk = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
            stt = 0.00025 * sell_val
            exch = 0.0000297 * turnover
            sebi = 0.000001 * turnover
            stamp = 0.00003 * buy_val
            gst = 0.18 * (brk + exch + sebi)
            est_charges += brk + stt + exch + sebi + stamp + gst
        est_charges = round(est_charges, 2)
        gross_total = round(realized + total_unrealized, 2)
        net_after_tax = round(gross_total - est_charges, 2)

        history_list = []
        for t in reversed(self.executor.trade_history[-50:]):
            d = asdict(t)
            if t.status == "OPEN" and t.trade_id in open_upnl_map:
                d["unrealized_pnl"] = open_upnl_map[t.trade_id]
            history_list.append(d)

        return {
            "timestamp": datetime.now(IST).isoformat(),
            "mode": "DRY_RUN" if self.executor.dry_run else "LIVE",
            "auto_agent_enabled": self.agent.enabled,
            "agent_events": self.agent.last_cycle_events,
            "activity_log": list(reversed(self.agent.activity_log)),
            "halted": self.risk_guard.halted,
            "halt_reason": self.risk_guard.halt_reason,
            "market_status": self.get_market_status(),
            "capital": self.risk_guard.capital,
            "realized_pnl": realized,
            "unrealized_pnl": total_unrealized,
            "total_pnl": gross_total,
            "estimated_charges": est_charges,
            "net_pnl_after_tax": net_after_tax,
            "daily_loss_used_pct": self.risk_guard.daily_loss_used_pct(realized),
            "max_daily_loss_pct": self.risk_guard.max_daily_loss_pct,
            "max_open_positions": self.risk_guard.max_open_positions,
            "open_positions_count": len(self.executor.open_positions),
            "open_positions": open_list,
            "trade_history": history_list,
            "watchlist": watchlist,
            "graph": self.graph_engine.get_snapshot(),
        }

    async def broadcast_state(self) -> None:
        if not self.ws_clients:
            return
        snapshot = await asyncio.to_thread(self.get_state_snapshot)
        payload = json.dumps({"type": "STATE_UPDATE", "data": snapshot})
        stale: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.ws_clients.discard(ws)


runtime = AgentRuntime()


async def _eod_square_off_scheduler() -> None:
    """Background hook checking every 30s for 15:15 IST auto square-off."""
    while True:
        try:
            now_ist = datetime.now(IST)
            today_str = now_ist.date().isoformat()
            if (
                runtime.risk_guard.is_past_square_off(now_ist)
                and runtime._last_square_off_date != today_str
                and len(runtime.executor.open_positions) > 0
            ):
                prices = {
                    e.symbol: float(
                        runtime.data_feed.get_ohlcv(e.symbol, bars=2).iloc[-1]["close"]
                    )
                    for e in runtime.data_feed.get_watchlist()
                }
                runtime.executor.close_all_positions(
                    price_lookup=prices, reason="AUTO_SQUARE_OFF_1515_IST"
                )
                runtime._last_square_off_date = today_str
                await runtime.broadcast_state()
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(30)


async def _autonomous_agent_scheduler() -> None:
    """Background autonomous loop: keeps Windows awake & runs buy/SL/sell cycle every 8s."""
    while True:
        try:
            if sys.platform == "win32":
                # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            await asyncio.sleep(8)
            if runtime.agent.enabled and not runtime.risk_guard.halted:
                await asyncio.to_thread(runtime.data_feed.step_bar)
                await asyncio.to_thread(runtime.agent.run_cycle)
                await runtime.broadcast_state()
        except asyncio.CancelledError:
            break
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    eod_task = asyncio.create_task(_eod_square_off_scheduler())
    agent_task = asyncio.create_task(_autonomous_agent_scheduler())
    try:
        yield
    finally:
        eod_task.cancel()
        agent_task.cancel()
        for t in (eod_task, agent_task):
            try:
                await t
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="Skydiver Trade Agent",
    description="Portable intraday NSE trading & analysis agent with Graph Confluence & Hard Risk Guard",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard(request_token: Optional[str] = None) -> FileResponse:
    if request_token and settings.KITE_API_KEY and settings.KITE_API_SECRET:
        try:
            from kiteconnect import KiteConnect  # type: ignore

            kite = KiteConnect(api_key=settings.KITE_API_KEY)
            session = kite.generate_session(request_token, api_secret=settings.KITE_API_SECRET)
            access_token = session.get("access_token", "")
            if access_token:
                env_path = Path(__file__).resolve().parent / ".env"
                if env_path.exists():
                    lines = env_path.read_text(encoding="utf-8").splitlines()
                    new_lines = []
                    found = False
                    for line in lines:
                        if line.startswith("KITE_ACCESS_TOKEN="):
                            new_lines.append(f"KITE_ACCESS_TOKEN={access_token}")
                            found = True
                        else:
                            new_lines.append(line)
                    if not found:
                        new_lines.append(f"KITE_ACCESS_TOKEN={access_token}")
                    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                settings.KITE_ACCESS_TOKEN = access_token
        except Exception:
            pass
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return await asyncio.to_thread(runtime.get_state_snapshot)


@app.post("/webhook/breakout")
async def receive_breakout_webhook(request: Request) -> Dict[str, Any]:
    """Accept JSON or form-encoded breakout webhook and evaluate Confluence + Risk Guard."""
    content_type = request.headers.get("content-type", "")
    raw_data: Dict[str, Any]
    if "application/json" in content_type:
        try:
            raw_data = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}")
    else:
        form = await request.form()
        raw_data = {k: (v if v != "" else None) for k, v in form.items()}

    try:
        payload = BreakoutWebhookPayload(**raw_data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors())

    entry_meta = runtime.data_feed.get_watchlist_entry(payload.symbol)
    if entry_meta is None:
        raise HTTPException(status_code=404, detail=f"Symbol '{payload.symbol}' not in watchlist")

    df = runtime.data_feed.get_ohlcv(payload.symbol, bars=75, include_forming=False)
    returns_df = runtime.data_feed.get_peer_returns(settings.GRAPH_LOOKBACK_BARS)
    peer_conf = runtime.graph_engine.check_peer_confirmation(
        payload.symbol, payload.direction, returns_df
    )

    confluence = evaluate_confluence(
        symbol=payload.symbol,
        df=df,
        direction=payload.direction,
        catalyst=entry_meta.catalyst,
        pivots=entry_meta.pivots,
        resistance=payload.resistance,
        support=payload.support,
        target_override=payload.target,
        confirming_peers=peer_conf.confirming_peers,
    )

    if confluence.total_score < runtime.settings.MIN_CONFLUENCE_SCORE:
        return {
            "accepted": False,
            "executed": False,
            "reason": f"Confluence score {confluence.total_score} < minimum {runtime.settings.MIN_CONFLUENCE_SCORE}",
            "confluence": asdict(confluence),
        }

    decision = runtime.risk_guard.evaluate_trade(
        entry=confluence.entry,
        stop_loss=confluence.stop_loss,
        rr_ratio=confluence.rr_ratio,
        open_positions_count=len(runtime.executor.open_positions),
        realized_pnl=runtime.executor.realized_pnl,
    )

    if not decision.allowed:
        return {
            "accepted": False,
            "executed": False,
            "reason": decision.reason,
            "confluence": asdict(confluence),
            "risk_decision": asdict(decision),
        }

    trade = runtime.executor.execute_entry(
        symbol=payload.symbol,
        direction=payload.direction,
        quantity=decision.quantity,
        entry_price=confluence.entry,
        stop_loss=confluence.stop_loss,
        target=confluence.target,
        confluence_score=confluence.total_score,
    )
    await runtime.broadcast_state()

    return {
        "accepted": True,
        "executed": True,
        "mode": trade.mode,
        "trade": asdict(trade),
        "confluence": asdict(confluence),
        "risk_decision": asdict(decision),
    }


@app.post("/api/kill-switch")
async def trigger_kill_switch() -> Dict[str, Any]:
    """Emergency kill-switch: halt trading and close all open positions."""
    runtime.risk_guard.halt("KILL_SWITCH_TRIGGERED")
    prices = {
        e.symbol: float(runtime.data_feed.get_ohlcv(e.symbol, bars=2).iloc[-1]["close"])
        for e in runtime.data_feed.get_watchlist()
    }
    closed = runtime.executor.close_all_positions(price_lookup=prices, reason="KILL_SWITCH")
    await runtime.broadcast_state()
    return {
        "status": "HALTED",
        "closed_count": len(closed),
        "closed_trades": [asdict(c) for c in closed],
    }


@app.post("/api/resume")
async def resume_trading() -> Dict[str, Any]:
    runtime.risk_guard.resume()
    await runtime.broadcast_state()
    return {"status": "ACTIVE", "halted": False}


@app.post("/api/tick")
async def advance_synthetic_tick() -> Dict[str, Any]:
    """Advance synthetic 5-min market feed by 1 closed bar and run agent cycle."""
    await asyncio.to_thread(runtime.data_feed.step_bar)
    if runtime.agent.enabled and not runtime.risk_guard.halted:
        await asyncio.to_thread(runtime.agent.run_cycle)
    snapshot = await asyncio.to_thread(runtime.get_state_snapshot)
    await runtime.broadcast_state()
    return snapshot


@app.post("/api/reset-paper")
async def reset_paper_session() -> Dict[str, Any]:
    """Reset DRY_RUN paper trades and resume RiskGuard."""
    if not runtime.executor.dry_run:
        raise HTTPException(status_code=403, detail="Reset disabled in LIVE mode")
    runtime.executor.reset_paper_history()
    runtime.risk_guard.resume()
    await runtime.broadcast_state()
    return {"status": "RESET_OK"}


@app.post("/api/agent/toggle")
async def toggle_auto_agent() -> Dict[str, Any]:
    """Toggle autonomous buy/SL/sell agent loop ON or OFF."""
    runtime.agent.enabled = not runtime.agent.enabled
    await runtime.broadcast_state()
    return {"auto_agent_enabled": runtime.agent.enabled}


@app.post("/api/agent/cycle")
async def run_agent_cycle_now() -> Dict[str, Any]:
    """Trigger one immediate autonomous scan & SL/Target management cycle."""
    res = await asyncio.to_thread(runtime.agent.run_cycle)
    await runtime.broadcast_state()
    return res


@app.post("/api/news")
async def ingest_news_event(req: NewsEventRequest) -> Dict[str, Any]:
    """Update live news/catalyst sentiment for a symbol and trigger immediate agent reaction."""
    try:
        entry = runtime.data_feed.update_news_catalyst(
            symbol=req.symbol,
            headline=req.headline,
            sentiment=req.sentiment,
            catalyst_type=req.catalyst_type,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Symbol '{req.symbol}' not in watchlist")

    reaction = runtime.agent.run_cycle()
    await runtime.broadcast_state()
    return {
        "updated_symbol": entry.symbol,
        "sentiment": entry.catalyst.sentiment,
        "headline": entry.catalyst.headline,
        "agent_reaction": reaction,
    }


@app.get("/api/backtest")
async def get_default_backtest() -> Dict[str, Any]:
    brokerage = 0.0 if settings.INITIAL_CAPITAL < 1000 else settings.BACKTEST_BROKERAGE_PER_ORDER
    bt = Backtester(initial_capital=100_000.0 if settings.INITIAL_CAPITAL < 1000 else settings.INITIAL_CAPITAL, brokerage_per_order=brokerage)
    res = await asyncio.to_thread(bt.run)
    return asdict(res)


@app.post("/api/backtest")
async def run_custom_backtest(req: BacktestRequest) -> Dict[str, Any]:
    from backtester import generate_synthetic_history

    history = generate_synthetic_history(days=req.days)
    bt = Backtester(
        brokerage_per_order=req.brokerage_per_order,
        slippage_pct=req.slippage_pct,
        min_confluence_score=req.min_confluence_score,
    )
    res = await asyncio.to_thread(bt.run, history)
    return asdict(res)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime.ws_clients.add(websocket)
    try:
        await websocket.send_text(
            json.dumps({"type": "STATE_UPDATE", "data": runtime.get_state_snapshot()})
        )
        while True:
            msg = await websocket.receive_text()
            if msg == "PING":
                await websocket.send_text(json.dumps({"type": "PONG"}))
    except WebSocketDisconnect:
        runtime.ws_clients.discard(websocket)
    except Exception:
        runtime.ws_clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=settings.HOST, port=settings.PORT, reload=False)

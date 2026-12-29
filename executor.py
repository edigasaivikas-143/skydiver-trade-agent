"""Trade Executor, Broker Adapter Interfaces, and SQLite + JSONL Trade Logger.

Strictly enforces `DRY_RUN=True` isolation: real broker orders can NEVER be placed
unless `DRY_RUN=False` AND valid broker API credentials are explicitly configured.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from config import Settings, settings

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class TradeRecord:
    """Represents an open or closed simulated/live trade."""

    trade_id: str
    symbol: str
    direction: Literal["LONG", "SHORT"]
    quantity: float
    entry_price: float
    stop_loss: float
    target: float
    confluence_score: int
    mode: Literal["DRY_RUN", "LIVE"]
    status: Literal["OPEN", "CLOSED"]
    opened_at: str
    exit_price: Optional[float] = None
    closed_at: Optional[str] = None
    realized_pnl: float = 0.0
    close_reason: str = ""
    sl_order_id: str = ""


class BrokerAdapter(ABC):
    """Abstract broker execution interface for Zerodha Kite Connect / DhanHQ."""

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        order_type: str = "MARKET",
        price: Optional[float] = None,
    ) -> str:
        """Submit order to broker and return broker order ID."""


class PaperBrokerAdapter(BrokerAdapter):
    """Simulated paper-trading broker adapter."""

    def place_order(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        order_type: str = "MARKET",
        price: Optional[float] = None,
    ) -> str:
        return f"PAPER-{uuid.uuid4().hex[:10].upper()}"


class ZerodhaKiteAdapter(BrokerAdapter):
    """Live Zerodha Kite Connect adapter (`kiteconnect`) for NSE MIS intraday orders."""

    def __init__(
        self,
        api_key: str,
        access_token: str,
        kite_client: Any = None,
    ) -> None:
        if not api_key or not access_token:
            raise ValueError("Zerodha Kite credentials missing")
        self.api_key = api_key
        self.access_token = access_token
        self._kite_client = kite_client
        self._sl_orders: Dict[str, str] = {}

    @property
    def kite(self) -> Any:
        if self._kite_client is None:
            import socket
            import urllib3.util.connection as urllib3_cn
            from kiteconnect import KiteConnect  # type: ignore

            # Force IPv4 so orders always originate from the registered static IPv4
            urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
            client = KiteConnect(api_key=self.api_key)
            client.set_access_token(self.access_token)
            self._kite_client = client
        return self._kite_client

    @staticmethod
    def _round_tick(px: float, tick: float = 0.05) -> float:
        return round(round(px / tick) * tick, 2)

    def place_order(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        order_type: str = "MARKET",
        price: Optional[float] = None,
        trigger_price: Optional[float] = None,
    ) -> str:
        tx_type = "BUY" if direction == "LONG" else "SELL"
        norm_type = order_type.upper()

        # SEBI 2026 rule: API MARKET orders without market protection are rejected -> convert to marketable LIMIT
        if norm_type == "MARKET" and price is not None:
            norm_type = "LIMIT"
            slip = 1.005 if direction == "LONG" else 0.995
            price = self._round_tick(float(price) * slip)
        elif norm_type == "SL-M" and trigger_price is not None:
            norm_type = "SL"
            trigger_price = self._round_tick(float(trigger_price))
            slip = 1.005 if direction == "LONG" else 0.995
            price = self._round_tick(trigger_price * slip)

        kwargs: Dict[str, Any] = {
            "variety": "regular",
            "exchange": "NSE",
            "tradingsymbol": symbol.upper(),
            "transaction_type": tx_type,
            "quantity": int(quantity),
            "product": "MIS",
            "order_type": norm_type,
        }
        if norm_type in ("LIMIT", "SL") and price is not None:
            kwargs["price"] = self._round_tick(float(price))
        if trigger_price is not None:
            kwargs["trigger_price"] = self._round_tick(float(trigger_price))
        order_id = self.kite.place_order(**kwargs)
        return str(order_id)

    def cancel_order(self, order_id: str) -> None:
        """Cancel a pending regular order (e.g. orphan SL order on early exit)."""
        try:
            self.kite.cancel_order(variety="regular", order_id=str(order_id))
        except Exception:
            pass

    def get_order_status(self, order_id: str) -> tuple[str, float, str]:
        """Return (status, average_price, status_message) for a Kite order."""
        try:
            history = self.kite.order_history(order_id=str(order_id))
            if history:
                latest = history[-1]
                return (
                    str(latest.get("status", "")).upper(),
                    float(latest.get("average_price") or 0.0),
                    str(latest.get("status_message") or ""),
                )
        except Exception:
            pass
        return ("", 0.0, "")

    def cancel_open_sl_orders_for_symbol(self, symbol: str) -> int:
        """Cancel any TRIGGER PENDING / OPEN SL orders on Kite for `symbol`."""
        cancelled = 0
        try:
            orders = self.kite.orders()
            for o in orders:
                if (
                    str(o.get("tradingsymbol", "")).upper() == symbol.upper()
                    and str(o.get("status", "")).upper() in ("TRIGGER PENDING", "OPEN")
                    and str(o.get("order_type", "")).upper() in ("SL", "SL-M")
                ):
                    self.cancel_order(str(o["order_id"]))
                    cancelled += 1
        except Exception:
            pass
        return cancelled

    def modify_sl_order(
        self,
        trade_id: str,
        entry_direction: Literal["LONG", "SHORT"],
        new_trigger_price: float,
    ) -> None:
        """Modify an active Zerodha SL order when trailing to breakeven or profit."""
        sl_id = self._sl_orders.get(trade_id)
        if not sl_id:
            return
        exit_dir: Literal["LONG", "SHORT"] = "SHORT" if entry_direction == "LONG" else "LONG"
        trig = self._round_tick(float(new_trigger_price))
        slip = 1.005 if exit_dir == "LONG" else 0.995
        limit_px = self._round_tick(trig * slip)
        try:
            self.kite.modify_order(
                variety="regular",
                order_id=str(sl_id),
                order_type="SL",
                trigger_price=trig,
                price=limit_px,
            )
        except Exception:
            pass

    def place_sl_order(
        self,
        symbol: str,
        entry_direction: Literal["LONG", "SHORT"],
        quantity: int,
        trigger_price: float,
    ) -> str:
        """Place protective SL exit order opposite to entry direction."""
        exit_dir: Literal["LONG", "SHORT"] = "SHORT" if entry_direction == "LONG" else "LONG"
        return self.place_order(
            symbol=symbol,
            direction=exit_dir,
            quantity=quantity,
            order_type="SL-M",
            trigger_price=round(trigger_price, 2),
        )


class DhanHQAdapter(BrokerAdapter):
    """Placeholder adapter for DhanHQ (`dhanhq`)."""

    def __init__(self, client_id: str, access_token: str) -> None:
        if not client_id or not access_token:
            raise ValueError("DhanHQ credentials missing")
        self.client_id = client_id
        self.access_token = access_token

    def place_order(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        order_type: str = "MARKET",
        price: Optional[float] = None,
    ) -> str:
        raise NotImplementedError(
            "Install `dhanhq` and wire dhan.place_order() for live NSE execution."
        )


class CoinDCXAdapter(BrokerAdapter):
    """Live CoinDCX Spot API adapter using HMAC-SHA256 signed requests."""

    CREATE_ORDER_URL = "https://api.coindcx.com/exchange/v1/orders/create"
    QTY_PRECISION = {
        "BTCINR": 5,
        "ETHINR": 4,
        "SOLINR": 3,
        "BNBINR": 3,
        "XRPINR": 1,
        "ADAINR": 1,
    }

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        market_map: Optional[Dict[str, str]] = None,
        precision_map: Optional[Dict[str, int]] = None,
        http_client: Any = None,
    ) -> None:
        if not api_key or not api_secret:
            raise ValueError("CoinDCX API key and secret are required")
        self.api_key = api_key
        self.api_secret = api_secret
        self.market_map = market_map or {}
        if precision_map:
            self.QTY_PRECISION = {**self.QTY_PRECISION, **precision_map}
        self._http_client = http_client

    def _sign_body(self, body: Dict[str, Any]) -> tuple[str, str]:
        json_body = json.dumps(body, separators=(",", ":"))
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            json_body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return json_body, signature

    def place_order(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        order_type: str = "MARKET",
        price: Optional[float] = None,
    ) -> str:
        import httpx

        sym = symbol.upper()
        market = self.market_map.get(sym, sym)
        side = "buy" if direction == "LONG" else "sell"
        dcx_order_type = "market_order" if order_type.upper() == "MARKET" else "limit_order"
        prec = self.QTY_PRECISION.get(market, 4)
        rounded_qty = int(round(float(quantity))) if prec == 0 else round(float(quantity), prec)

        payload: Dict[str, Any] = {
            "side": side,
            "order_type": dcx_order_type,
            "market": market,
            "total_quantity": rounded_qty,
            "timestamp": int(round(time.time() * 1000)),
        }
        if dcx_order_type == "limit_order" and price is not None:
            payload["price_per_unit"] = float(price)

        json_body, signature = self._sign_body(payload)
        headers = {
            "Content-Type": "application/json",
            "X-AUTH-APIKEY": self.api_key,
            "X-AUTH-SIGNATURE": signature,
        }

        if self._http_client is not None:
            resp = self._http_client.post(self.CREATE_ORDER_URL, content=json_body, headers=headers)
        else:
            transport = httpx.HTTPTransport(local_address="0.0.0.0")
            with httpx.Client(transport=transport, timeout=10.0) as client:
                resp = client.post(self.CREATE_ORDER_URL, content=json_body, headers=headers)

        if getattr(resp, "status_code", 200) >= 400:
            raise RuntimeError(f"CoinDCX {resp.status_code}: {resp.text}")
        data = resp.json()
        orders = data.get("orders", []) if isinstance(data, dict) else []
        if orders and isinstance(orders[0], dict) and "id" in orders[0]:
            return str(orders[0]["id"])
        return f"DCX-{uuid.uuid4().hex[:10].upper()}"


class TradeExecutor:
    """Manages order execution, open positions, SQLite + JSONL persistence, and kill-switch."""

    def __init__(
        self,
        app_settings: Settings = settings,
        broker: Optional[BrokerAdapter] = None,
    ) -> None:
        self.settings = app_settings
        self.dry_run = not app_settings.is_live_mode_allowed
        self.broker: BrokerAdapter = broker or PaperBrokerAdapter()

        self.db_path = Path(app_settings.SQLITE_DB_PATH)
        self.jsonl_path = Path(app_settings.JSONL_LOG_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()
        self.open_positions: Dict[str, TradeRecord] = {}
        self.trade_history: List[TradeRecord] = []
        self._load_existing_trades()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL NOT NULL,
                    confluence_score INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    exit_price REAL,
                    closed_at TEXT,
                    realized_pnl REAL DEFAULT 0.0,
                    close_reason TEXT DEFAULT '',
                    sl_order_id TEXT DEFAULT ''
                )
                """
            )
            # Safe schema migration for existing DBs created before sl_order_id existed
            cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if "sl_order_id" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN sl_order_id TEXT DEFAULT ''")
            conn.commit()

    def _load_existing_trades(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM trades ORDER BY opened_at ASC").fetchall()
        for row in rows:
            rec = TradeRecord(
                trade_id=row["trade_id"],
                symbol=row["symbol"],
                direction=row["direction"],
                quantity=row["quantity"],
                entry_price=row["entry_price"],
                stop_loss=row["stop_loss"],
                target=row["target"],
                confluence_score=row["confluence_score"],
                mode=row["mode"],
                status=row["status"],
                opened_at=row["opened_at"],
                exit_price=row["exit_price"],
                closed_at=row["closed_at"],
                realized_pnl=row["realized_pnl"],
                close_reason=row["close_reason"],
                sl_order_id=row["sl_order_id"] if "sl_order_id" in row.keys() and row["sl_order_id"] else "",
            )
            self.trade_history.append(rec)
            if rec.status == "OPEN":
                self.open_positions[rec.trade_id] = rec
                if rec.sl_order_id and isinstance(self.broker, ZerodhaKiteAdapter):
                    self.broker._sl_orders[rec.trade_id] = rec.sl_order_id

    def _persist_sqlite(self, rec: TradeRecord) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    trade_id, symbol, direction, quantity, entry_price,
                    stop_loss, target, confluence_score, mode, status,
                    opened_at, exit_price, closed_at, realized_pnl, close_reason, sl_order_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.trade_id,
                    rec.symbol,
                    rec.direction,
                    rec.quantity,
                    rec.entry_price,
                    rec.stop_loss,
                    rec.target,
                    rec.confluence_score,
                    rec.mode,
                    rec.status,
                    rec.opened_at,
                    rec.exit_price,
                    rec.closed_at,
                    rec.realized_pnl,
                    rec.close_reason,
                    rec.sl_order_id,
                ),
            )
            conn.commit()

    def _append_jsonl(self, event_type: str, rec: TradeRecord) -> None:
        payload = {"event": event_type, **asdict(rec)}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

    @property
    def realized_pnl(self) -> float:
        return round(
            sum(t.realized_pnl for t in self.trade_history if t.status == "CLOSED"),
            2,
        )

    def execute_entry(
        self,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        quantity: float,
        entry_price: float,
        stop_loss: float,
        target: float,
        confluence_score: int,
    ) -> TradeRecord:
        """Execute a trade entry (simulated in DRY_RUN mode)."""
        if self.dry_run and not isinstance(self.broker, PaperBrokerAdapter):
            raise RuntimeError("Safety violation: non-paper broker blocked in DRY_RUN mode")

        order_id = self.broker.place_order(
            symbol=symbol,
            direction=direction,
            quantity=quantity,
            order_type="MARKET",
            price=entry_price,
        )
        sl_id = ""
        actual_entry = entry_price
        if not self.dry_run and isinstance(self.broker, ZerodhaKiteAdapter):
            # Sync actual fill price & catch async broker rejections before placing SL
            status, avg_px, msg = self.broker.get_order_status(order_id)
            if status == "REJECTED":
                raise RuntimeError(f"Kite order rejected: {msg or 'unknown reason'}")
            if avg_px > 0:
                actual_entry = avg_px
            sl_id = self.broker.place_sl_order(
                symbol=symbol,
                entry_direction=direction,
                quantity=quantity,
                trigger_price=stop_loss,
            )
            self.broker._sl_orders[order_id] = sl_id
        now_str = datetime.now(IST).isoformat()
        rec = TradeRecord(
            trade_id=order_id,
            symbol=symbol.upper(),
            direction=direction,
            quantity=quantity,
            entry_price=round(actual_entry, 2),
            stop_loss=round(stop_loss, 2),
            target=round(target, 2),
            confluence_score=confluence_score,
            mode="DRY_RUN" if self.dry_run else "LIVE",
            status="OPEN",
            opened_at=now_str,
            sl_order_id=sl_id,
        )
        self.open_positions[rec.trade_id] = rec
        self.trade_history.append(rec)
        self._persist_sqlite(rec)
        self._append_jsonl("TRADE_OPENED", rec)
        return rec

    def close_position(
        self,
        trade_id: str,
        exit_price: float,
        reason: str = "MANUAL_CLOSE",
    ) -> Optional[TradeRecord]:
        rec = self.open_positions.get(trade_id)
        if rec is None:
            return None

        if rec.direction == "LONG":
            pnl = (exit_price - rec.entry_price) * rec.quantity
        else:
            pnl = (rec.entry_price - exit_price) * rec.quantity

        if not self.dry_run and isinstance(self.broker, (ZerodhaKiteAdapter, CoinDCXAdapter)):
            exit_dir: Literal["LONG", "SHORT"] = "SHORT" if rec.direction == "LONG" else "LONG"
            self.broker.place_order(
                symbol=rec.symbol,
                direction=exit_dir,
                quantity=rec.quantity,
                order_type="MARKET",
                price=exit_price,
            )
            if isinstance(self.broker, ZerodhaKiteAdapter):
                sl_id = self.broker._sl_orders.pop(trade_id, None) or rec.sl_order_id
                if sl_id:
                    self.broker.cancel_order(sl_id)
                # Safety net: clear any leftover pending SL orders for this symbol (e.g. post-restart)
                self.broker.cancel_open_sl_orders_for_symbol(rec.symbol)

        self.open_positions.pop(trade_id, None)

        rec.exit_price = round(exit_price, 2)
        rec.closed_at = datetime.now(IST).isoformat()
        rec.realized_pnl = round(pnl, 2)
        rec.status = "CLOSED"
        rec.close_reason = reason

        self._persist_sqlite(rec)
        self._append_jsonl("TRADE_CLOSED", rec)
        return rec

    def close_all_positions(
        self,
        price_lookup: Optional[Dict[str, float]] = None,
        reason: str = "KILL_SWITCH",
    ) -> List[TradeRecord]:
        """Close all open positions immediately (used by kill-switch and 15:15 IST square-off)."""
        closed: List[TradeRecord] = []
        for trade_id in list(self.open_positions.keys()):
            rec = self.open_positions[trade_id]
            exit_px = (
                price_lookup.get(rec.symbol, rec.entry_price)
                if price_lookup
                else rec.entry_price
            )
            res = self.close_position(trade_id, exit_price=exit_px, reason=reason)
            if res is not None:
                closed.append(res)
        return closed

    def reset_paper_history(self) -> None:
        """Clear simulated trade history (only allowed in DRY_RUN mode)."""
        if not self.dry_run:
            raise RuntimeError("Cannot reset trade history in LIVE mode")
        self.open_positions.clear()
        self.trade_history.clear()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM trades")
            conn.commit()
        if self.jsonl_path.exists():
            self.jsonl_path.write_text("", encoding="utf-8")

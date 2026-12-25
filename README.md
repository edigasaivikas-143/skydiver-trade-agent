# Skydiver Trade Agent

A portable, production-structured intraday NSE stock trading & analysis agent with a FastAPI + WebSocket backend, NetworkX peer-correlation confluence engine, Hard Risk Guard, SQLite/JSONL logging, and a pure-black (`#0a0a0c`) dark-neon dashboard UI.

> **Safety Default:** `DRY_RUN=True` is enforced everywhere by default. Real broker orders are never executed unless `DRY_RUN=False` **and** valid broker API credentials are explicitly configured in `.env`.

## Architecture

- `config.py` — Pydantic Settings configuration & live-mode credential guard
- `data_feed.py` — `DataFeedAdapter` interface, Pre-Market Catalyst & Pivot/PDH/PDL module, and `SyntheticNSEDataFeed` (offline 5-min OHLCV + sector-correlated peer returns)
- `signals.py` — Closed-candle-only indicators (`EMA 9`, `EMA 21`, `VWAP`), candle patterns (Engulfing, Hammer, Shooting Star, Strong Body >55%), and 0–100 Multi-Factor Confluence Engine
- `graph_engine.py` — `networkx` rolling Pearson correlation graph for peer confirmation
- `risk.py` — Hard Risk Guard: position sizing, 3.0% daily max loss circuit breaker, max 2 open positions, min 1.2 R:R, 15:15 IST auto square-off gate, and emergency halt
- `executor.py` — `BrokerAdapter` stubs (`ZerodhaKiteAdapter`, `DhanHQAdapter`), `PaperBrokerAdapter`, and SQLite + JSONL trade persistence
- `backtester.py` — Event-driven 5-min bar replay with brokerage + slippage modeling and equity curve generation
- `app.py` — FastAPI server, `POST /webhook/breakout`, `POST /api/kill-switch`, `WebSocket /ws`, and 15:15 IST scheduler hook
- `static/` — Pure-black dashboard with Valorant Crimson/Cyan & Minecraft Emerald/Void theme switcher

## Quick Start (One Command)

```bash
pip install -r requirements.txt && python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

## Run Tests & Backtester

```bash
pytest -v
python backtester.py
```

## Connecting Live NSE / Broker APIs Later

1. Copy `.env.example` to `.env`.
2. Implement `DataFeedAdapter` in `data_feed.py` for your live 5-min candle source (e.g., Kite Historical/WebSocket or DhanHQ).
3. Implement `place_order` in `ZerodhaKiteAdapter` or `DhanHQAdapter` in `executor.py` using the official SDK (`kiteconnect` or `dhanhq`).
4. Set `DRY_RUN=False`, `BROKER_PROVIDER=kite` (or `dhan`), and populate your API keys/tokens in `.env`.
5. Point Chartink or TradingView alerts to `POST http://<host>:8000/webhook/breakout` with JSON or form payload (`symbol`, `direction`, `resistance`, `support`, `target`).

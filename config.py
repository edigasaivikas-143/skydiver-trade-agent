"""Centralized configuration for Skydiver Trade Agent.

Loads settings from `.env` if present, enforcing `DRY_RUN=True` by default
and requiring explicit broker credentials before allowing live execution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Execution safety
    DRY_RUN: bool = Field(default=True, description="Paper/simulated execution mode")
    BROKER_PROVIDER: Literal["none", "kite", "dhan", "coindcx"] = Field(default="none")
    KITE_API_KEY: str = Field(default="")
    KITE_API_SECRET: str = Field(default="")
    KITE_ACCESS_TOKEN: str = Field(default="")
    DHAN_CLIENT_ID: str = Field(default="")
    DHAN_ACCESS_TOKEN: str = Field(default="")
    COINDCX_API_KEY: str = Field(default="")
    COINDCX_API_SECRET: str = Field(default="")
    WEBHOOK_SECRET: str = Field(default="")

    # Capital & Risk Guard
    INITIAL_CAPITAL: float = Field(default=100_000.0, gt=0)
    RISK_PER_TRADE_PCT: float = Field(default=1.0, gt=0, le=10.0)
    MAX_DAILY_LOSS_PCT: float = Field(default=3.0, gt=0, le=20.0)
    MAX_OPEN_POSITIONS: int = Field(default=2, ge=1, le=20)
    MIN_RR_RATIO: float = Field(default=1.2, ge=0.5)
    SQUARE_OFF_TIME_IST: str = Field(default="15:15")
    ROUND_TRIP_FEE_PCT: float = Field(default=0.0, ge=0.0, le=20.0)
    ALLOW_FRACTIONAL_QTY: bool = Field(default=False)

    # Signal & Graph Engine
    MIN_CONFLUENCE_SCORE: int = Field(default=65, ge=0, le=100)
    VOLUME_SPIKE_MULTIPLIER: float = Field(default=1.3, gt=0)
    CATALYST_WINDOW_DAYS: int = Field(default=10, ge=1)
    GRAPH_CORRELATION_THRESHOLD: float = Field(default=0.55, ge=0.0, le=1.0)
    GRAPH_LOOKBACK_BARS: int = Field(default=24, ge=5)

    # Backtester defaults
    BACKTEST_BROKERAGE_PER_ORDER: float = Field(default=20.0, ge=0.0)
    BACKTEST_SLIPPAGE_PCT: float = Field(default=0.03, ge=0.0)

    # Persistence
    SQLITE_DB_PATH: str = Field(default=str(BASE_DIR / "logs" / "skydiver_trades.db"))
    JSONL_LOG_PATH: str = Field(default=str(BASE_DIR / "logs" / "trades.jsonl"))

    # Server
    HOST: str = Field(default="127.0.0.1")
    PORT: int = Field(default=8000)

    def has_valid_broker_credentials(self) -> bool:
        """Return True only if a supported broker is configured with non-empty credentials."""
        if self.BROKER_PROVIDER == "kite":
            return bool(
                self.KITE_API_KEY.strip()
                and self.KITE_API_SECRET.strip()
                and self.KITE_ACCESS_TOKEN.strip()
            )
        if self.BROKER_PROVIDER == "dhan":
            return bool(self.DHAN_CLIENT_ID.strip() and self.DHAN_ACCESS_TOKEN.strip())
        if self.BROKER_PROVIDER == "coindcx":
            return bool(self.COINDCX_API_KEY.strip() and self.COINDCX_API_SECRET.strip())
        return False

    @property
    def is_live_mode_allowed(self) -> bool:
        """Live execution is ONLY allowed when DRY_RUN=False AND valid broker credentials exist."""
        return (not self.DRY_RUN) and self.has_valid_broker_credentials()


settings = Settings()

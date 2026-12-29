
"""Central configuration for the Binance Spot Signal Scanner."""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final


class ConfigError(ValueError):
    """Raised when an environment setting is invalid."""


DEFAULT_BINANCE_BASE_URL: Final[str] = (
    "https://data-api.binance.vision"
)
DEFAULT_TIMEFRAMES: Final[tuple[str, ...]] = ("5m", "15m", "1h")
MINIMUM_T1_RISK_REWARD_RATIO: Final[float] = 1.5

VALID_LOG_LEVELS: Final[frozenset[str]] = frozenset({
    "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
})


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        return default

    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(
            f"{name} must be an integer; received {raw!r}."
        ) from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        return default

    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(
            f"{name} must be a number; received {raw!r}."
        ) from exc


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable application settings."""

    # Binance
    binance_base_url: str = DEFAULT_BINANCE_BASE_URL
    quote_asset: str = "USDT"
    timeframes: tuple[str, ...] = DEFAULT_TIMEFRAMES

    # Market data
    kline_limit: int = 100
    request_timeout_seconds: float = 10.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    scan_interval_seconds: int = 600

    # Indicators
    ema_fast_period: int = 9
    ema_slow_period: int = 21
    rsi_period: int = 14
    atr_period: int = 14

    # Risk management
    stop_loss_atr_multiplier: float = 1.5
    take_profit_atr_multiplier: float = 2.25
    t2_atr_multiplier: float = 3.0
    t3_atr_multiplier: float = 4.0
    cooldown_hours: int = 24

    # Telegram
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None

    # Storage and logging
    database_path: Path = Path("storage/signals.db")
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        """Load and validate settings from environment variables."""

        token = _env_str("TELEGRAM_BOT_TOKEN", "") or None
        chat_id = _env_str("TELEGRAM_CHAT_ID", "") or None

        settings = cls(
            binance_base_url=_env_str(
                "BINANCE_BASE_URL",
                DEFAULT_BINANCE_BASE_URL
            ).rstrip("/"),

            quote_asset=_env_str(
                "QUOTE_ASSET", "USDT"
            ).upper(),

            kline_limit=_env_int("KLINE_LIMIT", 100),

            request_timeout_seconds=_env_float(
                "REQUEST_TIMEOUT_SECONDS", 10.0
            ),

            max_retries=_env_int("MAX_RETRIES", 3),

            retry_backoff_seconds=_env_float(
                "RETRY_BACKOFF_SECONDS", 1.0
            ),

            scan_interval_seconds=_env_int(
                "SCAN_INTERVAL_SECONDS", 600
            ),

            ema_fast_period=_env_int("EMA_FAST_PERIOD", 9),
            ema_slow_period=_env_int("EMA_SLOW_PERIOD", 21),
            rsi_period=_env_int("RSI_PERIOD", 14),
            atr_period=_env_int("ATR_PERIOD", 14),

            stop_loss_atr_multiplier=_env_float(
                "STOP_LOSS_ATR_MULTIPLIER", 1.5
            ),

            take_profit_atr_multiplier=_env_float(
                "TAKE_PROFIT_ATR_MULTIPLIER", 2.25
            ),

            t2_atr_multiplier=_env_float(
                "T2_ATR_MULTIPLIER", 3.0
            ),

            t3_atr_multiplier=_env_float(
                "T3_ATR_MULTIPLIER", 4.0
            ),

            cooldown_hours=_env_int("COOLDOWN_HOURS", 24),

            telegram_bot_token=token,
            telegram_chat_id=chat_id,

            database_path=Path(
                _env_str(
                    "DATABASE_PATH",
                    "storage/signals.db"
                )
            ).expanduser(),

            log_level=_env_str(
                "LOG_LEVEL", "INFO"
            ).upper(),
        )

        settings.validate()
        return settings

    @property
    def telegram_enabled(self) -> bool:
        """Check whether Telegram credentials are configured."""

        return bool(
            self.telegram_bot_token
            and self.telegram_chat_id
        )

    def validate_runtime(self) -> None:
        """Validate production runtime requirements."""

        if not self.telegram_enabled:
            raise ConfigError(
                "Telegram is not configured. Set both "
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."
            )

    def validate(self) -> None:
        """Validate all configuration constraints."""

        if not self.binance_base_url.startswith("https://"):
            raise ConfigError(
                "BINANCE_BASE_URL must use HTTPS."
            )

        if self.quote_asset != "USDT":
            raise ConfigError(
                "This project supports USDT quote pairs only."
            )

        if self.timeframes != DEFAULT_TIMEFRAMES:
            raise ConfigError(
                "Only 5m, 15m, and 1h are supported."
            )

        if (
            self.telegram_bot_token is None
        ) != (
            self.telegram_chat_id is None
        ):
            raise ConfigError(
                "Set both Telegram credentials or leave both empty."
            )

        if self.kline_limit < 50:
            raise ConfigError(
                "KLINE_LIMIT must be at least 50."
            )

        if (
            not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0
        ):
            raise ConfigError(
                "REQUEST_TIMEOUT_SECONDS must be positive and finite."
            )

        if not 0 <= self.max_retries <= 10:
            raise ConfigError(
                "MAX_RETRIES must be between 0 and 10."
            )

        if (
            not math.isfinite(self.retry_backoff_seconds)
            or self.retry_backoff_seconds < 0
        ):
            raise ConfigError(
                "RETRY_BACKOFF_SECONDS cannot be negative."
            )

        if self.scan_interval_seconds < 5:
            raise ConfigError(
                "SCAN_INTERVAL_SECONDS must be at least 5."
            )

        if (
            self.ema_fast_period <= 0
            or self.ema_slow_period <= 0
        ):
            raise ConfigError(
                "EMA periods must be positive."
            )

        if self.ema_fast_period >= self.ema_slow_period:
            raise ConfigError(
                "EMA_FAST_PERIOD must be lower than EMA_SLOW_PERIOD."
            )

        if self.rsi_period <= 0 or self.atr_period <= 0:
            raise ConfigError(
                "RSI and ATR periods must be positive."
            )

        multipliers = {
            "STOP_LOSS_ATR_MULTIPLIER": self.stop_loss_atr_multiplier,
            "TAKE_PROFIT_ATR_MULTIPLIER": self.take_profit_atr_multiplier,
            "T2_ATR_MULTIPLIER": self.t2_atr_multiplier,
            "T3_ATR_MULTIPLIER": self.t3_atr_multiplier,
        }

        for name, value in multipliers.items():
            if not math.isfinite(value) or value <= 0:
                raise ConfigError(
                    f"{name} must be positive and finite."
                )

        if not (
            self.take_profit_atr_multiplier
            < self.t2_atr_multiplier
            < self.t3_atr_multiplier
        ):
            raise ConfigError(
                "Target multipliers must satisfy T1 < T2 < T3."
            )

        minimum_t1_multiplier = (
            self.stop_loss_atr_multiplier
            * MINIMUM_T1_RISK_REWARD_RATIO
        )

        if (
            self.take_profit_atr_multiplier
            < minimum_t1_multiplier
        ):
            raise ConfigError(
                "T1 risk/reward ratio must be at least 1:1.5."
            )

        if self.cooldown_hours <= 0:
            raise ConfigError(
                "COOLDOWN_HOURS must be positive."
            )

        if self.log_level not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ConfigError(
                f"LOG_LEVEL must be one of: {allowed}."
            )


def get_settings() -> Settings:
    """Return validated application settings."""

    return Settings.from_env()

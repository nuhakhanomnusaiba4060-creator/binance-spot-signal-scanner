
"""SQLite storage and persistent signal cooldown for the Binance Spot scanner."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class SignalDatabase:
    """Stores signals and enforces a persistent symbol/timeframe cooldown."""

    def __init__(
        self,
        database_path: str = "signals.db",
        cooldown_hours: int = 24,
    ) -> None:
        if cooldown_hours <= 0:
            raise ValueError("cooldown_hours must be greater than zero")

        self.database_path = str(database_path)
        self.cooldown = timedelta(hours=cooldown_hours)

        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=15,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    atr REAL NOT NULL,
                    signal_time TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_signals_symbol_timeframe
                ON signals (symbol, timeframe, signal_time)
                """
            )

    @staticmethod
    def _parse_timestamp(value: str | datetime) -> datetime:
        if isinstance(value, datetime):
            result = value
        else:
            result = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result.astimezone(timezone.utc)

    def is_in_cooldown(
        self,
        symbol: str,
        timeframe: str,
        now: datetime | None = None,
    ) -> bool:
        """Return True if this symbol/timeframe is still in cooldown."""

        current_time = now or datetime.now(timezone.utc)
        current_time = self._parse_timestamp(current_time)

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT signal_time
                FROM signals
                WHERE symbol = ? AND timeframe = ?
                ORDER BY signal_time DESC, id DESC
                LIMIT 1
                """,
                (symbol.upper(), timeframe),
            ).fetchone()

        if row is None:
            return False

        last_signal_time = self._parse_timestamp(row["signal_time"])
        return current_time < last_signal_time + self.cooldown

    def save_signal(self, signal: Any) -> int:
        """Save a signal and return its database ID."""

        symbol = str(signal.symbol).upper()
        timeframe = str(signal.timeframe)
        side = str(signal.side).upper()

        entry_price = float(signal.entry_price)
        stop_loss = float(signal.stop_loss)
        take_profit = float(signal.take_profit)
        atr = float(signal.atr)

        signal_time = self._parse_timestamp(signal.timestamp)
        created_at = datetime.now(timezone.utc)

        if side not in {"BUY", "SELL"}:
            raise ValueError("Signal side must be BUY or SELL")

        if not all(
            value > 0
            for value in (
                entry_price,
                stop_loss,
                take_profit,
                atr,
            )
        ):
            raise ValueError("Signal prices and ATR must be positive")

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO signals (
                    symbol,
                    timeframe,
                    side,
                    entry_price,
                    stop_loss,
                    take_profit,
                    atr,
                    signal_time,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    timeframe,
                    side,
                    entry_price,
                    stop_loss,
                    take_profit,
                    atr,
                    signal_time.isoformat(),
                    created_at.isoformat(),
                ),
            )

            return int(cursor.lastrowid)

    def get_recent_signals(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return the most recent saved signals."""

        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signals
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [dict(row) for row in rows]

    def close(self) -> None:
        """No persistent connection is held; included for interface compatibility."""
        return None

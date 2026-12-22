
"""SQLite storage, signal cooldown and rolling seven-day performance tracking."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


TRACKER_RETENTION_DAYS = 7


class SignalDatabase:
    """Store delivered signals and track their closed-candle performance."""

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

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_tracking (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id INTEGER NOT NULL UNIQUE,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    t1 REAL NOT NULL,
                    t2 REAL NOT NULL,
                    t3 REAL NOT NULL,
                    ranking_score REAL NOT NULL DEFAULT 0,
                    entry_quality REAL NOT NULL DEFAULT 0,
                    relative_volume REAL NOT NULL DEFAULT 0,
                    setup_type TEXT NOT NULL DEFAULT 'UNKNOWN',
                    signal_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    t1_hit INTEGER NOT NULL DEFAULT 0,
                    t2_hit INTEGER NOT NULL DEFAULT 0,
                    t3_hit INTEGER NOT NULL DEFAULT 0,
                    mfe_percent REAL NOT NULL DEFAULT 0,
                    max_high REAL NOT NULL,
                    last_candle_time TEXT,
                    false_breakout INTEGER,
                    updated_at TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracking_active
                ON signal_tracking (status, symbol, timeframe)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracking_created
                ON signal_tracking (created_at)
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tracker_settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _parse_timestamp(value: str | datetime) -> datetime:
        if isinstance(value, datetime):
            result = value
        else:
            result = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result.astimezone(timezone.utc)

    @staticmethod
    def _finite_positive(value: Any, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be numeric") from exc

        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be positive and finite")

        return number

    def is_in_cooldown(
        self,
        symbol: str,
        timeframe: str,
        now: datetime | None = None,
    ) -> bool:
        """Return True if this symbol/timeframe is still in cooldown."""

        current_time = self._parse_timestamp(
            now or datetime.now(timezone.utc)
        )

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
        """
        Save a delivered signal and its tracker record atomically.

        Existing callers remain compatible. Tracker fields are optional,
        except T2/T3 which fall back to T1 when older callers omit them.
        """

        symbol = str(signal.symbol).upper()
        timeframe = str(signal.timeframe)
        side = str(signal.side).upper()

        entry = self._finite_positive(
            signal.entry_price,
            "entry_price",
        )
        stop = self._finite_positive(
            signal.stop_loss,
            "stop_loss",
        )
        t1 = self._finite_positive(
            signal.take_profit,
            "take_profit",
        )
        atr = self._finite_positive(
            signal.atr,
            "atr",
        )

        t2 = self._finite_positive(
            getattr(signal, "t2", t1),
            "t2",
        )
        t3 = self._finite_positive(
            getattr(signal, "t3", t2),
            "t3",
        )

        if side not in {"BUY", "SELL"}:
            raise ValueError("Signal side must be BUY or SELL")

        if side == "BUY" and not stop < entry < t1 <= t2 <= t3:
            raise ValueError("Invalid BUY signal risk levels")

        signal_time = self._parse_timestamp(signal.timestamp)
        created_at = datetime.now(timezone.utc)

        ranking_score = float(getattr(signal, "score", 0.0))
        entry_quality = float(
            getattr(signal, "entry_quality_score", 0.0)
        )
        relative_volume = float(
            getattr(signal, "relative_volume", 0.0)
        )
        setup_type = str(
            getattr(signal, "setup_type", "UNKNOWN")
        )

        metrics = (
            ranking_score,
            entry_quality,
            relative_volume,
        )

        if not all(math.isfinite(value) for value in metrics):
            raise ValueError("Signal tracking metrics must be finite")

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
                    entry,
                    stop,
                    t1,
                    atr,
                    signal_time.isoformat(),
                    created_at.isoformat(),
                ),
            )

            signal_id = int(cursor.lastrowid)

            connection.execute(
                """
                INSERT INTO signal_tracking (
                    signal_id,
                    symbol,
                    timeframe,
                    entry_price,
                    stop_loss,
                    t1,
                    t2,
                    t3,
                    ranking_score,
                    entry_quality,
                    relative_volume,
                    setup_type,
                    signal_time,
                    created_at,
                    max_high,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id,
                    symbol,
                    timeframe,
                    entry,
                    stop,
                    t1,
                    t2,
                    t3,
                    ranking_score,
                    entry_quality,
                    relative_volume,
                    setup_type,
                    signal_time.isoformat(),
                    created_at.isoformat(),
                    entry,
                    created_at.isoformat(),
                ),
            )

            return signal_id

    def get_active_tracking(self) -> list[dict[str, Any]]:
        """Return active tracker records, oldest first."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signal_tracking
                WHERE status = 'ACTIVE'
                ORDER BY signal_time ASC, id ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def update_tracking(
        self,
        tracking_id: int,
        *,
        status: str,
        t1_hit: bool,
        t2_hit: bool,
        t3_hit: bool,
        mfe_percent: float,
        max_high: float,
        last_candle_time: str,
    ) -> None:
        """Update one tracker after processing a fully closed candle."""

        allowed_statuses = {
            "ACTIVE",
            "STOP_LOSS",
            "STOP_LOSS_AFTER_TARGET",
            "T3_HIT",
            "AMBIGUOUS",
        }

        if status not in allowed_statuses:
            raise ValueError("Invalid tracker status")

        values = (mfe_percent, max_high)

        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Tracker update contains invalid numbers")

        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE signal_tracking
                SET status = ?,
                    t1_hit = ?,
                    t2_hit = ?,
                    t3_hit = ?,
                    mfe_percent = ?,
                    max_high = ?,
                    last_candle_time = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(bool(t1_hit)),
                    int(bool(t2_hit)),
                    int(bool(t3_hit)),
                    float(mfe_percent),
                    float(max_high),
                    last_candle_time,
                    now,
                    int(tracking_id),
                ),
            )

    def purge_old_tracking(
        self,
        now: datetime | None = None,
    ) -> int:
        """Delete tracker records older than seven days; keep signal history."""

        current = self._parse_timestamp(
            now or datetime.now(timezone.utc)
        )

        cutoff = (
            current - timedelta(days=TRACKER_RETENTION_DAYS)
        ).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM signal_tracking
                WHERE created_at < ?
                """,
                (cutoff,),
            )

            return max(0, int(cursor.rowcount))

    def get_tracker_summary(
        self,
        since: datetime | None = None,
    ) -> dict[str, Any]:
        """Return seven-day metrics and individual signal records."""

        start = self._parse_timestamp(
            since or (
                datetime.now(timezone.utc)
                - timedelta(days=TRACKER_RETENTION_DAYS)
            )
        ).isoformat()

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signal_tracking
                WHERE created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (start,),
            ).fetchall()

        records = [dict(row) for row in rows]

        def summarize(
            items: list[dict[str, Any]],
        ) -> dict[str, Any]:
            total = len(items)

            active = sum(
                row["status"] == "ACTIVE"
                for row in items
            )

            ambiguous = sum(
                row["status"] == "AMBIGUOUS"
                for row in items
            )

            stop_loss = sum(
                row["status"] == "STOP_LOSS"
                for row in items
            )

            stop_loss_after_target = sum(
                row["status"] == "STOP_LOSS_AFTER_TARGET"
                for row in items
            )

            # Ambiguous records are not confirmed target hits.
            confirmed = [
                row for row in items
                if row["status"] != "AMBIGUOUS"
            ]

            t1_hits = sum(
                bool(row["t1_hit"])
                for row in confirmed
            )

            t2_hits = sum(
                bool(row["t2_hit"])
                for row in confirmed
            )

            t3_hits = sum(
                bool(row["t3_hit"])
                for row in confirmed
            )

            resolved = total - active - ambiguous

            mfe_values = []

            for row in items:
                try:
                    value = float(row["mfe_percent"])

                    if math.isfinite(value):
                        mfe_values.append(value)

                except (TypeError, ValueError, OverflowError):
                    continue

            average_mfe = (
                sum(mfe_values) / len(mfe_values)
                if mfe_values
                else 0.0
            )

            return {
                "total": total,
                "active": active,
                "completed": resolved,
                "resolved": resolved,
                "ambiguous": ambiguous,
                "stop_loss": stop_loss,
                "stop_loss_after_target": stop_loss_after_target,
                "t1_hits": t1_hits,
                "t2_hits": t2_hits,
                "t3_hits": t3_hits,
                "average_mfe_percent": average_mfe,
                "t1_rate": (
                    t1_hits / resolved * 100
                    if resolved else 0.0
                ),
                "t2_rate": (
                    t2_hits / resolved * 100
                    if resolved else 0.0
                ),
                "t3_rate": (
                    t3_hits / resolved * 100
                    if resolved else 0.0
                ),
            }

        timeframes = {}

        for timeframe in ("5m", "15m", "1h"):
            timeframes[timeframe] = summarize(
                [
                    row for row in records
                    if row["timeframe"] == timeframe
                ]
            )

        score_buckets = {
            "7.00-7.49": [],
            "7.50-7.99": [],
            "8.00+": [],
        }

        quality_buckets = {
            "6.50-6.99": [],
            "7.00-7.99": [],
            "8.00+": [],
        }

        for row in records:
            score = float(row["ranking_score"])
            quality = float(row["entry_quality"])

            if score < 7.5:
                score_buckets["7.00-7.49"].append(row)
            elif score < 8.0:
                score_buckets["7.50-7.99"].append(row)
            else:
                score_buckets["8.00+"].append(row)

            if quality < 7.0:
                quality_buckets["6.50-6.99"].append(row)
            elif quality < 8.0:
                quality_buckets["7.00-7.99"].append(row)
            else:
                quality_buckets["8.00+"].append(row)

        overall = summarize(records)

        # Detailed records are used by the Telegram report.
        # Ambiguous rows remain available for separate display.
        details = [
            {
                "id": row["id"],
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "entry_price": row["entry_price"],
                "stop_loss": row["stop_loss"],
                "t1": row["t1"],
                "t2": row["t2"],
                "t3": row["t3"],
                "status": row["status"],
                "t1_hit": bool(row["t1_hit"]),
                "t2_hit": bool(row["t2_hit"]),
                "t3_hit": bool(row["t3_hit"]),
                "ranking_score": row["ranking_score"],
                "entry_quality": row["entry_quality"],
                "mfe_percent": row["mfe_percent"],
                "signal_time": row["signal_time"],
            }
            for row in records
        ]

        return {
            "overall": overall,
            "timeframes": timeframes,
            "score_buckets": {
                key: summarize(value)
                for key, value in score_buckets.items()
            },
            "quality_buckets": {
                key: summarize(value)
                for key, value in quality_buckets.items()
            },
            "records": details,
        }

    def get_last_daily_report_date(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT setting_value
                FROM tracker_settings
                WHERE setting_key = 'last_daily_report_date'
                """
            ).fetchone()

        return str(row["setting_value"]) if row else None

    def set_last_daily_report_date(self, report_date: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO tracker_settings (
                    setting_key,
                    setting_value
                )
                VALUES ('last_daily_report_date', ?)
                ON CONFLICT(setting_key)
                DO UPDATE SET setting_value = excluded.setting_value
                """,
                (str(report_date),),
            )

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
        """No persistent connection is held."""
        return None

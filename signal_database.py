"""SQLite storage, signal cooldown and rolling seven-day performance tracking."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


TRACKER_RETENTION_DAYS = 7

COMPLETED_STATUSES = {
    "STOP_LOSS",
    "STOP_LOSS_AFTER_TARGET",
    "T3_HIT",
}


class SignalDatabase:
    """Store delivered signals and track their closed-candle performance."""

    def __init__(
        self,
        database_path: str = "storage/signals.db",
        cooldown_hours: int = 24,
    ) -> None:
        self.database_path = database_path
        self.cooldown_hours = max(0, int(cooldown_hours))

        Path(self.database_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")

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
                    atr REAL,
                    signal_time TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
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
                    ranking_score REAL,
                    entry_quality REAL,
                    relative_volume REAL,
                    setup_type TEXT,
                    signal_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    t1_hit INTEGER NOT NULL DEFAULT 0,
                    t2_hit INTEGER NOT NULL DEFAULT 0,
                    t3_hit INTEGER NOT NULL DEFAULT 0,
                    mfe_percent REAL NOT NULL DEFAULT 0,
                    max_high REAL,
                    last_candle_time TEXT,
                    false_breakout INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(signal_id) REFERENCES signals(id)
                )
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

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_signals_symbol_timeframe
                ON signals(symbol, timeframe, created_at)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracking_status_created
                ON signal_tracking(status, created_at)
                """
            )

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime:
        if isinstance(value, datetime):
            result = value
        else:
            text_value = str(value or "").strip()

            if not text_value:
                result = datetime.now(timezone.utc)
            else:
                try:
                    result = datetime.fromisoformat(
                        text_value.replace("Z", "+00:00")
                    )
                except ValueError:
                    result = datetime.now(timezone.utc)

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result.astimezone(timezone.utc)

    @staticmethod
    def _finite_positive(value: Any, field_name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid {field_name}") from None

        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"Invalid {field_name}")

        return number

    def is_in_cooldown(
        self,
        symbol: str,
        timeframe: str,
    ) -> bool:
        if self.cooldown_hours <= 0:
            return False

        cutoff = (
            datetime.now(timezone.utc)
            - timedelta(hours=self.cooldown_hours)
        ).isoformat()

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id
                FROM signals
                WHERE symbol = ?
                  AND timeframe = ?
                  AND side = 'BUY'
                  AND created_at >= ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (symbol.upper(), timeframe.lower(), cutoff),
            ).fetchone()

        return row is not None

    def save_signal(self, signal: Any) -> int:
        symbol = str(signal.symbol).upper()
        timeframe = str(signal.timeframe).lower()
        side = str(getattr(signal, "side", "BUY")).upper()

        entry = self._finite_positive(
            signal.entry_price,
            "entry_price",
        )
        stop_loss = self._finite_positive(
            signal.stop_loss,
            "stop_loss",
        )
        take_profit = self._finite_positive(
            signal.take_profit,
            "take_profit",
        )

        t1 = self._finite_positive(
            getattr(signal, "t1", take_profit),
            "t1",
        )
        t2 = self._finite_positive(
            getattr(signal, "t2", t1),
            "t2",
        )
        t3 = self._finite_positive(
            getattr(signal, "t3", t2),
            "t3",
        )

        atr_value = getattr(signal, "atr", None)
        atr = None

        if atr_value is not None:
            try:
                parsed_atr = float(atr_value)
                if math.isfinite(parsed_atr) and parsed_atr > 0:
                    atr = parsed_atr
            except (TypeError, ValueError):
                atr = None

        signal_time = self._parse_timestamp(
            getattr(signal, "timestamp", None)
        ).isoformat()

        now = datetime.now(timezone.utc).isoformat()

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
                    stop_loss,
                    take_profit,
                    atr,
                    signal_time,
                    now,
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
                    status,
                    max_high,
                    last_candle_time,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        'ACTIVE', ?, ?, ?)
                """,
                (
                    signal_id,
                    symbol,
                    timeframe,
                    entry,
                    stop_loss,
                    t1,
                    t2,
                    t3,
                    getattr(signal, "score", None),
                    getattr(signal, "entry_quality_score", None),
                    getattr(signal, "relative_volume", None),
                    getattr(signal, "setup_type", None),
                    signal_time,
                    now,
                    entry,
                    signal_time,
                    now,
                ),
            )

        return signal_id

    def get_active_tracking(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signal_tracking
                WHERE status = 'ACTIVE'
                ORDER BY created_at ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def update_tracking(
        self,
        *,
        tracking_id: int,
        status: str,
        t1_hit: bool,
        t2_hit: bool,
        t3_hit: bool,
        mfe_percent: float,
        max_high: float,
        last_candle_time: str,
    ) -> bool:
        allowed_statuses = {
            "ACTIVE",
            "AMBIGUOUS",
            "STOP_LOSS",
            "STOP_LOSS_AFTER_TARGET",
            "T3_HIT",
        }

        status = str(status).upper()

        if status not in allowed_statuses:
            raise ValueError(f"Invalid tracking status: {status}")

        try:
            mfe = float(mfe_percent)
            high = float(max_high)
        except (TypeError, ValueError):
            return False

        if not math.isfinite(mfe) or not math.isfinite(high):
            return False

        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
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
                    mfe,
                    high,
                    str(last_candle_time),
                    now,
                    int(tracking_id),
                ),
            )

        return cursor.rowcount > 0

    def purge_old_tracking(self) -> int:
        cutoff = (
            datetime.now(timezone.utc)
            - timedelta(days=TRACKER_RETENTION_DAYS)
        ).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM signal_tracking
                WHERE created_at < ?
                  AND status != 'ACTIVE'
                """,
                (cutoff,),
            )

            deleted = cursor.rowcount

            connection.execute(
                """
                DELETE FROM signals
                WHERE created_at < ?
                  AND id NOT IN (
                      SELECT signal_id FROM signal_tracking
                  )
                """,
                (cutoff,),
            )

        return deleted

    def get_tracker_summary(self) -> dict[str, Any]:
        cutoff = (
            datetime.now(timezone.utc)
            - timedelta(days=TRACKER_RETENTION_DAYS)
        ).isoformat()

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signal_tracking
                WHERE created_at >= ?
                   OR status = 'ACTIVE'
                ORDER BY created_at DESC
                """,
                (cutoff,),
            ).fetchall()

        records = [dict(row) for row in rows]

        summary: dict[str, Any] = {
            "total": len(records),
            "active": 0,
            "completed": 0,
            "ambiguous": 0,
            "t1_hits": 0,
            "t2_hits": 0,
            "t3_hits": 0,
            "stop_loss": 0,
            "stop_loss_after_target": 0,
            "active_t1_hits": 0,
            "active_t2_hits": 0,
            "active_t3_hits": 0,
            "timeframes": {},
            "score_buckets": {},
            "quality_buckets": {},
            "records": records,
        }

        for record in records:
            status = str(record.get("status", "ACTIVE")).upper()
            timeframe = str(record.get("timeframe", "unknown"))

            tf = summary["timeframes"].setdefault(
                timeframe,
                {
                    "total": 0,
                    "active": 0,
                    "completed": 0,
                    "ambiguous": 0,
                    "t1_hits": 0,
                    "t2_hits": 0,
                    "t3_hits": 0,
                    "stop_loss": 0,
                    "stop_loss_after_target": 0,
                },
            )

            summary["total"] += 0
            tf["total"] += 1

            if status == "ACTIVE":
                summary["active"] += 1
                tf["active"] += 1

                for level in (1, 2, 3):
                    if record.get(f"t{level}_hit"):
                        summary[f"active_t{level}_hits"] += 1

            elif status == "AMBIGUOUS":
                summary["ambiguous"] += 1
                tf["ambiguous"] += 1

            else:
                summary["completed"] += 1
                tf["completed"] += 1

                for level in (1, 2, 3):
                    if record.get(f"t{level}_hit"):
                        summary[f"t{level}_hits"] += 1
                        tf[f"t{level}_hits"] += 1

                if status == "STOP_LOSS":
                    summary["stop_loss"] += 1
                    tf["stop_loss"] += 1

                elif status == "STOP_LOSS_AFTER_TARGET":
                    summary["stop_loss_after_target"] += 1
                    tf["stop_loss_after_target"] += 1

            score = record.get("ranking_score")
            quality = record.get("entry_quality")

            if score is not None:
                try:
                    score_value = float(score)
                    score_key = (
                        "7.0-7.9" if score_value < 8
                        else "8.0-8.9" if score_value < 9
                        else "9.0+"
                    )
                    bucket = summary["score_buckets"].setdefault(
                        score_key,
                        {"total": 0, "active": 0, "completed": 0},
                    )
                    bucket["total"] += 1
                    if status == "ACTIVE":
                        bucket["active"] += 1
                    elif status in COMPLETED_STATUSES:
                        bucket["completed"] += 1
                except (TypeError, ValueError):
                    pass

            if quality is not None:
                try:
                    quality_value = float(quality)
                    quality_key = (
                        "6.5-6.9" if quality_value < 7
                        else "7.0-7.9" if quality_value < 8
                        else "8.0+"
                    )
                    bucket = summary["quality_buckets"].setdefault(
                        quality_key,
                        {"total": 0, "active": 0, "completed": 0},
                    )
                    bucket["total"] += 1
                    if status == "ACTIVE":
                        bucket["active"] += 1
                    elif status in COMPLETED_STATUSES:
                        bucket["completed"] += 1
                except (TypeError, ValueError):
                    pass

        summary["t1_hits"] += summary["active_t1_hits"]
        summary["t2_hits"] += summary["active_t2_hits"]
        summary["t3_hits"] += summary["active_t3_hits"]

        return summary

    def get_last_daily_report_date(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT setting_value
                FROM tracker_settings
                WHERE setting_key = 'last_daily_report_date'
                """
            ).fetchone()

        return row["setting_value"] if row else None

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
        limit = max(1, min(int(limit), 1000))

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM signals
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [dict(row) for row in rows]

    def close(self) -> None:
        """Connections are opened and closed per operation."""
        return None

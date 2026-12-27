
"""SQLite storage, signal cooldown and rolling seven-day performance tracking.

BUY-only Binance Spot scanner.
No order execution.
"""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


TRACKER_RETENTION_DAYS = 7

VALID_TIMEFRAMES = {"5m", "15m", "1h"}

VALID_STATUSES = {
    "ACTIVE",
    "AMBIGUOUS",
    "STOP_LOSS",
    "STOP_LOSS_AFTER_TARGET",
    "T3_HIT",
}

COMPLETED_STATUSES = {
    "STOP_LOSS",
    "STOP_LOSS_AFTER_TARGET",
    "T3_HIT",
}

TERMINAL_STATUSES = VALID_STATUSES - {"ACTIVE"}

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]{2,30}USDT$")


class SignalDatabase:
    """Store BUY signals and track their closed-candle performance."""

    def __init__(
        self,
        database_path: str = "storage/signals.db",
        cooldown_hours: int = 24,
    ) -> None:
        if not isinstance(database_path, str) or not database_path.strip():
            raise ValueError("database_path must be a non-empty string")

        if isinstance(cooldown_hours, bool):
            raise ValueError("cooldown_hours must be an integer")

        if not isinstance(cooldown_hours, int) or cooldown_hours < 0:
            raise ValueError("cooldown_hours must be a non-negative integer")

        self.database_path = database_path
        self.cooldown_hours = cooldown_hours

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
        connection.execute("PRAGMA foreign_keys = ON")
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
    def _finite_number(
        value: Any,
        field_name: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> float:
        if isinstance(value, bool):
            raise ValueError(f"Invalid {field_name}")

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid {field_name}") from None

        if not math.isfinite(number):
            raise ValueError(f"Invalid {field_name}")

        if minimum is not None and number < minimum:
            raise ValueError(f"Invalid {field_name}")

        if maximum is not None and number > maximum:
            raise ValueError(f"Invalid {field_name}")

        return number

    @classmethod
    def _finite_positive(
        cls,
        value: Any,
        field_name: str,
    ) -> float:
        number = cls._finite_number(
            value,
            field_name,
            minimum=0.0,
        )

        if number <= 0:
            raise ValueError(f"Invalid {field_name}")

        return number

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime:
        if isinstance(value, datetime):
            result = value

        elif isinstance(value, str):
            text_value = value.strip()

            if not text_value:
                raise ValueError("Timestamp is required")

            try:
                result = datetime.fromisoformat(
                    text_value.replace("Z", "+00:00")
                )
            except ValueError:
                raise ValueError("Invalid timestamp") from None

        else:
            raise ValueError("Timestamp must be a datetime or ISO string")

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result.astimezone(timezone.utc)

    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Invalid symbol")

        symbol = value.strip().upper()

        if not SYMBOL_PATTERN.fullmatch(symbol):
            raise ValueError("Only valid USDT Spot symbols are accepted")

        return symbol

    @staticmethod
    def _normalize_timeframe(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Invalid timeframe")

        timeframe = value.strip().lower()

        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError("Unsupported timeframe")

        return timeframe

    @staticmethod
    def _optional_metric(
        value: Any,
        field_name: str,
        *,
        minimum: float = 0.0,
        maximum: float | None = None,
    ) -> float | None:
        if value is None:
            return None

        return SignalDatabase._finite_number(
            value,
            field_name,
            minimum=minimum,
            maximum=maximum,
        )

    def is_in_cooldown(
        self,
        symbol: str,
        timeframe: str,
    ) -> bool:
        symbol = self._normalize_symbol(symbol)
        timeframe = self._normalize_timeframe(timeframe)

        if self.cooldown_hours == 0:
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
                (symbol, timeframe, cutoff),
            ).fetchone()

        return row is not None

    def save_signal(self, signal: Any) -> int:
        """Validate and atomically save one BUY signal and its tracker row."""

        if signal is None:
            raise ValueError("Signal is required")

        symbol = self._normalize_symbol(
            getattr(signal, "symbol", None)
        )

        timeframe = self._normalize_timeframe(
            getattr(signal, "timeframe", None)
        )

        side = str(getattr(signal, "side", "BUY")).strip().upper()

        if side != "BUY":
            raise ValueError("Only BUY signals are accepted")

        entry = self._finite_positive(
            getattr(signal, "entry_price", None),
            "entry_price",
        )

        stop_loss = self._finite_positive(
            getattr(signal, "stop_loss", None),
            "stop_loss",
        )

        take_profit = self._finite_positive(
            getattr(signal, "take_profit", None),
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

        if not stop_loss < entry < t1 <= t2 <= t3:
            raise ValueError(
                "BUY levels must satisfy SL < Entry < T1 <= T2 <= T3"
            )

        atr = self._optional_metric(
            getattr(signal, "atr", None),
            "atr",
            minimum=0.0,
        )

        if atr is not None and atr <= 0:
            raise ValueError("Invalid atr")

        score = self._optional_metric(
            getattr(signal, "score", None),
            "score",
            minimum=0.0,
            maximum=10.0,
        )

        quality = self._optional_metric(
            getattr(signal, "entry_quality_score", None),
            "entry_quality_score",
            minimum=0.0,
            maximum=10.0,
        )

        relative_volume = self._optional_metric(
            getattr(signal, "relative_volume", None),
            "relative_volume",
            minimum=0.0,
        )

        setup_type = getattr(signal, "setup_type", None)

        if setup_type is not None:
            setup_type = str(setup_type).strip()[:100] or None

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
                    t1,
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
                    score,
                    quality,
                    relative_volume,
                    setup_type,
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
        """Update a tracker row without allowing status or candle regression."""

        if isinstance(tracking_id, bool) or not isinstance(tracking_id, int):
            raise ValueError("Invalid tracking_id")

        if tracking_id <= 0:
            raise ValueError("Invalid tracking_id")

        status = str(status).strip().upper()

        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid tracking status: {status}")

        for name, value in (
            ("t1_hit", t1_hit),
            ("t2_hit", t2_hit),
            ("t3_hit", t3_hit),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")

        if t2_hit and not t1_hit:
            raise ValueError("T2 cannot be hit before T1")

        if t3_hit and not t2_hit:
            raise ValueError("T3 cannot be hit before T2")

        if status == "T3_HIT" and not t3_hit:
            raise ValueError("T3_HIT status requires t3_hit=True")

        if status == "STOP_LOSS" and (t1_hit or t2_hit or t3_hit):
            raise ValueError("STOP_LOSS cannot contain target hits")

        if status == "STOP_LOSS_AFTER_TARGET" and not (
            t1_hit or t2_hit or t3_hit
        ):
            raise ValueError(
                "STOP_LOSS_AFTER_TARGET requires a previous target hit"
            )

        mfe = self._finite_number(
            mfe_percent,
            "mfe_percent",
            minimum=0.0,
        )

        high = self._finite_positive(
            max_high,
            "max_high",
        )

        candle_time = self._parse_timestamp(
            last_candle_time
        ).isoformat()

        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM signal_tracking
                WHERE id = ?
                """,
                (tracking_id,),
            ).fetchone()

            if row is None:
                return False

            current_status = str(row["status"]).upper()

            if current_status in TERMINAL_STATUSES:
                return False

            previous_candle_value = row["last_candle_time"]

            if previous_candle_value:
                previous_candle_time = self._parse_timestamp(
                    previous_candle_value
                )

                new_candle_time = self._parse_timestamp(candle_time)

                if new_candle_time <= previous_candle_time:
                    return False

            old_t1 = bool(row["t1_hit"])
            old_t2 = bool(row["t2_hit"])
            old_t3 = bool(row["t3_hit"])

            if old_t1 and not t1_hit:
                raise ValueError("T1 hit flag cannot be reverted")

            if old_t2 and not t2_hit:
                raise ValueError("T2 hit flag cannot be reverted")

            if old_t3 and not t3_hit:
                raise ValueError("T3 hit flag cannot be reverted")

            if high < float(row["entry_price"]):
                raise ValueError("max_high cannot be below entry price")

            if high < float(row["max_high"] or row["entry_price"]):
                raise ValueError("max_high cannot decrease")

            if mfe < float(row["mfe_percent"] or 0.0):
                raise ValueError("MFE cannot decrease")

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
                  AND status = 'ACTIVE'
                """,
                (
                    status,
                    int(t1_hit),
                    int(t2_hit),
                    int(t3_hit),
                    mfe,
                    high,
                    candle_time,
                    now,
                    tracking_id,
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

    @staticmethod
    def _new_bucket() -> dict[str, int]:
        return {
            "total": 0,
            "active": 0,
            "completed": 0,
            "ambiguous": 0,
            "t1_hits": 0,
            "t2_hits": 0,
            "t3_hits": 0,
            "stop_loss": 0,
            "stop_loss_after_target": 0,
        }

    @staticmethod
    def _add_record_to_metrics(
        metrics: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        status = str(record.get("status", "")).upper()

        metrics["total"] += 1

        if status == "ACTIVE":
            metrics["active"] += 1
        elif status == "AMBIGUOUS":
            metrics["ambiguous"] += 1
        elif status in COMPLETED_STATUSES:
            metrics["completed"] += 1

        for level in (1, 2, 3):
            if record.get(f"t{level}_hit"):
                metrics[f"t{level}_hits"] += 1

        if status == "STOP_LOSS":
            metrics["stop_loss"] += 1
        elif status == "STOP_LOSS_AFTER_TARGET":
            metrics["stop_loss_after_target"] += 1

    @staticmethod
    def _bucket_key(
        value: Any,
        *,
        kind: str,
    ) -> str | None:
        if value is None:
            return None

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(number):
            return None

        if kind == "score":
            if number < 7.0:
                return None
            if number < 8.0:
                return "7.0-7.9"
            if number < 9.0:
                return "8.0-8.9"
            return "9.0+"

        if kind == "quality":
            if number < 6.5:
                return None
            if number < 7.0:
                return "6.5-6.9"
            if number < 8.0:
                return "7.0-7.9"
            return "8.0+"

        return None

    def get_tracker_summary(self) -> dict[str, Any]:
        """Return the canonical seven-day summary consumed by Telegram."""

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

        overall = self._new_bucket()
        timeframes: dict[str, dict[str, int]] = {}
        score_buckets: dict[str, dict[str, int]] = {}
        quality_buckets: dict[str, dict[str, int]] = {}

        mfe_values: list[float] = []

        for record in records:
            self._add_record_to_metrics(overall, record)

            timeframe = str(record.get("timeframe", "unknown"))
            timeframe_bucket = timeframes.setdefault(
                timeframe,
                self._new_bucket(),
            )
            self._add_record_to_metrics(timeframe_bucket, record)

            score_key = self._bucket_key(
                record.get("ranking_score"),
                kind="score",
            )

            if score_key is not None:
                score_bucket = score_buckets.setdefault(
                    score_key,
                    self._new_bucket(),
                )
                self._add_record_to_metrics(score_bucket, record)

            quality_key = self._bucket_key(
                record.get("entry_quality"),
                kind="quality",
            )

            if quality_key is not None:
                quality_bucket = quality_buckets.setdefault(
                    quality_key,
                    self._new_bucket(),
                )
                self._add_record_to_metrics(quality_bucket, record)

            try:
                mfe = float(record.get("mfe_percent", 0.0))
                if math.isfinite(mfe) and mfe >= 0:
                    mfe_values.append(mfe)
            except (TypeError, ValueError, OverflowError):
                pass

        # Active target touches remain in target hit counts.
        # Ambiguous records are excluded from hit-rate denominators.
        denominator = overall["total"] - overall["ambiguous"]

        for level in (1, 2, 3):
            hits = overall[f"t{level}_hits"]

            overall[f"t{level}_rate"] = (
                round((hits / denominator) * 100.0, 2)
                if denominator > 0
                else 0.0
            )

        overall["average_mfe_percent"] = (
            round(sum(mfe_values) / len(mfe_values), 4)
            if mfe_values
            else 0.0
        )

        return {
            "overall": overall,
            "timeframes": timeframes,
            "score_buckets": score_buckets,
            "quality_buckets": quality_buckets,
            "records": records,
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

        return row["setting_value"] if row else None

    def set_last_daily_report_date(self, report_date: str) -> None:
        if not isinstance(report_date, str) or not report_date.strip():
            raise ValueError("report_date must be a non-empty string")

        try:
            datetime.strptime(report_date, "%Y-%m-%d")
        except ValueError:
            raise ValueError("report_date must use YYYY-MM-DD") from None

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
                (report_date,),
            )

    def get_recent_signals(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")

        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")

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

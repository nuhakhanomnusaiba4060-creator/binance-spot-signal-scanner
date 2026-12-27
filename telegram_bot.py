
"""Bengali Telegram notification service for BUY-only Binance Spot signals."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Any

import requests

logger = logging.getLogger(__name__)

MINIMUM_T1_RISK_REWARD_RATIO = 1.5
TELEGRAM_MESSAGE_LIMIT = 3900

SUMMARY_REQUIRED_FIELDS = {
    "overall",
    "timeframes",
    "score_buckets",
    "quality_buckets",
    "records",
}

OVERALL_REQUIRED_FIELDS = {
    "total",
    "active",
    "completed",
    "ambiguous",
    "t1_hits",
    "t2_hits",
    "t3_hits",
    "stop_loss",
    "stop_loss_after_target",
    "t1_rate",
    "t2_rate",
    "t3_rate",
    "average_mfe_percent",
}

BUCKET_REQUIRED_FIELDS = {
    "total",
    "active",
    "completed",
    "ambiguous",
    "t1_hits",
    "t2_hits",
    "t3_hits",
    "stop_loss",
    "stop_loss_after_target",
}


class TelegramError(Exception):
    """Raised when Telegram notification fails."""


class TelegramBot:
    """Sends Bengali BUY signals, scan reports and tracker reports."""

    API_BASE_URL = "https://api.telegram.org"

    def __init__(
        self,
        bot_token: str | None,
        chat_id: str | int | None,
        timeout: int = 10,
    ) -> None:
        self.bot_token = str(bot_token).strip() if bot_token else ""
        self.chat_id = str(chat_id).strip() if chat_id else ""

        if isinstance(timeout, bool):
            raise ValueError("timeout must be a positive number")

        try:
            parsed_timeout = float(timeout)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("timeout must be a positive number") from None

        if not math.isfinite(parsed_timeout) or parsed_timeout <= 0:
            raise ValueError("timeout must be a positive number")

        self.timeout = parsed_timeout
        self.enabled = bool(self.bot_token and self.chat_id)
        self.session = requests.Session()

    def send_message(self, message: str) -> bool:
        if not self.enabled:
            logger.info("Telegram is not configured; notification skipped.")
            return False

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Telegram message cannot be empty")

        if len(message) > TELEGRAM_MESSAGE_LIMIT:
            raise TelegramError(
                "Telegram message exceeds the configured message limit."
            )

        url = f"{self.API_BASE_URL}/bot{self.bot_token}/sendMessage"

        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }

        try:
            response = self.session.post(
                url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()

            try:
                result = response.json()
            except (ValueError, TypeError):
                raise TelegramError(
                    "Telegram returned an invalid JSON response."
                ) from None

            if not isinstance(result, dict):
                raise TelegramError(
                    "Telegram returned an invalid response structure."
                )

            if result.get("ok") is not True:
                description = result.get(
                    "description",
                    "Unknown Telegram API error",
                )
                raise TelegramError(
                    f"Telegram API error: {description}"
                )

            logger.info("Telegram notification sent successfully.")
            return True

        except requests.RequestException as exc:
            raise TelegramError(
                f"Telegram request failed: {exc}"
            ) from exc

    @staticmethod
    def _safe_number(
        value: Any,
        default: float = 0.0,
    ) -> float:
        if isinstance(value, bool):
            return default

        try:
            number = float(value)

            if math.isfinite(number):
                return number

        except (TypeError, ValueError, OverflowError):
            pass

        return default

    @staticmethod
    def _count(stats: dict[str, Any], key: str) -> int:
        """Read a non-negative integer without truncating fractional values."""

        if not isinstance(stats, dict):
            return 0

        value = stats.get(key, 0)

        if isinstance(value, bool):
            return 0

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0

        if (
            not math.isfinite(number)
            or number < 0
            or not number.is_integer()
        ):
            return 0

        return int(number)

    @staticmethod
    def _split_telegram_message(
        message: str,
        limit: int = TELEGRAM_MESSAGE_LIMIT,
    ) -> list[str]:
        """Split at line boundaries; never silently truncate report content."""

        if not isinstance(message, str):
            raise ValueError("Message must be a string")

        if not message:
            return []

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")

        if limit <= 0:
            raise ValueError("limit must be positive")

        chunks: list[str] = []
        current = ""

        for line in message.splitlines():
            if len(line) > limit:
                raise TelegramError(
                    "A report line exceeds the Telegram message limit."
                )

            candidate = (
                current + "\n" + line
                if current
                else line
            )

            if len(candidate) <= limit:
                current = candidate
                continue

            if current:
                chunks.append(current)

            current = line

        if current:
            chunks.append(current)

        return chunks

    @staticmethod
    def format_scan_report(
        stats: dict[str, int],
        duration_seconds: float,
        status: str = "COMPLETED",
        error_message: str | None = None,
    ) -> str:
        """Format one Bengali scan-cycle summary."""

        if not isinstance(stats, dict):
            raise ValueError("stats must be a dictionary")

        count = TelegramBot._count

        duration = TelegramBot._safe_number(duration_seconds)
        duration = max(0.0, duration)

        status = str(status).upper()

        if status == "COMPLETED":
            heading = "স্ক্যান সম্পন্ন"
        elif status == "WARNING":
            heading = "সতর্কতাসহ স্ক্যান"
        else:
            heading = "স্ক্যান ব্যর্থ"

        message = (
            "<b>বাইন্যান্স স্পট স্ক্যান রিপোর্ট</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>অবস্থা:</b> {heading}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>মোট কয়েন:</b> {count(stats, 'symbols')}\n"
            f"<b>যাচাই করা ট্রেডিং জোড়া:</b> {count(stats, 'pairs_checked')}\n"
            f"<b>যোগ্য BUY প্রার্থী:</b> {count(stats, 'candidates')}\n"
            f"<b>Watchlist কয়েন:</b> {count(stats, 'watchlist')}\n"
            f"<b>পাঠানো BUY সংকেত:</b> {count(stats, 'signals')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কুলডাউনে থাকা:</b> {count(stats, 'cooldown')}\n"
            f"<b>ন্যূনতম স্কোরের নিচে:</b> {count(stats, 'below_score')}\n"
            f"<b>T1 R:R 1:1.5-এর নিচে:</b> {count(stats, 'below_risk_reward')}\n"
            f"<b>Profitability Gate-এ বাতিল:</b> {count(stats, 'profitability_rejected')}\n"
            f"<b>Entry Price অগ্রহণযোগ্য:</b> {count(stats, 'stale_entry')}\n"
            f"<b>Higher Timeframe তথ্য পাওয়া যায়নি:</b> {count(stats, 'no_htf_data')}\n"
            f"<b>বাজারের তথ্য পাওয়া যায়নি:</b> {count(stats, 'no_data')}\n"
            f"<b>ত্রুটির সংখ্যা:</b> {count(stats, 'errors')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>স্ক্যানের সময়:</b> {duration:.1f} সেকেন্ড\n"
        )

        if error_message:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                f"<b>সমস্যার বিবরণ:</b> "
                f"{escape(str(error_message)[:500])}\n"
            )

        if count(stats, "signals") > 0:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "BUY সংকেত সফলভাবে পাঠানো হয়েছে।"
            )
        elif status == "COMPLETED":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "এই স্ক্যানে কোনো যোগ্য BUY সংকেত পাওয়া যায়নি।"
            )
        elif status == "WARNING":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "স্ক্যান সম্পন্ন হয়েছে, তবে কিছু সমস্যা হয়েছে।"
            )
        else:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "স্ক্যান সম্পূর্ণভাবে সফল হয়নি।"
            )

        return message

    def send_scan_report(
        self,
        stats: dict[str, int],
        duration_seconds: float,
        status: str = "COMPLETED",
        error_message: str | None = None,
    ) -> bool:
        report = self.format_scan_report(
            stats,
            duration_seconds,
            status,
            error_message,
        )

        return self.send_message(report)

    @staticmethod
    def format_watchlist_report(
        candidates: list[Any],
    ) -> str:
        """Format near-ready candidates separately from BUY alerts."""

        if not candidates:
            return ""

        lines = [
            "<b>BUY WATCHLIST — এখনো BUY নয়</b>",
            "━━━━━━━━━━━━━━━━━━",
        ]

        for item in candidates[:10]:
            symbol = escape(
                str(getattr(item, "symbol", "UNKNOWN"))[:40]
            )

            timeframe = escape(
                str(getattr(item, "timeframe", ""))[:10]
            )

            price = TelegramBot._safe_number(
                getattr(item, "price", 0.0),
                default=float("nan"),
            )

            rsi = TelegramBot._safe_number(
                getattr(item, "rsi", 0.0),
                default=float("nan"),
            )

            rvol = TelegramBot._safe_number(
                getattr(item, "relative_volume", 0.0),
                default=float("nan"),
            )

            score = TelegramBot._safe_number(
                getattr(item, "score", 0.0),
                default=float("nan"),
            )

            quality = TelegramBot._safe_number(
                getattr(item, "entry_quality_score", 0.0),
                default=float("nan"),
            )

            values = (price, rsi, rvol, score, quality)

            if not all(math.isfinite(value) for value in values):
                continue

            reason = escape(
                str(
                    getattr(
                        item,
                        "reason",
                        "Entry confirmation অপেক্ষমাণ",
                    )
                )[:180]
            )

            lines.extend(
                [
                    f"<b>{symbol}</b> | {timeframe}",
                    (
                        f"Price: {price:.8g} | "
                        f"RSI: {rsi:.2f} | "
                        f"RVOL: {rvol:.2f}x"
                    ),
                    (
                        f"Ranking: {score:.2f}/10 | "
                        f"Preliminary Entry Quality: {quality:.2f}/10"
                    ),
                    f"কারণ: {reason}",
                    "━━━━━━━━━━━━━━━━━━",
                ]
            )

        if len(lines) == 2:
            return ""

        lines.append(
            "<i>Preliminary Entry Quality কেবল Watchlist-এর "
            "candle ও EMA extension-ভিত্তিক। এতে Higher Timeframe "
            "confirmation অন্তর্ভুক্ত নয়।</i>\n"
            "<i>Watchlist কোনো BUY নির্দেশ নয়। "
            "Entry Confirmation না আসা পর্যন্ত কিনবেন না।</i>"
        )

        return "\n".join(lines)

    def send_watchlist_report(
        self,
        candidates: list[Any],
    ) -> bool:
        message = self.format_watchlist_report(candidates)

        if not message:
            return False

        chunks = self._split_telegram_message(message)

        sent_any = False

        for chunk in chunks:
            if not self.send_message(chunk):
                return False
            sent_any = True

        return sent_any

    @staticmethod
    def format_signal(
        signal: Any,
        risk: Any,
    ) -> str:
        """Format a Bengali BUY signal with verified live price and RVOL."""

        side = str(getattr(signal, "side", "")).upper()

        if side != "BUY":
            raise ValueError("শুধু BUY সংকেত পাঠানো যাবে।")

        def number(
            value: Any,
            precision: int = 8,
        ) -> str:
            numeric = TelegramBot._safe_number(
                value,
                default=float("nan"),
            )

            if not math.isfinite(numeric):
                raise ValueError(
                    "সংকেতে অবৈধ সংখ্যাগত তথ্য রয়েছে।"
                )

            return f"{numeric:.{precision}g}"

        entry = TelegramBot._safe_number(
            getattr(risk, "entry_price", None),
            default=float("nan"),
        )
        stop = TelegramBot._safe_number(
            getattr(risk, "stop_loss", None),
            default=float("nan"),
        )

        t1_value = getattr(risk, "t1", None)

        if t1_value is None:
            t1_value = getattr(risk, "take_profit", None)

        t2_value = getattr(risk, "t2", None)

        if t2_value is None:
            t2_value = getattr(
                risk,
                "take_profit_2",
                getattr(risk, "second_take_profit", None),
            )

        t3_value = getattr(risk, "t3", None)

        if t3_value is None:
            t3_value = getattr(
                risk,
                "take_profit_3",
                getattr(risk, "third_take_profit", None),
            )

        if t1_value is None or t2_value is None or t3_value is None:
            raise ValueError(
                "Risk data must contain T1, T2 and T3."
            )

        t1 = TelegramBot._safe_number(t1_value, default=float("nan"))
        t2 = TelegramBot._safe_number(t2_value, default=float("nan"))
        t3 = TelegramBot._safe_number(t3_value, default=float("nan"))

        atr = TelegramBot._safe_number(
            getattr(risk, "atr", getattr(signal, "atr", 0.0)),
            default=float("nan"),
        )

        if not all(
            math.isfinite(value) and value > 0
            for value in (entry, stop, t1, t2, t3, atr)
        ):
            raise ValueError("সংকেতের Risk Level সঠিক নয়।")

        if not stop < entry < t1 < t2 < t3:
            raise ValueError("BUY সংকেতের Target Level সঠিক নয়।")

        stop_distance = entry - stop

        def target_metrics(target: float) -> tuple[float, float]:
            return (
                (target - entry) / entry * 100,
                (target - entry) / stop_distance,
            )

        t1_pct, t1_rr = target_metrics(t1)
        t2_pct, t2_rr = target_metrics(t2)
        t3_pct, t3_rr = target_metrics(t3)

        if t1_rr < MINIMUM_T1_RISK_REWARD_RATIO - 1e-9:
            raise ValueError(
                "T1 Risk/Reward Ratio কমপক্ষে 1:1.5 হতে হবে।"
            )

        stop_distance_pct = stop_distance / entry * 100

        symbol = escape(str(getattr(signal, "symbol", "")).upper())
        timeframe = escape(str(getattr(signal, "timeframe", "")))

        score = TelegramBot._safe_number(
            getattr(signal, "score", 0.0)
        )
        rsi = TelegramBot._safe_number(
            getattr(signal, "rsi", 0.0)
        )
        rvol = TelegramBot._safe_number(
            getattr(signal, "relative_volume", 0.0)
        )
        quality = TelegramBot._safe_number(
            getattr(signal, "entry_quality_score", 0.0)
        )
        current_price = TelegramBot._safe_number(
            getattr(signal, "current_price", 0.0)
        )

        if current_price <= 0:
            raise ValueError(
                "যাচাইকৃত Binance Current Price পাওয়া যায়নি।"
            )

        confirmation = str(
            getattr(signal, "rvol_confirmation", "UNKNOWN")
        ).upper()

        if rvol < 0.80:
            raise ValueError(
                "RVOL 0.80x-এর নিচে; BUY পাঠানো যাবে না।"
            )

        if confirmation not in {"STRONG", "MINIMUM"}:
            raise ValueError(
                "RVOL Confirmation Status সঠিক নয়।"
            )

        if confirmation == "STRONG" and rvol < 1.0:
            raise ValueError(
                "STRONG RVOL Status-এর জন্য RVOL কমপক্ষে 1.00x হতে হবে।"
            )

        if confirmation == "MINIMUM" and not 0.80 <= rvol < 1.0:
            raise ValueError(
                "MINIMUM RVOL Status-এর মান সঠিক নয়।"
            )

        rvol_status = (
            "STRONG — শক্তিশালী Volume"
            if confirmation == "STRONG"
            else "MINIMUM — ন্যূনতম Volume"
        )

        raw_timestamp = str(
            getattr(signal, "signal_timestamp", "")
        ).strip()

        if not raw_timestamp:
            raise ValueError(
                "Signal Generation Timestamp পাওয়া যায়নি।"
            )

        try:
            parsed_time = datetime.fromisoformat(
                raw_timestamp.replace("Z", "+00:00")
            )

            if parsed_time.tzinfo is None:
                parsed_time = parsed_time.replace(
                    tzinfo=timezone.utc
                )

            bangladesh_time = parsed_time.astimezone(
                timezone(timedelta(hours=6))
            )

            signal_time_text = bangladesh_time.strftime(
                "%d-%m-%Y %I:%M:%S %p"
            ) + " (বাংলাদেশ সময়)"

        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Signal Timestamp-এর Format সঠিক নয়।"
            )

        return (
            "<b>বাইন্যান্স স্পট BUY সংকেত</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কয়েন জোড়া:</b> {symbol}\n"
            f"<b>সময়কাল:</b> {timeframe}\n"
            f"<b>Signal তৈরির সময়:</b> {escape(signal_time_text)}\n"
            f"<b>Binance Current Spot Price:</b> {number(current_price)}\n"
            f"<b>মূল্যায়ন স্কোর:</b> {number(score, 3)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রবেশমূল্য:</b> {number(entry)}\n"
            f"<b>ক্ষতি সীমা (SL):</b> {number(stop)}\n"
            f"<b>SL দূরত্ব:</b> {number(stop_distance_pct, 4)}%\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রথম লক্ষ্য (T1):</b> {number(t1)}\n"
            f"<b>T1-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t1_pct, 4)}%\n"
            f"<b>T1 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t1_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>দ্বিতীয় লক্ষ্য (T2):</b> {number(t2)}\n"
            f"<b>T2-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t2_pct, 4)}%\n"
            f"<b>T2 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t2_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>তৃতীয় লক্ষ্য (T3):</b> {number(t3)}\n"
            f"<b>T3-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t3_pct, 4)}%\n"
            f"<b>T3 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t3_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>ATR 14:</b> {number(atr)}\n"
            f"<b>RSI 14:</b> {number(rsi, 4)}\n"
            f"<b>আপেক্ষিক লেনদেনের পরিমাণ:</b> {number(rvol, 4)}x\n"
            f"<b>RVOL Confirmation:</b> {rvol_status}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কৌশল:</b> "
            f"{escape(str(getattr(signal, 'setup_type', 'EMA_CROSSOVER')))}\n"
            f"<b>Entry Quality:</b> {number(quality, 3)}/10\n"
            "<b>মূল্যায়ন:</b> RSI 30% | EMA Momentum 40% | RVOL 30%\n"
            "<b>সর্বনিম্ন স্কোর:</b> 7.0/10\n"
            "<b>সর্বনিম্ন T1 ঝুঁকি-লাভ অনুপাত:</b> 1:1.5\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<i>লক্ষ্যমাত্রা ATR-ভিত্তিক অনুমান; নিশ্চিত লাভ নয়।</i>\n"
            "<i>লেনদেন ফি, স্লিপেজ ও প্রকৃত নিট লাভ এখানে হিসাব করা হয়নি।</i>\n"
            "<i>শুধু Spot। Futures, Margin বা স্বয়ংক্রিয় অর্ডার নেই।</i>"
        )

    def send_signal(
        self,
        signal: Any,
        risk: Any,
    ) -> bool:
        message = self.format_signal(signal, risk)
        return self.send_message(message)

    @staticmethod
    def _validate_tracker_summary(
        summary: dict[str, Any],
    ) -> None:
        """Validate the exact Summary Contract returned by SignalDatabase."""

        if not isinstance(summary, dict):
            raise ValueError("Tracker summary must be a dictionary.")

        missing = SUMMARY_REQUIRED_FIELDS - set(summary)

        if missing:
            raise ValueError(
                "Tracker summary is missing fields: "
                + ", ".join(sorted(missing))
            )

        overall = summary["overall"]

        if not isinstance(overall, dict):
            raise ValueError("summary['overall'] must be a dictionary.")

        missing_overall = OVERALL_REQUIRED_FIELDS - set(overall)

        if missing_overall:
            raise ValueError(
                "Tracker overall is missing fields: "
                + ", ".join(sorted(missing_overall))
            )

        for key in ("timeframes", "score_buckets", "quality_buckets"):
            if not isinstance(summary[key], dict):
                raise ValueError(f"summary['{key}'] must be a dictionary.")

        if not isinstance(summary["records"], list):
            raise ValueError("summary['records'] must be a list.")

        for key in ("timeframes", "score_buckets", "quality_buckets"):
            for bucket_name, metrics in summary[key].items():
                if not isinstance(metrics, dict):
                    raise ValueError(
                        f"Invalid metrics for {key}.{bucket_name}"
                    )

                missing_metrics = BUCKET_REQUIRED_FIELDS - set(metrics)

                if missing_metrics:
                    raise ValueError(
                        f"{key}.{bucket_name} is missing fields: "
                        + ", ".join(sorted(missing_metrics))
                    )

        for key in (
            "total",
            "active",
            "completed",
            "ambiguous",
            "t1_hits",
            "t2_hits",
            "t3_hits",
            "stop_loss",
            "stop_loss_after_target",
        ):
            value = overall[key]

            if isinstance(value, bool):
                raise ValueError(f"Invalid overall.{key}")

            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid overall.{key}") from None

            if not math.isfinite(number) or number < 0 or not number.is_integer():
                raise ValueError(f"Invalid overall.{key}")

        for key in (
            "t1_rate",
            "t2_rate",
            "t3_rate",
            "average_mfe_percent",
        ):
            value = overall[key]

            if isinstance(value, bool):
                raise ValueError(f"Invalid overall.{key}")

            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid overall.{key}") from None

            if not math.isfinite(number) or number < 0:
                raise ValueError(f"Invalid overall.{key}")

            if key.endswith("_rate") and number > 100:
                raise ValueError(f"Invalid overall.{key}")

        for index, row in enumerate(summary["records"]):
            if not isinstance(row, dict):
                raise ValueError(
                    f"Tracker record at index {index} must be a dictionary."
                )

            status = str(row.get("status", "")).upper()

            if status not in {
                "ACTIVE",
                "AMBIGUOUS",
                "STOP_LOSS",
                "STOP_LOSS_AFTER_TARGET",
                "T3_HIT",
            }:
                raise ValueError(
                    f"Invalid tracker record status at index {index}."
                )

    @staticmethod
    def format_tracker_report(
        summary: dict[str, Any],
    ) -> str:
        """Format the canonical seven-day database summary."""

        TelegramBot._validate_tracker_summary(summary)

        overall = summary["overall"]
        records = summary["records"]

        def count(
            data: dict[str, Any],
            key: str,
        ) -> int:
            return TelegramBot._count(data, key)

        def percentage(value: Any) -> str:
            number = TelegramBot._safe_number(value)
            return f"{number:.2f}%"

        def price(value: Any) -> str:
            number = TelegramBot._safe_number(
                value,
                default=float("nan"),
            )

            if not math.isfinite(number):
                return "N/A"

            return f"{number:.8g}"

        def target_names(row: dict[str, Any]) -> str:
            targets = []

            if row.get("t1_hit"):
                targets.append("T1")

            if row.get("t2_hit"):
                targets.append("T2")

            if row.get("t3_hit"):
                targets.append("T3")

            return ", ".join(targets) if targets else "কোনো Target পূরণ হয়নি"

        total = count(overall, "total")
        active = count(overall, "active")
        completed = count(overall, "completed")
        ambiguous = count(overall, "ambiguous")

        stop_loss = count(overall, "stop_loss")
        stop_after_target = count(
            overall,
            "stop_loss_after_target",
        )

        t1_hits = count(overall, "t1_hits")
        t2_hits = count(overall, "t2_hits")
        t3_hits = count(overall, "t3_hits")

        average_mfe = percentage(
            overall["average_mfe_percent"]
        )

        lines = [
            "<b>৭ দিনের BUY SIGNAL TRACKER REPORT</b>",
            "━━━━━━━━━━━━━━━━━━",
            "<b>ট্র্যাকিং সারাংশ</b>",
            f"মোট BUY সংকেত: <b>{total}</b>",
            f"চলমান সংকেত: <b>{active}</b>",
            f"সম্পন্ন সংকেত: <b>{completed}</b>",
            f"Ambiguous সংকেত: <b>{ambiguous}</b>",
            "━━━━━━━━━━━━━━━━━━",
            "<b>Target Performance</b>",
            f"T1 Hit: <b>{t1_hits}</b>",
            f"T2 Hit: <b>{t2_hits}</b>",
            f"T3 Hit: <b>{t3_hits}</b>",
            f"T1 Hit Rate: <b>{percentage(overall['t1_rate'])}</b>",
            f"T2 Hit Rate: <b>{percentage(overall['t2_rate'])}</b>",
            f"T3 Hit Rate: <b>{percentage(overall['t3_rate'])}</b>",
            "━━━━━━━━━━━━━━━━━━",
            "<b>Stop Loss Performance</b>",
            f"সরাসরি Stop Loss: <b>{stop_loss}</b>",
            f"Target-এর পর Stop Loss: <b>{stop_after_target}</b>",
            "━━━━━━━━━━━━━━━━━━",
            f"গড় MFE: <b>{average_mfe}</b>",
        ]

        confirmed = [
            row for row in records
            if str(row.get("status", "")).upper() != "AMBIGUOUS"
        ]

        def append_symbol_section(
            title: str,
            selected: list[dict[str, Any]],
            detail: Any,
        ) -> None:
            lines.extend(
                [
                    "━━━━━━━━━━━━━━━━━━",
                    f"<b>{title} ({len(selected)})</b>",
                ]
            )

            if not selected:
                lines.append("কোনো কয়েন নেই।")
                return

            for row in selected:
                symbol = escape(
                    str(row.get("symbol", "UNKNOWN"))[:40]
                )
                timeframe = escape(
                    str(row.get("timeframe", "N/A"))[:10]
                )

                lines.append(
                    f"• <b>{symbol}</b> ({timeframe}) — {detail(row)}"
                )

        append_symbol_section(
            "T1 Hit কয়েন",
            [row for row in confirmed if row.get("t1_hit")],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"T1 {price(row.get('t1'))}"
            ),
        )

        append_symbol_section(
            "T2 Hit কয়েন",
            [row for row in confirmed if row.get("t2_hit")],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"T2 {price(row.get('t2'))}"
            ),
        )

        append_symbol_section(
            "T3 Hit কয়েন",
            [row for row in confirmed if row.get("t3_hit")],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"T3 {price(row.get('t3'))}"
            ),
        )

        append_symbol_section(
            "সরাসরি SL Hit কয়েন",
            [
                row for row in records
                if str(row.get("status", "")).upper() == "STOP_LOSS"
            ],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"SL {price(row.get('stop_loss'))}"
            ),
        )

        append_symbol_section(
            "Target-এর পর SL Hit কয়েন",
            [
                row for row in records
                if str(row.get("status", "")).upper()
                == "STOP_LOSS_AFTER_TARGET"
            ],
            lambda row: (
                f"আগে পূরণ: {escape(target_names(row))} | "
                f"SL {price(row.get('stop_loss'))}"
            ),
        )

        append_symbol_section(
            "চলমান BUY সংকেত",
            [
                row for row in records
                if str(row.get("status", "")).upper() == "ACTIVE"
            ],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"SL {price(row.get('stop_loss'))} | "
                f"পূরণ: {escape(target_names(row))}"
            ),
        )

        append_symbol_section(
            "Ambiguous সংকেত",
            [
                row for row in records
                if str(row.get("status", "")).upper() == "AMBIGUOUS"
            ],
            lambda row: (
                f"Entry {price(row.get('entry_price'))} | "
                f"SL {price(row.get('stop_loss'))} | "
                "SL ও Target একই Candle-এ স্পর্শ"
            ),
        )

        def append_breakdown(
            title: str,
            data: dict[str, Any],
        ) -> None:
            if not data:
                return

            lines.extend(
                [
                    "━━━━━━━━━━━━━━━━━━",
                    f"<b>{title}</b>",
                ]
            )

            for bucket, metrics in sorted(
                data.items(),
                key=lambda item: str(item[0]),
            ):
                label = escape(str(bucket)[:30])

                lines.append(
                    f"<b>{label}</b>\n"
                    f"মোট: {count(metrics, 'total')} | "
                    f"Active: {count(metrics, 'active')} | "
                    f"Completed: {count(metrics, 'completed')} | "
                    f"Ambiguous: {count(metrics, 'ambiguous')}\n"
                    f"T1: {count(metrics, 't1_hits')} | "
                    f"T2: {count(metrics, 't2_hits')} | "
                    f"T3: {count(metrics, 't3_hits')} | "
                    f"SL: {count(metrics, 'stop_loss') + count(metrics, 'stop_loss_after_target')}"
                )

        append_breakdown(
            "Timeframe অনুযায়ী ফলাফল",
            summary["timeframes"],
        )

        append_breakdown(
            "Ranking Score অনুযায়ী ফলাফল",
            summary["score_buckets"],
        )

        append_breakdown(
            "Entry Quality অনুযায়ী ফলাফল",
            summary["quality_buckets"],
        )

        lines.extend(
            [
                "━━━━━━━━━━━━━━━━━━",
                "<i>শুধু সম্পূর্ণ বন্ধ হওয়া candle দিয়ে ফলাফল মূল্যায়ন করা হয়।</i>",
                "<i>একই candle-এ SL ও Target স্পর্শ করলে Ambiguous হিসেবে গণ্য হয়।</i>",
                "<i>Ambiguous সংকেত নিশ্চিত Target Hit হিসেবে গণনা করা হয় না।</i>",
                "<i>Active সংকেতকে Win বা Loss হিসেবে গণনা করা হয় না।</i>",
                "<i>Target Hit Rate-এর denominator থেকে Ambiguous সংকেত বাদ।</i>",
                "<i>একটি কয়েন একাধিক Target পূরণ করলে একাধিক Target তালিকায় দেখা যাবে।</i>",
                "<i>এটি অতীতের signal performance; ভবিষ্যৎ লাভের নিশ্চয়তা নয়।</i>",
            ]
        )

        return "\n".join(lines)

    def send_tracker_report(
        self,
        summary: dict[str, Any],
    ) -> bool:
        """Send the seven-day tracker report in Telegram-safe chunks."""

        report = self.format_tracker_report(summary)

        # Reserve space for the chunk heading before splitting.
        prefix_reserve = 80
        chunks = self._split_telegram_message(
            report,
            limit=TELEGRAM_MESSAGE_LIMIT - prefix_reserve,
        )

        if not chunks:
            return False

        total_chunks = len(chunks)

        for index, chunk in enumerate(chunks, start=1):
            if total_chunks > 1:
                prefix = (
                    f"<b>৭ দিনের Tracker Report "
                    f"({index}/{total_chunks})</b>\n"
                )
                chunk = prefix + chunk

            if len(chunk) > TELEGRAM_MESSAGE_LIMIT:
                raise TelegramError(
                    "Tracker report chunk exceeds Telegram message limit."
                )

            if not self.send_message(chunk):
                return False

        return True

    def close(self) -> None:
        self.session.close()

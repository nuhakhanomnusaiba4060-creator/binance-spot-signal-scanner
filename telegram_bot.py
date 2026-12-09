
"""Telegram notification service for BUY-only Binance Spot signals."""

from __future__ import annotations

import logging
import math
from html import escape
from typing import Any

import requests


logger = logging.getLogger(__name__)

MINIMUM_T1_RISK_REWARD_RATIO = 1.5


class TelegramError(Exception):
    """Raised when Telegram notification fails."""


class TelegramBot:
    """Sends Bengali BUY signals and automatic scan reports."""

    API_BASE_URL = "https://api.telegram.org"

    def __init__(
        self,
        bot_token: str | None,
        chat_id: str | int | None,
        timeout: int = 10,
    ) -> None:
        self.bot_token = str(bot_token).strip() if bot_token else ""
        self.chat_id = str(chat_id).strip() if chat_id else ""
        self.timeout = timeout

        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        self.enabled = bool(self.bot_token and self.chat_id)
        self.session = requests.Session()

    def send_message(self, message: str) -> bool:
        if not self.enabled:
            logger.info("Telegram is not configured; notification skipped.")
            return False

        if not message or not message.strip():
            raise ValueError("Telegram message cannot be empty")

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

            result: dict[str, Any] = response.json()

            if not result.get("ok"):
                raise TelegramError(
                    f"Telegram API error: {result.get('description')}"
                )

            logger.info("Telegram notification sent successfully.")
            return True

        except requests.RequestException as exc:
            raise TelegramError(
                f"Telegram request failed: {exc}"
            ) from exc

    @staticmethod
    def format_scan_report(
        stats: dict[str, int],
        duration_seconds: float,
        status: str = "COMPLETED",
        error_message: str | None = None,
    ) -> str:
        """Format one complete Bengali scan-cycle summary."""

        def count(key: str) -> int:
            try:
                return max(0, int(stats.get(key, 0)))
            except (TypeError, ValueError, OverflowError):
                return 0

        duration = float(duration_seconds)

        if not math.isfinite(duration):
            duration = 0.0

        duration = max(0.0, duration)

        normalized_status = str(status).upper()

        if normalized_status == "COMPLETED":
            heading = "✅ স্ক্যান সম্পন্ন"
            status_text = "সম্পন্ন"
        elif normalized_status == "WARNING":
            heading = "⚠️ সতর্কতাসহ স্ক্যান সম্পন্ন"
            status_text = "সতর্কতা"
        else:
            heading = "🔴 স্ক্যান ব্যর্থ"
            status_text = "ব্যর্থ"

        message = (
            "📊 <b>বাইন্যান্স স্পট স্ক্যান রিপোর্ট</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>অবস্থা:</b> {heading}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>মোট কয়েন:</b> {count('symbols')}\n"
            f"<b>যাচাই করা ট্রেডিং জোড়া:</b> {count('pairs_checked')}\n"
            f"<b>ক্রয় প্রার্থী:</b> {count('candidates')}\n"
            f"<b>পাঠানো সংকেত:</b> {count('signals')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কুলডাউনে থাকা:</b> {count('cooldown')}\n"
            f"<b>ন্যূনতম স্কোরের নিচে:</b> {count('below_score')}\n"
            f"<b>বাজারের তথ্য পাওয়া যায়নি:</b> {count('no_data')}\n"
            f"<b>ত্রুটির সংখ্যা:</b> {count('errors')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>স্ক্যানের সময়:</b> {duration:.1f} সেকেন্ড\n"
        )

        if error_message:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                f"<b>ত্রুটির বিবরণ:</b> "
                f"{escape(str(error_message)[:500])}\n"
            )

        if count("signals") > 0:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "🟢 ক্রয় সংকেত সফলভাবে পাঠানো হয়েছে।"
            )
        elif normalized_status == "COMPLETED":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "ℹ️ এই স্ক্যানে কোনো ক্রয় সংকেত পাওয়া যায়নি।"
            )
        elif normalized_status == "WARNING":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "⚠️ স্ক্যান সম্পন্ন হয়েছে, তবে কিছু বাজারের তথ্য পাওয়া যায়নি "
                "অথবা কিছু ত্রুটি ঘটেছে।"
            )
        else:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "🔴 স্ক্যান সম্পূর্ণভাবে সফল হয়নি।"
            )

        return message

    def send_scan_report(
        self,
        stats: dict[str, int],
        duration_seconds: float,
        status: str = "COMPLETED",
        error_message: str | None = None,
    ) -> bool:
        """Send Bengali scan report independently of BUY signal delivery."""

        report = self.format_scan_report(
            stats=stats,
            duration_seconds=duration_seconds,
            status=status,
            error_message=error_message,
        )

        return self.send_message(report)

    @staticmethod
    def format_signal(signal: Any, risk: Any) -> str:
        """Format a complete Bengali BUY signal."""

        side = str(getattr(signal, "side", "")).upper()

        if side != "BUY":
            raise ValueError("শুধু ক্রয় সংকেত পাঠানো যাবে।")

        def number(value: Any, precision: int = 8) -> str:
            numeric = float(value)

            if not math.isfinite(numeric):
                raise ValueError("সংকেতে অবৈধ সংখ্যার তথ্য রয়েছে।")

            return f"{numeric:.{precision}g}"

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)
        t1 = float(getattr(risk, "t1", risk.take_profit))

        t2_value = getattr(risk, "t2", None)
        t3_value = getattr(risk, "t3", None)

        if t2_value is None or t3_value is None:
            raise ValueError(
                "ঝুঁকি ব্যবস্থাপনার তথ্যে T1, T2 ও T3 থাকতে হবে।"
            )

        t2 = float(t2_value)
        t3 = float(t3_value)

        atr = float(
            risk.atr if hasattr(risk, "atr") else signal.atr
        )

        if not all(
            math.isfinite(value) and value > 0
            for value in (entry, stop, t1, t2, t3, atr)
        ):
            raise ValueError("সংকেতের মূল্য বা ATR-এর তথ্য অবৈধ।")

        if not stop < entry < t1 < t2 < t3:
            raise ValueError("ক্রয় সংকেতের মূল্যগুলোর ক্রম সঠিক নয়।")

        stop_distance = entry - stop

        def target_metrics(target: float) -> tuple[float, float]:
            move_pct = (target - entry) / entry * 100
            rr = (target - entry) / stop_distance
            return move_pct, rr

        t1_pct, t1_rr = target_metrics(t1)
        t2_pct, t2_rr = target_metrics(t2)
        t3_pct, t3_rr = target_metrics(t3)

        if (
            not math.isfinite(t1_rr)
            or t1_rr < MINIMUM_T1_RISK_REWARD_RATIO - 1e-9
        ):
            raise ValueError(
                "T1-এর ঝুঁকি-লাভ অনুপাত ১:১.৫-এর কম। "
                "এই ক্রয় সংকেত পাঠানো যাবে না।"
            )

        stop_distance_pct = stop_distance / entry * 100

        symbol = escape(str(signal.symbol).upper())
        timeframe = escape(str(signal.timeframe))

        score = float(getattr(signal, "score", 0.0))
        rsi = float(getattr(signal, "rsi", 0.0))
        rvol = float(getattr(signal, "relative_volume", 0.0))

        rvol_text = (
            f"{number(rvol, 4)} গুণ"
            if math.isfinite(rvol) and rvol > 0
            else "তথ্য পাওয়া যায়নি"
        )

        return (
            "🟢 <b>বাইন্যান্স স্পট ক্রয় সংকেত</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কয়েন জোড়া:</b> {symbol}\n"
            f"<b>সময়কাল:</b> {timeframe}\n"
            f"<b>মূল্যায়ন স্কোর:</b> {number(score, 3)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রবেশমূল্য:</b> {number(entry)}\n"
            f"<b>ক্ষতি সীমা:</b> {number(stop)}\n"
            f"<b>ক্ষতি সীমার দূরত্ব:</b> {number(stop_distance_pct, 4)}%\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রথম লক্ষ্য (২.২৫ ATR):</b> {number(t1)}\n"
            f"<b>প্রথম লক্ষ্যে সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t1_pct, 4)}%\n"
            f"<b>প্রথম লক্ষ্যের ঝুঁকি-লাভ অনুপাত:</b> ১:{number(t1_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>দ্বিতীয় লক্ষ্য (৩ ATR):</b> {number(t2)}\n"
            f"<b>দ্বিতীয় লক্ষ্যে সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t2_pct, 4)}%\n"
            f"<b>দ্বিতীয় লক্ষ্যের ঝুঁকি-লাভ অনুপাত:</b> ১:{number(t2_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>তৃতীয় লক্ষ্য (৪ ATR):</b> {number(t3)}\n"
            f"<b>তৃতীয় লক্ষ্যে সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t3_pct, 4)}%\n"
            f"<b>তৃতীয় লক্ষ্যের ঝুঁকি-লাভ অনুপাত:</b> ১:{number(t3_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>ATR (১৪):</b> {number(atr)}\n"
            f"<b>RSI (১৪):</b> {number(rsi, 4)}\n"
            f"<b>আপেক্ষিক লেনদেনের পরিমাণ:</b> {rvol_text}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<b>কৌশল:</b> EMA ৯/২১ + RSI ক্রয় ক্রসওভার\n"
            "<b>স্কোর বণ্টন:</b> RSI ৩০% | EMA গতি ৪০% | আপেক্ষিক লেনদেন ৩০%\n"
            "<b>সর্বনিম্ন স্কোর:</b> ৭.০/১০\n"
            "<b>প্রথম লক্ষ্যের সর্বনিম্ন ঝুঁকি-লাভ অনুপাত:</b> ১:১.৫\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<i>লক্ষ্যমাত্রাগুলো ATR-ভিত্তিক আনুমানিক হিসাব; "
            "এগুলো নিশ্চিতভাবে অর্জিত হবে না।</i>\n"
            "<i>বিনিয়োগের পরিমাণ ও ফি বাদে প্রকৃত লাভের হিসাব এতে নেই।</i>\n"
            "<i>শুধু স্পট লেনদেন। ফিউচার, মার্জিন বা স্বয়ংক্রিয় অর্ডার নেই।</i>"
        )

    def send_signal(self, signal: Any, risk: Any) -> bool:
        return self.send_message(
            self.format_signal(signal, risk)
        )

    def close(self) -> None:
        self.session.close()

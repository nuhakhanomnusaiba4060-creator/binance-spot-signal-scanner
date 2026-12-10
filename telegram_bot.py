
"""Bengali Telegram notification service for BUY-only Binance Spot signals."""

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
            except (TypeError, ValueError):
                return 0

        try:
            duration = max(0.0, float(duration_seconds))
            if not math.isfinite(duration):
                duration = 0.0
        except (TypeError, ValueError):
            duration = 0.0

        status = str(status).upper()

        if status == "COMPLETED":
            heading = "✅ স্ক্যান সম্পন্ন"
        elif status == "WARNING":
            heading = "⚠️ সতর্কতাসহ স্ক্যান"
        else:
            heading = "🔴 স্ক্যান ব্যর্থ"

        message = (
            "<b>📊 বাইন্যান্স স্পট স্ক্যান রিপোর্ট</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>অবস্থা:</b> {heading}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>মোট কয়েন:</b> {count('symbols')}\n"
            f"<b>যাচাই করা ট্রেডিং জোড়া:</b> {count('pairs_checked')}\n"
            f"<b>যোগ্য BUY প্রার্থী:</b> {count('candidates')}\n"
            f"<b>Watchlist কয়েন:</b> {count('watchlist')}\n"
            f"<b>পাঠানো BUY সংকেত:</b> {count('signals')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কুলডাউনে থাকা:</b> {count('cooldown')}\n"
            f"<b>ন্যূনতম স্কোরের নিচে:</b> {count('below_score')}\n"
            f"<b>T1 R:R 1:1.5-এর নিচে:</b> {count('below_risk_reward')}\n"
            f"<b>Entry Price অগ্রহণযোগ্য:</b> {count('stale_entry')}\n"
            f"<b>Higher Timeframe তথ্য পাওয়া যায়নি:</b> {count('no_htf_data')}\n"
            f"<b>বাজারের তথ্য পাওয়া যায়নি:</b> {count('no_data')}\n"
            f"<b>ত্রুটির সংখ্যা:</b> {count('errors')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>স্ক্যানের সময়:</b> {duration:.1f} সেকেন্ড\n"
        )

        if error_message:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                f"<b>সমস্যার বিবরণ:</b> {escape(str(error_message)[:500])}\n"
            )

        if count("signals") > 0:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "🟢 BUY সংকেত সফলভাবে পাঠানো হয়েছে।"
            )
        elif status == "COMPLETED":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "ℹ️ এই স্ক্যানে কোনো যোগ্য BUY সংকেত পাওয়া যায়নি।"
            )
        elif status == "WARNING":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "⚠️ স্ক্যান সম্পন্ন হয়েছে, তবে কিছু সমস্যা হয়েছে।"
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
        """Send scan report independently of BUY signal delivery."""

        report = self.format_scan_report(
            stats=stats,
            duration_seconds=duration_seconds,
            status=status,
            error_message=error_message,
        )

        return self.send_message(report)

    @staticmethod
    def format_watchlist_report(candidates: list[Any]) -> str:
        """Format near-ready candidates separately from executable BUY alerts."""
        if not candidates:
            return ""

        lines = [
            "<b>👀 BUY WATCHLIST — এখনো BUY নয়</b>",
            "━━━━━━━━━━━━━━━━━━",
        ]
        for item in candidates[:10]:
            symbol = escape(str(getattr(item, "symbol", "UNKNOWN")))
            timeframe = escape(str(getattr(item, "timeframe", "")))
            price = float(getattr(item, "price", 0.0))
            rsi = float(getattr(item, "rsi", 0.0))
            rvol = float(getattr(item, "relative_volume", 0.0))
            score = float(getattr(item, "score", 0.0))
            reason = escape(str(getattr(item, "reason", "Entry confirmation অপেক্ষমাণ"))[:180])
            if not all(math.isfinite(value) for value in (price, rsi, rvol, score)):
                continue
            lines.extend([
                f"<b>{symbol}</b> | {timeframe}",
                f"Price: {price:.8g} | RSI: {rsi:.2f} | RVOL: {rvol:.2f}x",
                f"Ranking: {score:.2f}/10",
                f"কারণ: {reason}",
                "━━━━━━━━━━━━━━━━━━",
            ])

        lines.append("<i>Watchlist কোনো BUY নির্দেশ নয়। Entry Confirmation না আসা পর্যন্ত কিনবেন না।</i>")
        return "\n".join(lines)

    def send_watchlist_report(self, candidates: list[Any]) -> bool:
        """Send near-ready watchlist separately from BUY alerts."""
        message = self.format_watchlist_report(candidates)
        if not message:
            return False
        return self.send_message(message)

    @staticmethod
    def format_signal(signal: Any, risk: Any) -> str:
        """Format a Bengali BUY signal with three ATR-based targets."""

        side = str(getattr(signal, "side", "")).upper()

        if side != "BUY":
            raise ValueError("শুধু BUY সংকেত পাঠানো যাবে।")

        def number(value: Any, precision: int = 8) -> str:
            numeric = float(value)

            if not math.isfinite(numeric):
                raise ValueError("সংকেতে অবৈধ সংখ্যাগত তথ্য রয়েছে।")

            return f"{numeric:.{precision}g}"

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)

        t1_value = getattr(risk, "t1", None)
        if t1_value is None:
            t1_value = getattr(risk, "take_profit")

        t1 = float(t1_value)

        t2_value = getattr(risk, "t2", None)
        t3_value = getattr(risk, "t3", None)

        if t2_value is None or t3_value is None:
            raise ValueError(
                "Risk data must contain T1, T2 and T3."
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
            raise ValueError("সংকেতের Risk Level সঠিক নয়।")

        if not stop < entry < t1 < t2 < t3:
            raise ValueError("BUY সংকেতের Target Level সঠিক নয়।")

        stop_distance = entry - stop
        reward_distance = t1 - entry
        t1_rr = reward_distance / stop_distance

        if (
            not math.isfinite(t1_rr)
            or t1_rr < MINIMUM_T1_RISK_REWARD_RATIO - 1e-9
        ):
            raise ValueError(
                "T1 Risk/Reward Ratio কমপক্ষে 1:1.5 হতে হবে।"
            )

        def target_metrics(target: float) -> tuple[float, float]:
            move_pct = (target - entry) / entry * 100
            rr = (target - entry) / stop_distance
            return move_pct, rr

        t1_pct, t1_rr = target_metrics(t1)
        t2_pct, t2_rr = target_metrics(t2)
        t3_pct, t3_rr = target_metrics(t3)

        stop_distance_pct = stop_distance / entry * 100

        symbol = escape(str(signal.symbol).upper())
        timeframe = escape(str(signal.timeframe))

        score = float(getattr(signal, "score", 0.0))
        rsi = float(getattr(signal, "rsi", 0.0))
        rvol = float(getattr(signal, "relative_volume", 0.0))

        rvol_text = (
            f"{number(rvol, 4)}x"
            if math.isfinite(rvol) and rvol > 0
            else "তথ্য পাওয়া যায়নি"
        )

        return (
            "🟢 <b>বাইন্যান্স স্পট BUY সংকেত</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কয়েন জোড়া:</b> {symbol}\n"
            f"<b>সময়কাল:</b> {timeframe}\n"
            f"<b>মূল্যায়ন স্কোর:</b> {number(score, 3)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রবেশমূল্য:</b> {number(entry)}\n"
            f"<b>ক্ষতি সীমা (SL):</b> {number(stop)}\n"
            f"<b>SL দূরত্ব:</b> {number(stop_distance_pct, 4)}%\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রথম লক্ষ্য (T1 - 2.25 ATR):</b> {number(t1)}\n"
            f"<b>T1-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t1_pct, 4)}%\n"
            f"<b>T1 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t1_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>দ্বিতীয় লক্ষ্য (T2 - 3 ATR):</b> {number(t2)}\n"
            f"<b>T2-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t2_pct, 4)}%\n"
            f"<b>T2 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t2_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>তৃতীয় লক্ষ্য (T3 - 4 ATR):</b> {number(t3)}\n"
            f"<b>T3-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t3_pct, 4)}%\n"
            f"<b>T3 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t3_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>ATR 14:</b> {number(atr)}\n"
            f"<b>RSI 14:</b> {number(rsi, 4)}\n"
            f"<b>আপেক্ষিক লেনদেনের পরিমাণ:</b> {rvol_text}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কৌশল:</b> {escape(str(getattr(signal, 'setup_type', 'EMA_CROSSOVER')))}\n"
            f"<b>Entry Quality:</b> {number(getattr(signal, 'entry_quality_score', 0.0), 3)}/10\n"
            "<b>মূল্যায়ন:</b> RSI 30% | EMA Momentum 40% | RVOL 30%\\n"
            "<b>সর্বনিম্ন স্কোর:</b> 7.0/10\n"
            "<b>সর্বনিম্ন T1 ঝুঁকি-লাভ অনুপাত:</b> 1:1.5\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<i>লক্ষ্যমাত্রা ATR-ভিত্তিক অনুমান; নিশ্চিত লাভ নয়।</i>\n"
            "<i>লেনদেন ফি, স্লিপেজ ও প্রকৃত নিট লাভ এখানে হিসাব করা হয়নি।</i>\n"
            "<i>শুধু Spot। Futures, Margin বা স্বয়ংক্রিয় অর্ডার নেই।</i>"
        )

    def send_signal(self, signal: Any, risk: Any) -> bool:
        return self.send_message(
            self.format_signal(signal, risk)
        )

    def close(self) -> None:
        self.session.close()


"""Telegram notification service for BUY-only Binance Spot signals."""

from __future__ import annotations

import logging
import math
from html import escape
from typing import Any

import requests


logger = logging.getLogger(__name__)


class TelegramError(Exception):
    """Raised when Telegram notification fails."""


class TelegramBot:
    """Sends BUY signals and automatic scan reports."""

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
        """Format one complete scan-cycle summary."""

        def count(key: str) -> int:
            try:
                return max(0, int(stats.get(key, 0)))
            except (TypeError, ValueError):
                return 0

        duration = max(0.0, float(duration_seconds))

        status = escape(str(status).upper())

        if status == "COMPLETED":
            heading = "✅ SCAN COMPLETED"
        elif status == "WARNING":
            heading = "⚠️ SCAN WARNING"
        else:
            heading = "🔴 SCAN ERROR"

        message = (
            f"<b>📊 BINANCE SPOT SCAN REPORT</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Status:</b> {heading}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Total Symbols:</b> {count('symbols')}\n"
            f"<b>Pairs Checked:</b> {count('pairs_checked')}\n"
            f"<b>BUY Candidates:</b> {count('candidates')}\n"
            f"<b>Signals Sent:</b> {count('signals')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Cooldown:</b> {count('cooldown')}\n"
            f"<b>Below Score:</b> {count('below_score')}\n"
            f"<b>No Data:</b> {count('no_data')}\n"
            f"<b>Errors:</b> {count('errors')}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Scan Duration:</b> {duration:.1f} seconds\n"
        )

        if error_message:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                f"<b>Error:</b> {escape(str(error_message)[:500])}\n"
            )

        if count("signals") > 0:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "🟢 BUY signal(s) successfully delivered."
            )
        elif status == "COMPLETED":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "ℹ️ এই Scan-এ কোনো BUY Signal পাওয়া যায়নি।"
            )
        elif status == "WARNING":
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "⚠️ Scan সম্পন্ন হয়েছে, তবে প্রয়োজনীয় Market Data পাওয়া যায়নি।"
            )
        else:
            message += (
                "━━━━━━━━━━━━━━━━━━\n"
                "🔴 Scan সম্পূর্ণভাবে সফল হয়নি।"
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
    def format_signal(signal: Any, risk: Any) -> str:
        side = str(getattr(signal, "side", "")).upper()

        if side != "BUY":
            raise ValueError("This scanner sends BUY signals only.")

        def number(value: Any, precision: int = 8) -> str:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("Signal contains a non-finite number.")
            return f"{numeric:.{precision}g}"

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)
        t1 = float(getattr(risk, "t1", risk.take_profit))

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
            raise ValueError("Invalid risk level in signal.")

        if not stop < entry < t1 < t2 < t3:
            raise ValueError("Invalid BUY risk-level ordering.")

        stop_distance = entry - stop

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
            "🟢 <b>BINANCE SPOT BUY SIGNAL</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Pair:</b> {symbol}\n"
            f"<b>Timeframe:</b> {timeframe}\n"
            f"<b>Ranking Score:</b> {number(score, 3)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Entry:</b> {number(entry)}\n"
            f"<b>Stop Loss:</b> {number(stop)}\n"
            f"<b>SL Distance:</b> {number(stop_distance_pct, 4)}%\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>T1 (2 ATR):</b> {number(t1)}\n"
            f"<b>T1 Price Move:</b> +{number(t1_pct, 4)}%\n"
            f"<b>T1 R:R:</b> 1:{number(t1_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>T2 (3 ATR):</b> {number(t2)}\n"
            f"<b>T2 Price Move:</b> +{number(t2_pct, 4)}%\n"
            f"<b>T2 R:R:</b> 1:{number(t2_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>T3 (4 ATR):</b> {number(t3)}\n"
            f"<b>T3 Price Move:</b> +{number(t3_pct, 4)}%\n"
            f"<b>T3 R:R:</b> 1:{number(t3_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>ATR 14:</b> {number(atr)}\n"
            f"<b>RSI 14:</b> {number(rsi, 4)}\n"
            f"<b>Relative Volume:</b> {rvol_text}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<b>Strategy:</b> EMA 9/21 + RSI BUY Crossover\n"
            "<b>Ranking:</b> RSI 30% | EMA Momentum 40% | RVOL 30%\n"
            "<b>Minimum Score:</b> 7.0/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<i>Targets are ATR-based estimates, not guaranteed executions.</i>\n"
            "<i>Investment size and net profit are not calculated.</i>\n"
            "<i>Spot only. No Futures, Margin or automatic orders.</i>"
        )

    def send_signal(self, signal: Any, risk: Any) -> bool:
        return self.send_message(
            self.format_signal(signal, risk)
        )

    def close(self) -> None:
        self.session.close()

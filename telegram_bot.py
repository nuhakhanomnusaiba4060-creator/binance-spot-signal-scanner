
"""Telegram notification service for Binance Spot BUY signals."""

from __future__ import annotations

import logging
from typing import Any

import requests


logger = logging.getLogger(__name__)


class TelegramError(Exception):
    """Raised when Telegram notification fails."""


class TelegramBot:
    """Sends formatted BUY-only trading signal notifications."""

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
    def format_signal(signal: Any, risk: Any) -> str:
        if str(signal.side).upper() != "BUY":
            raise ValueError("Only BUY signals are supported.")

        def number(value: Any) -> str:
            return f"{float(value):.8g}"

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)
        target = float(risk.take_profit)

        stop_distance_pct = abs(entry - stop) / entry * 100
        target_distance_pct = abs(target - entry) / entry * 100

        return (
            "🟢 <b>BINANCE SPOT BUY SIGNAL</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Pair:</b> {signal.symbol}\n"
            f"<b>Timeframe:</b> {signal.timeframe}\n"
            "<b>Strategy:</b> EMA 9/21 Crossover\n"
            f"<b>Technical Score:</b> {number(signal.score)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>Entry:</b> {number(entry)}\n"
            f"<b>Stop Loss:</b> {number(stop)} "
            f"(-{number(stop_distance_pct)}%)\n"
            "<b>Stop Basis:</b> ATR × 1.5\n"
            f"<b>T1:</b> {number(target)} "
            f"(+{number(target_distance_pct)}%)\n"
            "<b>Target Basis:</b> ATR × 2.0\n"
            f"<b>Risk/Reward:</b> 1:{number(risk.risk_reward_ratio)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>RSI 14:</b> {number(signal.rsi)}\n"
            f"<b>Relative Volume:</b> {number(signal.relative_volume)}x\n"
            f"<b>EMA Spread / ATR:</b> "
            f"{number(signal.ema_spread_atr)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<b>Signal:</b> BUY only\n"
            "<b>Execution:</b> Manual Spot trading only\n"
            "<i>No futures, no margin, no automatic orders. "
            "Signal is not a profit guarantee.</i>"
        )

    def send_signal(self, signal: Any, risk: Any) -> bool:
        return self.send_message(
            self.format_signal(signal, risk)
        )

    def close(self) -> None:
        self.session.close()

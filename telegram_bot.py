
"""Telegram notification service for Binance Spot signals."""

from __future__ import annotations

import logging
from typing import Any

import requests


logger = logging.getLogger(__name__)


class TelegramError(Exception):
    """Raised when Telegram notification fails."""


class TelegramBot:
    """Sends formatted trading signal notifications to Telegram."""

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
        self.session.headers.update(
            {"Content-Type": "application/json"}
        )

    def send_message(self, message: str) -> bool:
        """Send a Telegram message. Return False if notifications are disabled."""

        if not self.enabled:
            logger.info("Telegram is not configured; notification skipped.")
            return False

        if not message or not message.strip():
            raise ValueError("Telegram message cannot be empty")

        url = (
            f"{self.API_BASE_URL}/bot"
            f"{self.bot_token}/sendMessage"
        )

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
                    f"Telegram API rejected the message: "
                    f"{result.get('description', 'Unknown error')}"
                )

            logger.info("Telegram notification sent successfully.")
            return True

        except requests.RequestException as exc:
            raise TelegramError(
                f"Telegram network request failed: {exc}"
            ) from exc

    @staticmethod
    def format_signal(signal: Any, risk: Any) -> str:
        """Format a trading signal and its risk levels as HTML."""

        side = str(signal.side).upper()
        symbol = str(signal.symbol).upper()
        timeframe = str(signal.timeframe)

        if side not in {"BUY", "SELL"}:
            raise ValueError("Signal side must be BUY or SELL")

        def number(value: Any) -> str:
            return f"{float(value):.8g}"

        emoji = "🟢" if side == "BUY" else "🔴"

        return (
            f"{emoji} <b>{side} SIGNAL</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>Pair:</b> {symbol}\n"
            f"<b>Timeframe:</b> {timeframe}\n"
            f"<b>Entry:</b> {number(risk.entry_price)}\n"
            f"<b>Stop Loss:</b> {number(risk.stop_loss)}\n"
            f"<b>Take Profit:</b> {number(risk.take_profit)}\n"
            f"<b>ATR:</b> {number(risk.atr)}\n"
            f"<b>Risk/Reward:</b> 1:{number(risk.reward_risk_ratio)}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<i>Binance Spot signal only. "
            f"No automatic orders are placed.</i>"
        )

    def send_signal(self, signal: Any, risk: Any) -> bool:
        """Format and send one trading signal."""

        message = self.format_signal(signal, risk)
        return self.send_message(message)

    def close(self) -> None:
        """Close the HTTP session."""

        self.session.close()
